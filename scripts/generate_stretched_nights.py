r"""Whole nights with stretched or shortened stage bouts, from an independent (per-window) generator.

  python scripts/generate_stretched_nights.py --run RUN_DIR [--checkpoint best.pt] --output-dir OUT \
      [--stretch 0.7 1.3] [--stage-stretch N3 1.5 2.5 ...] [--reuse PLAIN_NIGHTS] \
      [--hypnogram-from FOLDS.json --fold K [--donor-stage N3] [--donor-min-share 0.10]] \
      [--seed 20261212] [--subjects S002 S003 ...] [--batch-size 256] [--max-hours H]

Stage-sequence augmentation. Each participant's night is cut into stage bouts: runs of the same stage over
consecutive epochs (a gap in the recording ends a bout). Every bout gets its own factor, drawn uniformly from
--stretch per participant (seeded by --seed and the participant), and becomes max(1, round(length x factor))
epochs: a longer bout repeats its source epochs evenly, a shorter one drops some evenly. The order of the bouts
is kept, so the night keeps its sleep architecture with other bout durations. Every new epoch takes the
conditions of its source epoch (stage, participant data, respiratory events) and its 30-s PPG window is
generated on its own, as generate_ppg_nights.py does, with the run's checkpoint copied into OUT first.

OUT/
  generation.json      checkpoint (source, epoch, sha256), run, data_dir, options (method, stretch, seed, batch size)
  subjects/<SID>.npz   generated_ppg [m, 1500], stages, epoch_index (the source epoch's, repeated where a bout was
                       stretched), source_row, epoch_ok, apnea_25hz [m, 750], bout_factor (one per source bout)
Then IBI and night files: python scripts/ppg_nights_to_ibi.py --nights OUT  (night_npz/: the stretched nights;
night_npz_real/: the real windows of the source epochs, in the same order).
Rerunning the same command continues with the participants not written yet; other options or another
checkpoint need a new --output-dir. Context (neighbour) models are refused: their windows depend on each other.

--stage-stretch NAME LOW HIGH (W, N1, N2, N3, R; repeatable) gives that stage's bouts their own factor range;
the others keep --stretch. E.g. --stretch 1 1 --stage-stretch N3 1.5 2.5 lengthens only the Deep bouts.
--reuse PLAIN_NIGHTS takes the first copy of every source epoch from a finished generate_ppg_nights.py folder of
the same checkpoint (its subjects/<SID>.npz, same epochs) and generates only the extra copies, so a night with
stretched Deep bouts is the plain generated night plus new Deep windows. Without --subjects only the participants
that folder has are generated (the others are listed as skipped).
--hypnogram-from FOLDS --fold K (B: other people's sleep) gives each participant (default: the fold's classifier
training participants) the whole night of a donor: a training participant of the fold, other than itself, with
at least --donor-min-share of --donor-stage epochs, picked at random per participant. Every window takes the
donor epoch's conditions (stage, respiratory events) with the participant's own AHI, BMI, age and gender, so the
generator draws this person's heart in another person's night. subjects/<SID>.npz then also has donor; its
stages, epoch_index, source_row and apnea are the donor's (ppg_nights_to_ibi.py takes the real windows from the
donor). Validation and test participants are never donors.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_runtime import configure_host_threads
if __name__ == "__main__":
    configure_host_threads(2)

import numpy as np

import ppg_generation as pg
import ppg_training as pt

SCHEMA = "dreamt_ppg50_stretched_night_v1"
METHOD = "bout_stretch"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="training run folder")
    parser.add_argument("--checkpoint", default="best.pt", help="file in the run folder, or a path")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stretch", type=float, nargs=2, default=[0.7, 1.3], metavar=("LOW", "HIGH"),
                        help="range of the per-bout factor")
    parser.add_argument("--stage-stretch", nargs=3, action="append", default=[], metavar=("STAGE", "LOW", "HIGH"),
                        help="a factor range for one stage's bouts (W, N1, N2, N3, R); repeatable")
    parser.add_argument("--reuse", type=Path, default=None,
                        help="a generate_ppg_nights.py folder of the same checkpoint: its windows are the first copies")
    parser.add_argument("--hypnogram-from", type=Path, default=None, help="folds.json: donors' nights (B)")
    parser.add_argument("--fold", type=int, default=None, help="the fold whose training participants are donors")
    parser.add_argument("--donor-stage", default="N3")
    parser.add_argument("--donor-min-share", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--subjects", nargs="+", default=None, help="default: every participant of the run's cohort")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-hours", type=float, default=None, help="stop before a participant would pass this")
    parser.add_argument("--data-dir", type=Path, default=None, help="other extraction folder (default: the run's)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-cpu", action="store_true", help="tests only")
    return parser.parse_args(argv)


STAGE_CODES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}


def stage_ranges(specs):
    """{extraction stage code: (low, high)} from --stage-stretch triples."""
    out = {}
    for name, low, high in specs:
        if name not in STAGE_CODES:
            raise SystemExit(f"--stage-stretch: stage must be one of {sorted(STAGE_CODES)}, not {name}")
        low, high = float(low), float(high)
        if not 0 < low <= high:
            raise SystemExit(f"--stage-stretch {name}: needs 0 < LOW <= HIGH")
        out[STAGE_CODES[name]] = (low, high)
    return out


def bouts(stages, epoch_index):
    """[(start, stop)] rows of each run of one stage over consecutive epochs."""
    stages, epoch_index = np.asarray(stages), np.asarray(epoch_index)
    if not len(stages):
        return []
    breaks = np.flatnonzero((stages[1:] != stages[:-1]) | (np.diff(epoch_index) != 1)) + 1
    edges = np.concatenate([[0], breaks, [len(stages)]])
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def stretch_rows(stages, epoch_index, low, high, rng, ranges=None):
    """(source rows of the new night, factor per bout): each bout max(1, round(n x factor)) epochs, order kept.
    ranges: {stage code: (low, high)} for stages with their own range."""
    rows, factors = [], []
    for start, stop in bouts(stages, epoch_index):
        n = stop - start
        lo, hi = (ranges or {}).get(int(stages[start]), (low, high))
        factor = float(rng.uniform(lo, hi))
        m = max(1, int(round(n * factor)))
        rows.append(start + (np.arange(m) * n) // m)              # evenly repeat (m > n) or drop (m < n)
        factors.append(factor)
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(rows).astype(np.int64), np.asarray(factors)


def first_copies(rows):
    """True where a source row appears for the first time in the new night."""
    first = np.zeros(len(rows), bool)
    seen = set()
    for k, row in enumerate(rows):
        if int(row) not in seen:
            first[k] = True
            seen.add(int(row))
    return first


def eligible_donors(cohort, candidates, code, min_share):
    """Candidates with at least min_share of their epochs in stage `code`."""
    return sorted(s for s in candidates if s in cohort.records
                  and float(np.mean(np.asarray(cohort.records[s]["stages"]) == code)) >= min_share)


def participant_rng(seed, sid):
    return np.random.default_rng([int(seed), zlib.crc32(str(sid).encode())])


def save_atomic(path, arrays):
    partial = path.with_name("." + path.stem + ".partial.npz")
    np.savez_compressed(partial, **arrays)
    os.replace(partial, path)


def main(argv=None):
    cli = parse_args(argv)
    import torch

    low, high = cli.stretch
    if not 0 < low <= high:
        raise SystemExit("--stretch needs 0 < LOW <= HIGH")
    ranges = stage_ranges(cli.stage_stretch)
    transfer = cli.hypnogram_from is not None
    if transfer:
        if cli.fold is None:
            raise SystemExit("--hypnogram-from needs --fold")
        if cli.donor_stage not in STAGE_CODES:
            raise SystemExit(f"--donor-stage must be one of {sorted(STAGE_CODES)}")
        if ranges or cli.reuse is not None:
            raise SystemExit("--hypnogram-from takes whole donor nights: no --stage-stretch or --reuse")
        folds = json.loads(cli.hypnogram_from.read_text(encoding="utf-8"))["folds"]
        fold = next((f for f in folds if f["fold"] == cli.fold), None)
        if fold is None:
            raise SystemExit(f"no fold {cli.fold} in {cli.hypnogram_from}")
    run = cli.run.expanduser().resolve()
    source = Path(cli.checkpoint)
    source = run / source if (run / source).exists() else source.expanduser().resolve()
    output = cli.output_dir.expanduser().resolve()
    options = dict(method=METHOD, stretch=[low, high], seed=cli.seed, batch_size=cli.batch_size)
    if ranges:
        options["stage_stretch"] = {name: [float(a), float(b)] for name, a, b in cli.stage_stretch}
    if cli.reuse is not None:
        options["reuse"] = str(cli.reuse.expanduser().resolve())
    if transfer:
        options = dict(method="hypnogram_transfer", seed=cli.seed, batch_size=cli.batch_size,
                       folds=str(cli.hypnogram_from.expanduser().resolve()), fold=cli.fold,
                       donor_stage=cli.donor_stage, donor_min_share=cli.donor_min_share)
    manifest_path, frozen = output / "generation.json", output / "checkpoint.pt"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("options") != options:
            raise SystemExit(f"{output} was generated with other options {manifest.get('options')}; use a new --output-dir")
        if pg.sha256_file(frozen) != manifest["checkpoint"]["sha256"]:
            raise SystemExit(f"{frozen} changed since the first run; use a new --output-dir")
        if Path(manifest["checkpoint"]["source"]).resolve() != source.resolve():
            raise SystemExit(f"{output} was generated from {manifest['checkpoint']['source']}, not {source}; "
                             f"use a new --output-dir")
    else:
        if not source.is_file():
            raise SystemExit(f"Checkpoint not found: {source}")
        manifest = None
    device = torch.device(cli.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda" and not cli.allow_cpu:
        raise SystemExit("CUDA is required (use --allow-cpu only for tests)")
    model, weights = pg.load_generator(frozen if manifest else source, device)
    config = dict(weights["config"])
    if (config.get("context") or {}).get("enabled"):
        raise SystemExit("this is a context (neighbour) model: stretched nights need an independent model")
    if cli.data_dir is not None:
        config["data_dir"] = str(cli.data_dir.expanduser().resolve())
    cohort = pt.PpgCohort(config)
    cohort.scaler = weights["scaler"]
    if transfer and not cli.subjects:
        subjects = sorted(set(fold["train"]) & set(cohort.subjects))
    else:
        subjects = sorted(cli.subjects or cohort.subjects)
    unknown = sorted(set(subjects) - set(cohort.subjects))
    if unknown:
        raise SystemExit(f"not in the run's cohort: {unknown}")
    donors = []
    if transfer:
        donors = eligible_donors(cohort, fold["train"], STAGE_CODES[cli.donor_stage], cli.donor_min_share)
        if not donors:
            raise SystemExit(f"no training participant of fold {cli.fold} has {cli.donor_min_share:.0%} "
                             f"{cli.donor_stage}")
    reuse_dir = None
    if cli.reuse is not None:
        reuse_dir = cli.reuse.expanduser().resolve()
        plain = reuse_dir / "generation.json"
        if not plain.is_file():
            raise SystemExit(f"--reuse: no generation.json in {reuse_dir}")
        present = {f.stem for f in (reuse_dir / "subjects").glob("*.npz")}
        if cli.subjects:
            lacking = sorted(set(subjects) - present)
            if lacking:
                raise SystemExit(f"--reuse: no generated night in {reuse_dir / 'subjects'} for {lacking}")
        else:                                          # the participants the plain generation has
            skipped = sorted(set(subjects) - present)
            subjects = [s for s in subjects if s in present]
            if skipped:
                print(json.dumps(dict(event="reuse_subset", participants=len(subjects), skipped=skipped)), flush=True)

    (output / "subjects").mkdir(parents=True, exist_ok=True)
    if manifest is None:
        shutil.copy2(source, frozen)
        manifest = dict(schema=SCHEMA, checkpoint=dict(source=str(source), sha256=pg.sha256_file(frozen),
                                                       epoch=weights.get("epoch"), validation=weights.get("validation")),
                        run=str(run), data_dir=config["data_dir"], options=options, subjects=subjects)
        manifest_path.write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
    sha = manifest["checkpoint"]["sha256"]
    if reuse_dir is not None:
        plain_sha = json.loads((reuse_dir / "generation.json").read_text(encoding="utf-8"))["checkpoint"]["sha256"]
        if plain_sha != sha:
            raise SystemExit(f"--reuse {reuse_dir} was generated by another checkpoint")
    n_stages = len(pt.stage_layout(config)[0])
    person = slice(1 + n_stages, 6 + n_stages)                 # AHI, BMI, AGE, gender_F, gender_M
    print(json.dumps(dict(event="generating", checkpoint=manifest["checkpoint"]["source"],
                          checkpoint_epoch=manifest["checkpoint"].get("epoch"), participants=len(subjects),
                          stretch=[low, high], output_directory=str(output), device=str(device))), flush=True)
    schedule = pt.build_diffusion(config, device)
    started, durations, written, kept, totals = time.time(), [], 0, 0, [0, 0]
    status = "completed"
    for sid in subjects:
        target = output / "subjects" / f"{sid}.npz"
        if target.is_file():
            with np.load(target) as z:
                if str(z["checkpoint_sha256"]) == sha:
                    kept += 1
                    continue
        if cli.max_hours is not None and durations and \
                (time.time() - started + 1.5 * max(durations)) / 3600.0 > cli.max_hours:
            status = "paused"
            break
        t0 = time.time()
        rng = participant_rng(cli.seed, sid)
        extra = {}
        if transfer:
            choices = [d for d in donors if d != sid]
            if not choices:
                raise SystemExit(f"{sid}: no donor other than itself")
            source = choices[int(rng.integers(len(choices)))]
            record = cohort.records[source]
            rows, factors = np.arange(len(record["stages"]), dtype=np.int64), np.zeros(0)
            conditions = np.stack([cohort.window_array(source, int(r)) for r in rows])
            conditions[:, :, person] = cohort.window_array(sid, 0)[None, :, person]
            extra = dict(donor=np.array(source))
        else:
            record = cohort.records[sid]
            rows, factors = stretch_rows(record["stages"], record["epoch_index"], low, high, rng, ranges)
            conditions = None
        generator = torch.Generator().manual_seed(pg.subject_seed(cli.seed, sid))
        if reuse_dir is not None:
            with np.load(reuse_dir / "subjects" / f"{sid}.npz") as z:
                if not np.array_equal(z["epoch_index"], record["epoch_index"]):
                    raise SystemExit(f"--reuse {sid}: other epochs than the run's cohort")
                plain_ppg = z["generated_ppg"]
            first = first_copies(rows)
            ppg = np.empty((len(rows), plain_ppg.shape[1]), np.float32)
            ppg[first] = plain_ppg[rows[first]]
            if (~first).any():
                more = np.stack([cohort.window_array(sid, int(r)) for r in rows[~first]])
                ppg[~first] = pg.generate_windows(model, more, schedule, device, generator, cli.batch_size)
            extra["reused"] = first
        else:
            if conditions is None:
                conditions = np.stack([cohort.window_array(sid, int(r)) for r in rows])
            ppg = pg.generate_windows(model, conditions, schedule, device, generator, cli.batch_size)
        save_atomic(target, dict(schema=np.array(SCHEMA), subject=np.array(sid), generated_ppg=ppg,
                                 stages=record["stages"][rows].astype(np.int8),
                                 epoch_index=np.asarray(record["epoch_index"])[rows], source_row=rows,
                                 epoch_ok=np.asarray(record["epoch_ok"])[rows],
                                 apnea_25hz=record["apnea"][rows][:, ::2].astype(np.uint8), bout_factor=factors,
                                 checkpoint_sha256=np.array(sha), stretch=np.array([low, high]), **extra))
        durations.append(time.time() - t0)
        written += 1
        totals[0] += int(cohort.records[sid]["stages"].size)
        totals[1] += int(rows.size)
        print(json.dumps(dict(event="written", subject=sid, epochs_real=int(cohort.records[sid]["stages"].size),
                              epochs_new=int(rows.size), bouts=int(factors.size),
                              generated=int(rows.size - int(extra["reused"].sum())) if "reused" in extra
                              else int(rows.size),
                              donor=str(extra["donor"]) if "donor" in extra else None,
                              seconds=round(durations[-1], 1))), flush=True)
    result = dict(event="done", status=status, written=written, kept_existing=kept,
                  remaining=len(subjects) - written - kept, epochs_real=totals[0], epochs_new=totals[1],
                  output_directory=str(output))
    if status == "paused":
        result["rerun_same_command"] = True
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
