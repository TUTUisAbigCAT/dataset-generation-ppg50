r"""Whole nights with stretched or shortened stage bouts, from an independent (per-window) generator.

  python scripts/generate_stretched_nights.py --run RUN_DIR [--checkpoint best.pt] --output-dir OUT \
      [--stretch 0.7 1.3] [--seed 20261212] [--subjects S002 S003 ...] [--batch-size 256] [--max-hours H]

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
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--subjects", nargs="+", default=None, help="default: every participant of the run's cohort")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-hours", type=float, default=None, help="stop before a participant would pass this")
    parser.add_argument("--data-dir", type=Path, default=None, help="other extraction folder (default: the run's)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-cpu", action="store_true", help="tests only")
    return parser.parse_args(argv)


def bouts(stages, epoch_index):
    """[(start, stop)] rows of each run of one stage over consecutive epochs."""
    stages, epoch_index = np.asarray(stages), np.asarray(epoch_index)
    if not len(stages):
        return []
    breaks = np.flatnonzero((stages[1:] != stages[:-1]) | (np.diff(epoch_index) != 1)) + 1
    edges = np.concatenate([[0], breaks, [len(stages)]])
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def stretch_rows(stages, epoch_index, low, high, rng):
    """(source rows of the new night, factor per bout): each bout max(1, round(n x factor)) epochs, order kept."""
    rows, factors = [], []
    for start, stop in bouts(stages, epoch_index):
        n = stop - start
        factor = float(rng.uniform(low, high))
        m = max(1, int(round(n * factor)))
        rows.append(start + (np.arange(m) * n) // m)              # evenly repeat (m > n) or drop (m < n)
        factors.append(factor)
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(rows).astype(np.int64), np.asarray(factors)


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
    run = cli.run.expanduser().resolve()
    source = Path(cli.checkpoint)
    source = run / source if (run / source).exists() else source.expanduser().resolve()
    output = cli.output_dir.expanduser().resolve()
    options = dict(method=METHOD, stretch=[low, high], seed=cli.seed, batch_size=cli.batch_size)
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
    subjects = sorted(cli.subjects or cohort.subjects)
    unknown = sorted(set(subjects) - set(cohort.subjects))
    if unknown:
        raise SystemExit(f"not in the run's cohort: {unknown}")

    (output / "subjects").mkdir(parents=True, exist_ok=True)
    if manifest is None:
        shutil.copy2(source, frozen)
        manifest = dict(schema=SCHEMA, checkpoint=dict(source=str(source), sha256=pg.sha256_file(frozen),
                                                       epoch=weights.get("epoch"), validation=weights.get("validation")),
                        run=str(run), data_dir=config["data_dir"], options=options, subjects=subjects)
        manifest_path.write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
    sha = manifest["checkpoint"]["sha256"]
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
        record = cohort.records[sid]
        rows, factors = stretch_rows(record["stages"], record["epoch_index"], low, high, participant_rng(cli.seed, sid))
        conditions = np.stack([cohort.window_array(sid, int(r)) for r in rows])
        generator = torch.Generator().manual_seed(pg.subject_seed(cli.seed, sid))
        ppg = pg.generate_windows(model, conditions, schedule, device, generator, cli.batch_size)
        save_atomic(target, dict(schema=np.array(SCHEMA), subject=np.array(sid), generated_ppg=ppg,
                                 stages=record["stages"][rows].astype(np.int8),
                                 epoch_index=np.asarray(record["epoch_index"])[rows], source_row=rows,
                                 epoch_ok=np.asarray(record["epoch_ok"])[rows],
                                 apnea_25hz=record["apnea"][rows][:, ::2].astype(np.uint8), bout_factor=factors,
                                 checkpoint_sha256=np.array(sha), stretch=np.array([low, high])))
        durations.append(time.time() - t0)
        written += 1
        totals[0] += int(record["stages"].size)
        totals[1] += int(rows.size)
        print(json.dumps(dict(event="written", subject=sid, epochs_real=int(record["stages"].size),
                              epochs_new=int(rows.size), bouts=int(factors.size),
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
