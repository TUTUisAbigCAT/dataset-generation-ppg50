r"""25 Hz wrist acceleration (E4 ACC) of DREAMT 2.2.0 on the PSG 30-s grid of the PPG extraction.

  python scripts/extract_acc.py --raw-dir /home/yxtao/links/scratch/dreamt/data_100Hz \
      --output-dir /home/yxtao/links/scratch/dataset-generation-ppg50/acc25 [--workers 8] [--subjects S002 ...] \
      [--check-nights /scratch/.../night_npz_real]

Raw CSVs are only read. The grid is ppg_extraction's: epoch_grid on Sleep_Stage, the same scored epochs, the same
epoch_index (position on the grid) and the same 100 Hz rows, so every epoch lines up one by one with the IBI nights
(night NPZ files carry epoch_index; match on it). Per participant, OUT/<SID>.npz:
  acc_xyz       [n, 750, 3] float32  ACC_X/Y/Z in g (E4 units are 1/64 g), each 4 rows of 100 Hz averaged -> 25 Hz
                                     (sample k covers rows 4k..4k+3, like the IBI sample k at start + k/25 s);
                                     NaN where all 4 rows lack ACC
  motion        [n, 750] float32     | |a| - g0 | in g: how far the acceleration magnitude is from the resting value
                                     g0, the median magnitude over the night's scored epochs (the sensor's gravity,
                                     about 1 g; from the participant's own signal only). Computed on the 100 Hz rows,
                                     then averaged to 25 Hz; 0 where missing
  angle         [n, 750] float32     arm angle in degrees, atan(z / sqrt(x^2 + y^2)) of the 25 Hz means
                                     (van Hees et al. 2015, PLoS ONE 10:e0142533); 0 where missing
  acc_missing   [n] float32          share of the epoch's 25 Hz samples without ACC
  stages [n] (W 0, N1 1, N2 2, N3 3, R 4), epoch_index [n], epoch_start_s [n], gravity_g, fs (25), schema, report
OUT/report.json and report.csv: one row per participant (epochs, missing share, g0, median motion per stage).
Participants already written with this schema are kept, so a stopped run goes on when started again.

--check-nights DIR compares every night NPZ in DIR (e.g. night_npz_real) with the ACC files: each of its epochs
(epoch_index) must exist here with the same stage and, if the night has epoch_start_seconds, the same start time.
Exit code 1 when a participant failed or a night does not match.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import ppg_extraction as px

SCHEMA = "dreamt_acc25_v1"
AXES = ("ACC_X", "ACC_Y", "ACC_Z")
E4_UNITS_PER_G = 64.0
BLOCK = px.FS_RAW // px.FS_IBI                     # 4 rows of 100 Hz per 25 Hz sample
STAGE_NAMES = {code: name for name, code in px.STAGE_CODES.items()}
CSV_FIELDS = (("subject", "status", "epochs", "gravity_g", "acc_missing_fraction", "nan_row_fraction")
              + tuple(f"motion_mg_{name}" for name in px.STAGE_CODES) + ("motion_w_over_sleep", "seconds", "error"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="DREAMT 2.2.0 data_100Hz folder")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-nights", type=Path, default=None,
                        help="folder of night NPZ files (epoch_index, stages) to check the alignment against")
    cli = parser.parse_args(argv)
    if cli.workers < 1:
        parser.error("--workers must be positive")
    return cli


def read_acc_csv(csv_path):
    import pandas as pd

    wanted = ("TIMESTAMP", "Sleep_Stage") + AXES
    frame = pd.read_csv(csv_path, usecols=lambda name: name in wanted, low_memory=False)
    missing = [c for c in ("Sleep_Stage",) + AXES if c not in frame.columns]
    if missing:
        raise ValueError(f"{Path(csv_path).name} lacks columns {missing}; has {list(frame.columns)}")
    if "TIMESTAMP" in frame.columns and len(frame) > 1:
        step = float(np.median(np.diff(frame["TIMESTAMP"].to_numpy(dtype=np.float64)[:10001])))
        if abs(step - 1.0 / px.FS_RAW) > 0.05 / px.FS_RAW:
            raise ValueError(f"{Path(csv_path).name}: TIMESTAMP step {step:.5f} s is not 100 Hz")
    return frame


def block_nanmean(values):
    """Mean over the last axis ignoring NaN; NaN where every value is NaN (no warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=-1)


def acc_epochs(frame, subject="?"):
    """(arrays, report) of one participant's frame (Sleep_Stage and ACC_X/Y/Z at 100 Hz)."""
    grid = px.epoch_grid(frame["Sleep_Stage"].to_numpy(dtype=object))
    keep = np.flatnonzero(grid["valid"])
    if not keep.size:
        raise ValueError(f"{subject}: no scored 30-s epoch")
    starts, stages = grid["starts"][keep], grid["codes"][keep]
    xyz = np.stack([frame[c].to_numpy(dtype=np.float64) for c in AXES], axis=1) / E4_UNITS_PER_G
    rows = starts[:, None] + np.arange(px.EPOCH_ROWS)[None, :]                    # [n, 3000]
    epoch_xyz = xyz[rows]                                                          # [n, 3000, 3]
    magnitude = np.sqrt((epoch_xyz ** 2).sum(axis=-1))                             # NaN if an axis is missing
    if not np.isfinite(magnitude).any():
        raise ValueError(f"{subject}: no ACC sample in the scored epochs")
    gravity = float(np.nanmedian(magnitude))
    n = keep.size
    motion = block_nanmean(np.abs(magnitude - gravity).reshape(n, px.EPOCH_IBI, BLOCK))
    acc25 = block_nanmean(epoch_xyz.reshape(n, px.EPOCH_IBI, BLOCK, 3).transpose(0, 1, 3, 2))   # [n, 750, 3]
    missing = ~np.isfinite(acc25).all(axis=-1) | ~np.isfinite(motion)
    angle = np.degrees(np.arctan2(acc25[..., 2], np.hypot(acc25[..., 0], acc25[..., 1])))
    motion = np.where(missing, 0.0, motion)
    angle = np.where(missing, 0.0, angle)
    acc25[missing] = np.nan
    acc_missing = missing.mean(axis=1)

    epoch_motion = np.array([m[~bad].mean() if (~bad).any() else np.nan for m, bad in zip(motion, missing)])
    per_stage = {}
    for code, name in STAGE_NAMES.items():
        values = epoch_motion[(stages == code) & np.isfinite(epoch_motion)]
        per_stage[f"motion_mg_{name}"] = round(float(np.median(values) * 1000), 2) if values.size else None
    wake = epoch_motion[(stages == 0) & np.isfinite(epoch_motion)]
    sleep = epoch_motion[(stages > 0) & np.isfinite(epoch_motion)]
    ratio = (float(np.median(wake) / np.median(sleep))
             if wake.size and sleep.size and np.median(sleep) > 0 else None)
    report = dict(subject=subject, epochs=int(n), gravity_g=round(gravity, 4),
                  acc_missing_fraction=round(float(acc_missing.mean()), 4),
                  nan_row_fraction=round(float((~np.isfinite(epoch_xyz).all(axis=-1)).mean()), 4),
                  motion_w_over_sleep=None if ratio is None else round(ratio, 2), **per_stage)
    arrays = dict(schema=np.array(SCHEMA), subject=np.array(subject), fs=np.array(px.FS_IBI),
                  acc_xyz=acc25.astype(np.float32), motion=motion.astype(np.float32), angle=angle.astype(np.float32),
                  acc_missing=acc_missing.astype(np.float32), stages=stages.astype(np.int8),
                  epoch_index=keep.astype(np.int64), epoch_start_s=starts / px.FS_RAW,
                  gravity_g=np.array(gravity), grid_offset_rows=np.array(grid["offset"]),
                  report=np.array(json.dumps(report)))
    return arrays, report


def csv_index(raw_dir):
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"--raw-dir does not exist: {raw_dir}")
    index = {}
    for path in sorted(list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.csv.gz"))):
        sid = path.name.split("_")[0].split(".")[0]
        if sid in index:
            raise ValueError(f"Two raw CSVs for {sid}: {index[sid].name}, {path.name}")
        index[sid] = path
    if not index:
        raise FileNotFoundError(f"No CSV files directly inside --raw-dir {raw_dir}")
    return index


def process_subject(task):
    sid, csv_path, target = task
    started = time.time()
    try:
        arrays, report = acc_epochs(read_acc_csv(csv_path), sid)
        report["csv"] = Path(csv_path).name
        temporary = Path(target).with_name("." + Path(target).stem + ".partial.npz")
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, target)
        report.update(status="written", seconds=round(time.time() - started, 1))
        return sid, report
    except Exception as error:
        return sid, dict(subject=sid, status="failed", error=str(error), traceback=traceback.format_exc(),
                         seconds=round(time.time() - started, 1))


def stored_report(target):
    try:
        with np.load(target) as saved:
            if str(saved["schema"]) == SCHEMA:
                return json.loads(str(saved["report"]))
    except Exception:
        pass
    return None


def check_nights(nights_dir, acc_dir):
    """Per night file: (sid, problem or None, epochs checked)."""
    results = []
    for path in sorted(Path(nights_dir).glob("*.npz")):
        sid = path.stem.split("__")[0]
        target = Path(acc_dir) / f"{sid}.npz"
        if not target.is_file():
            results.append((path.stem, "no ACC file", 0))
            continue
        with np.load(path) as night, np.load(target) as acc:
            index = night["epoch_index"].astype(np.int64)
            stages = np.asarray(night["stages"]).reshape(-1)[::px.EPOCH_IBI].astype(np.int64)
            starts = night["epoch_start_seconds"] if "epoch_start_seconds" in night.files else None
            position = {int(e): k for k, e in enumerate(acc["epoch_index"])}
            lost = [int(e) for e in index if int(e) not in position]
            if lost:
                results.append((path.stem, f"{len(lost)} epochs not in the ACC file (first {lost[:3]})", 0))
                continue
            rows = np.array([position[int(e)] for e in index], dtype=np.int64)
            problem = None
            if stages.size != rows.size or not np.array_equal(acc["stages"][rows].astype(np.int64), stages):
                problem = "stages differ"
            elif starts is not None and not np.allclose(acc["epoch_start_s"][rows], starts, atol=1e-6):
                problem = "epoch start times differ"
            results.append((path.stem, problem, int(rows.size)))
    return results


def run(cli):
    output = cli.output_dir.expanduser().resolve()
    raw_dir = cli.raw_dir.expanduser().resolve()
    if output == raw_dir:
        raise ValueError("--output-dir must differ from the raw folder")
    csvs = csv_index(raw_dir)
    output.mkdir(parents=True, exist_ok=True)
    subjects = sorted(csvs)
    if cli.subjects:
        wanted = {s.strip() for s in cli.subjects}
        unknown = wanted - set(subjects)
        if unknown:
            raise ValueError(f"No raw CSV for {sorted(unknown)}")
        subjects = [s for s in subjects if s in wanted]
    previous = output / "report.json"
    reports = json.loads(previous.read_text(encoding="utf-8")).get("subjects", {}) if previous.is_file() else {}
    tasks = []
    for sid in subjects:
        target = output / f"{sid}.npz"
        kept = stored_report(target) if target.exists() else None
        if kept is not None:
            reports[sid] = dict(reports.get(sid) or kept, status="kept_existing")
            continue
        tasks.append((sid, csvs[sid], target))
    print(json.dumps(dict(event="start", subjects=len(subjects), to_write=len(tasks), output=str(output))), flush=True)

    def save_reports():
        failed = sorted(sid for sid, r in reports.items() if r.get("status") == "failed")
        summary = dict(schema=SCHEMA + "_report", raw_dir=str(raw_dir), output_dir=str(output),
                       subjects_total=len(reports),
                       subjects_ok=sum(r.get("status") in ("written", "kept_existing") for r in reports.values()),
                       subjects_failed=failed, subjects=reports)
        temporary = output / ".report.json.partial"
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(temporary, previous)
        with (output / "report.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for sid in sorted(reports):
                writer.writerow(reports[sid])
        return summary

    def record(result):
        sid, report = result
        reports[sid] = report
        save_reports()                             # after every participant, so a stopped run loses nothing
        print(json.dumps({key: report.get(key) for key in ("subject", "status", "epochs", "gravity_g",
                                                           "acc_missing_fraction", "motion_mg_W", "motion_mg_N2",
                                                           "motion_w_over_sleep", "seconds", "error")}), flush=True)

    if cli.workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=min(cli.workers, len(tasks))) as pool:
            for future in as_completed([pool.submit(process_subject, task) for task in tasks]):
                record(future.result())
    else:
        for task in tasks:
            record(process_subject(task))
    summary = save_reports()
    print(json.dumps(dict(event="done", subjects_ok=summary["subjects_ok"], subjects_total=len(reports),
                          failed=summary["subjects_failed"])), flush=True)
    if cli.check_nights is not None:
        results = check_nights(cli.check_nights.expanduser().resolve(), output)
        bad = [(name, problem) for name, problem, _ in results if problem]
        for name, problem in bad:
            print(f"  night {name}: {problem}", flush=True)
        summary["nights_checked"] = len(results)
        summary["nights_mismatched"] = [name for name, _ in bad]
        print(json.dumps(dict(event="check_nights", nights=len(results), epochs=sum(r[2] for r in results),
                              mismatched=len(bad))), flush=True)
    return summary


def main(argv=None):
    summary = run(parse_args(argv))
    if summary["subjects_failed"] or summary.get("nights_mismatched"):
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main()
