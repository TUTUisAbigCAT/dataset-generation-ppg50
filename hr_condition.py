"""Heart-rate level and beat-to-beat variability of the real epochs, as two extra generator conditions.

For every epoch of a participant's extraction file, the real 50 Hz PPG goes through
ppg_extraction.ppg_to_ibi with each epoch as its own block (as derived_ibi does for validation and as the
per-epoch IBI of the classifier: beats crossing an epoch boundary are dropped). From the 25 Hz IBI of the
epoch (0 = invalid):
  level_ms   mean of the valid samples;
  sd_ms      their standard deviation;
  rmssd_ms   root mean square of successive beat differences (a beat is a run of equal valid samples;
             no difference across a gap);
  valid      share of valid samples.
These per-epoch statistics are cached per participant (cache_dir/<sid>.npz, keyed by the data file's size and
modification time), so several jobs share one computation.

The two condition values of an epoch (ppg_training adds them as constant channels ibi_level and ibi_spread,
z-scored with the training participants' values):
  ibi_level   mean of level_ms over the usable epochs within +-(level_epochs // 2) epochs (by epoch_index, so a
              gap in the recording is not bridged): the participant's heart-rate level and its slow course
              through the night, not the epoch's own beat pattern;
  ibi_spread  log of the chosen spread ("rmssd" or "sd"), averaged the same way over spread_epochs (1 = the
              epoch itself).
An epoch is usable if its valid share is >= min_valid (and it is epoch_ok when the run filters on it). Where no
usable epoch is in reach, the participant's median over usable epochs is used, and without any, the training
mean (a z-score of 0).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HR_CHANNELS = ("ibi_level", "ibi_spread")
STATS_SCHEMA = "hr_epoch_stats_v1"
DEFAULTS = dict(enabled=False, level_epochs=11, spread="rmssd", spread_epochs=1, min_valid=0.5, cache_dir=None,
                workers=None)


def enabled(config):
    return bool((config.get("hr_condition") or {}).get("enabled"))


def options(config):
    return dict(DEFAULTS, **(config.get("hr_condition") or {}))


def check(hr):
    """Raise ValueError for an invalid hr_condition block."""
    for key in ("level_epochs", "spread_epochs"):
        if not isinstance(hr[key], int) or hr[key] < 1 or hr[key] % 2 == 0:
            raise ValueError(f"hr_condition.{key} must be a positive odd integer (a centred window of epochs)")
    if hr["spread"] not in ("rmssd", "sd"):
        raise ValueError("hr_condition.spread is 'rmssd' or 'sd'")
    if not 0 < hr["min_valid"] <= 1:
        raise ValueError("hr_condition.min_valid must be in (0, 1]")
    if hr["workers"] is not None and (not isinstance(hr["workers"], int) or hr["workers"] < 1):
        raise ValueError("hr_condition.workers must be a positive integer or null")


def rmssd_ms(ibi):
    """RMSSD (ms) of one epoch's 25 Hz IBI (s): beats are runs of equal samples, gaps (0) break the chain."""
    change = np.flatnonzero(np.diff(ibi)) + 1
    beats = ibi[np.concatenate([[0], change])] * 1000.0
    pairs = (beats[:-1] > 0) & (beats[1:] > 0)
    d = np.diff(beats)[pairs]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float("nan")


def epoch_stats(ppg):
    """Per-epoch statistics of PPG epochs [n, 1500] (50 Hz), each epoch converted on its own."""
    import ppg_extraction as px

    ppg = np.asarray(ppg, dtype=np.float64)
    n = ppg.shape[0]
    ibi = px.ppg_to_ibi(ppg, px.FS_PPG, np.arange(n) * 1000.0)["ibi"].astype(np.float64)
    out = dict(level_ms=np.full(n, np.nan), sd_ms=np.full(n, np.nan), rmssd_ms=np.full(n, np.nan),
               valid=(ibi > 0).mean(axis=1))
    for k in range(n):
        values = ibi[k][ibi[k] > 0]
        if values.size:
            out["level_ms"][k] = values.mean() * 1000.0
            out["sd_ms"][k] = values.std() * 1000.0
            out["rmssd_ms"][k] = rmssd_ms(ibi[k])
    return out


def _key(path):
    stat = Path(path).stat()
    return hashlib.sha256(json.dumps([STATS_SCHEMA, stat.st_size, stat.st_mtime_ns]).encode()).hexdigest()[:16]


def participant_stats(path, cache_dir=None):
    """epoch_stats of one extraction file, read from / written to cache_dir/<sid>.npz when given."""
    path = Path(path)
    key = _key(path)
    cached = Path(cache_dir) / f"{path.stem}.npz" if cache_dir else None
    if cached is not None and cached.is_file():
        with np.load(cached) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in ("level_ms", "sd_ms", "rmssd_ms", "valid")}
    with np.load(path) as z:
        stats = epoch_stats(z["ppg"])
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_name(f".{cached.stem}.{os.getpid()}.partial.npz")
        np.savez(partial, key=np.array(key), **stats)
        partial.replace(cached)                          # several jobs may write the same file: never half-written
    return stats


def _one(arguments):
    return participant_stats(*arguments)


def all_stats(paths, cache_dir=None, workers=None):
    """{sid: stats} for extraction files, computed in parallel (cached ones are only read)."""
    paths = list(paths)
    if workers is None:
        workers = min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    if workers > 1 and len(paths) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one, [(p, cache_dir) for p in paths]))
    else:
        results = [participant_stats(p, cache_dir) for p in paths]
    return {Path(p).stem: r for p, r in zip(paths, results)}


def centred_mean(values, epoch_index, usable, half):
    """Mean of values[j] over usable j with |epoch_index[j] - epoch_index[i]| <= half; nan where none."""
    values = np.where(usable, values, np.nan)
    out = np.full(values.shape, np.nan)
    for i in range(values.size):
        near = np.abs(epoch_index - epoch_index[i]) <= half
        chosen = values[near]
        chosen = chosen[np.isfinite(chosen)]
        if chosen.size:
            out[i] = chosen.mean()
    return out


def conditions(stats, epoch_index, epoch_ok, hr, filter_ok=True):
    """[n, 2] raw condition values per epoch: mean IBI level (ms) and log spread (log ms), with fallbacks.

    Returns (values, usable): fallbacks are filled in; a row where even the participant median is missing is nan
    (ppg_training replaces it by the training mean).
    """
    spread = np.log(np.maximum(stats["rmssd_ms" if hr["spread"] == "rmssd" else "sd_ms"], 1.0))
    usable = (stats["valid"] >= hr["min_valid"]) & np.isfinite(stats["level_ms"]) & np.isfinite(spread)
    if filter_ok:
        usable &= np.asarray(epoch_ok, bool)
    epoch_index = np.asarray(epoch_index)
    out = np.stack([centred_mean(stats["level_ms"], epoch_index, usable, hr["level_epochs"] // 2),
                    centred_mean(spread, epoch_index, usable, hr["spread_epochs"] // 2)], axis=1)
    for c, raw in enumerate((stats["level_ms"], spread)):
        if usable.any():
            out[~np.isfinite(out[:, c]), c] = float(np.median(raw[usable]))
    return out, usable
