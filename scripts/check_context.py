r"""Is a context model (context_model.py) using its neighbours? Reads a run; writes a new folder only.

  python scripts/check_context.py RUN_DIR [--checkpoint last|best|<epoch>] [--sample] [--baseline BEST_PT]
                                  [--switch-steps 150 100 50] [--device cuda] [--output-dir DIR]

On the run's validation windows (rebuilt from its config, with their real neighbours) and the checkpoint's EMA
weights, three versions of the same model on the same noise: real neighbours, t+1 masked, both masked (the base
model's path):
  attention_share   per residual block, |what the attention adds to h| / |h| with the real neighbours
                    (0: the context is not used), by diffusion step;
  denoising         epsilon MSE and x0 MSE by diffusion step; x0 = (x_t - sqrt(1 - abar) eps) / sqrt(abar), the
                    error that matters at high noise, where epsilon is easy and the heart rate is not;
  --sample          the whole reverse process, all on the training's validation noise, for: the real neighbours,
                    t-1 only (t+1 masked, as in a left-to-right night), both masked (the same model alone), and
                    the base model the run started from (--baseline, default the run's context.init_checkpoint).
                    Each: IBI W1, mean IBI bias, beats per window (ppg_training.validation_metrics) and, per stage,
                    W1, heart rate and the median SDNN and RMSSD of a window's beats (as validation_by_stage.py).
                    Per stage also the variability split: slow drift (range of the 5-beat moving average),
                    beat-to-beat (SD of the beats around it) and the share of windows with a beat > 15% off
                    the window median.
                    The windows go to sampled_windows.npz (real, stages, owners, window rows, gen_<variant>).
  --switch-steps    with --sample, also real_s<S> and previous_only_s<S> for each S: the neighbours are given for
                    diffusion steps T-1 .. S and masked for S-1 .. 0 (coarse structure with them, detail without).
Writes context_check.json (also printed). GPU recommended for --sample (4 x the validation of one epoch).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Single-thread BLIS before NumPy/PyTorch load, as in train_ppg.py
from host_runtime import configure_host_threads
if __name__ == "__main__":
    configure_host_threads(2)

import numpy as np

import ppg_training as pt
from scripts import validation_by_stage as vbs

DEFAULT_OUTPUT = Path("/home/yxtao/links/scratch/dataset-generation-ppg50/context_check")
STEP_FRACTIONS = (0.1, 0.25, 0.4, 0.5, 0.6)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run folder of a context model")
    parser.add_argument("--checkpoint", default="last", help="last, best or an epoch number (checkpoints/)")
    parser.add_argument("--sample", action="store_true", help="also run the whole reverse process (4 variants)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="base checkpoint for --sample (default: the run's context.init_checkpoint, if set)")
    parser.add_argument("--switch-steps", type=int, nargs="*", default=[],
                        help="with --sample: also mask the neighbours from these diffusion steps down to 0")
    parser.add_argument("--device", default=None, help="cuda (default when available) or cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"new folder (default: a new timestamped folder under {DEFAULT_OUTPUT})")
    return parser.parse_args(argv)


def checkpoint_path(run, name):
    if name in ("last", "best"):
        return run / f"{name}.pt"
    return run / "checkpoints" / f"epoch_{int(name):03d}.pt"


def load(run, name, device):
    import torch

    path = checkpoint_path(run, name)
    weights = torch.load(path, map_location="cpu", weights_only=False)
    config = pt.load_config(None, weights["config"])
    if not pt.context_enabled(config):
        raise SystemExit(f"{path} is not a context model (context.enabled is false)")
    model = pt.build_model(config, len(weights["channels"]))
    model.load_state_dict(weights["ema"] if weights.get("ema") is not None else weights["model"])
    return model.to(device).eval(), weights, config, path


def variants(available):
    import torch

    return dict(real=available, next_masked=available & torch.tensor([True, False], device=available.device),
                both_masked=torch.zeros_like(available))


def denoising(model, arrays, context, schedule, device, batch_size, steps, seed):
    """Per step: attention share per block (real neighbours) and eps / x0 MSE of the three variants."""
    import torch

    shares = []
    hooks = [a.register_forward_hook(lambda module, inputs, output: shares.append(
        float(((output - inputs[0]).flatten(1).norm(dim=1) / inputs[0].flatten(1).norm(dim=1)).mean())))
        for a in model.cross_attention]
    sums = {s: {v: np.zeros(2) for v in ("real", "next_masked", "both_masked")} for s in steps}
    share = {s: np.zeros(len(model.cross_attention)) for s in steps}
    n = 0
    try:
        with torch.no_grad():
            for lo in range(0, len(arrays), batch_size):
                x = torch.from_numpy(arrays[lo:lo + batch_size]).to(device)
                neighbours = torch.from_numpy(context[0][lo:lo + batch_size]).to(device)
                available = torch.from_numpy(context[1][lo:lo + batch_size]).to(device)
                for step in steps:
                    g = torch.Generator().manual_seed(seed * 100003 + step * 1009 + lo)
                    noise = torch.randn(x.shape[0], x.shape[1], generator=g).to(device)
                    abar = schedule["alpha_bars"].reshape(-1)[step]
                    noised = x.clone()
                    noised[:, :, 0] = torch.sqrt(abar) * x[:, :, 0] + torch.sqrt(1 - abar) * noise
                    times = torch.full((x.shape[0], 1), step, dtype=torch.long, device=device)
                    for name, avail in variants(available).items():
                        shares.clear()
                        eps = model(noised, times, model.encode_context(neighbours, avail))[:, 0, :]
                        x0 = (noised[:, :, 0] - torch.sqrt(1 - abar) * eps) / torch.sqrt(abar)
                        sums[step][name] += [float(((eps - noise) ** 2).mean(1).sum()),
                                             float(((x0 - x[:, :, 0]) ** 2).mean(1).sum())]
                        if name == "real":
                            share[step] += np.asarray(shares) * x.shape[0]
                n += x.shape[0]
    finally:
        for hook in hooks:
            hook.remove()
    out = {}
    for step in steps:
        row = dict(alpha_bar=float(schedule["alpha_bars"].reshape(-1)[step]),
                   attention_share=[round(float(v), 5) for v in share[step] / n])
        for name, (eps, x0) in sums[step].items():
            row[name] = dict(eps_mse=eps / n, x0_mse=x0 / n)
        for key in ("eps_mse", "x0_mse"):
            row[f"{key}_change_real_vs_both_masked"] = row["real"][key] / row["both_masked"][key] - 1.0
        out[int(step)] = row
    return out


SAMPLE_VARIANTS = (("real", (True, True)), ("previous_only", (True, False)), ("both_masked", (False, False)))
SUMMARY_KEYS = ("ibi_w1_ms", "ibi_mean_bias_ms", "beats_per_window_gen", "beats_per_window_real",
                "valid_fraction_gen", "std_gen")


def window_variability(ibi):
    """Per window [N, 3]: slow drift (ms, range of the 5-beat moving average), beat-to-beat (ms, SD of the beats
    around that average) and 1.0 if a beat lies more than 15% from the window median; NaN under 8 beats."""
    out = np.full((len(ibi), 3), np.nan)
    for i, row in enumerate(ibi):
        beats = vbs.beat_intervals(row) * 1000.0
        if beats.size >= 8:
            trend = np.convolve(beats, np.ones(5) / 5, mode="valid")
            median = np.median(beats)
            out[i] = (trend.max() - trend.min(), (beats[2:-2] - trend).std(),
                      float((np.abs(beats - median) > 0.15 * median).any()))
    return out


def variability_rows(name, stages, gen, real):
    """Per stage (and all): median drift and beat-to-beat, share of windows with a spike, generated and real."""
    rows = []
    groups = [(n, stages == c) for c, n in vbs.STAGES.items()] + [("all", np.ones(len(stages), bool))]
    for stage, m in groups:
        g, r = gen[m], real[m]
        row = dict(variant=name, stage=stage, windows=int(m.sum()))
        for k, column in (("drift_ms", 0), ("beat_to_beat_ms", 1), ("spike_share", 2)):
            reduce = np.nanmean if column == 2 else np.nanmedian
            row[k] = float(reduce(g[:, column])) if np.isfinite(g[:, column]).any() else None
            row[f"real_{k}"] = float(reduce(r[:, column])) if np.isfinite(r[:, column]).any() else None
        rows.append(row)
    return rows


def variability_table(rows, title):
    fmt = lambda v: "     -" if v is None else f"{v:6.1f}"
    lines = [f"{title}  (variability split, gen / real)",
             f"  {'stage':5s} {'win':>4s}   {'slow drift ms':>15s}   {'beat-to-beat ms':>17s}   {'windows with a spike':>20s}"]
    for r in rows:
        if r["windows"]:
            share = lambda v: "    -" if v is None else f"{100 * v:4.0f}%"
            lines.append(f"  {r['stage']:5s} {r['windows']:4d}   {fmt(r['drift_ms'])} / {fmt(r['real_drift_ms'])}"
                         f"   {fmt(r['beat_to_beat_ms'])} / {fmt(r['real_beat_to_beat_ms'])}"
                         f"     {share(r['spike_share'])} / {share(r['real_spike_share'])}")
    return "\n".join(lines)


def load_baseline(path, weights, device):
    """The base generator the comparison needs: same channels and the same training participants."""
    import ppg_generation as pg

    base, base_weights = pg.load_generator(path, device)
    if list(base_weights["channels"]) != list(weights["channels"]):
        raise SystemExit(f"{path}: other channels than the context model")
    if (base_weights.get("scaler") or {}).get("subjects") != weights["scaler"]["subjects"]:
        raise SystemExit(f"{path}: trained on other participants than the context model")
    return base


def sample_variants(trainer, model, baseline, arrays, owners, context, schedule, config, switch_steps=()):
    """Generated windows, scores and per-stage HRV of every variant, all on the validation noise."""
    windows = trainer.validation_windows
    stages = np.array([int(trainer.cohort.records[sid]["stages"][row]) for sid, row in windows])
    real = arrays[:, :, 0]
    generated = {}
    for name, keep in SAMPLE_VARIANTS:
        generated[name] = trainer.generate(model, arrays, schedule, (context[0], context[1] & np.array(keep)))
    for s in switch_steps:
        for name, keep in SAMPLE_VARIANTS[:2]:
            generated[f"{name}_s{s}"] = trainer.generate(model, arrays, schedule,
                                                         (context[0], context[1] & np.array(keep)), context_until=s)
    if baseline is not None:
        generated["baseline"] = trainer.generate(baseline, arrays, schedule)
    ibi_real, _ = pt.derived_ibi(real, config)
    hrv_real = vbs.window_hrv(ibi_real)
    var_real = window_variability(ibi_real)
    scores, tables, real_by_stage = {}, [], {}
    for name, gen in generated.items():
        summary, _ = pt.validation_metrics(gen, real, owners, config)
        ibi_gen, _ = pt.derived_ibi(gen, config)
        rows = vbs.stage_rows(name, None, stages, owners, ibi_gen, ibi_real, vbs.window_hrv(ibi_gen), hrv_real)
        variability = variability_rows(name, stages, window_variability(ibi_gen), var_real)
        tables.append(vbs.table(rows, name) + "\n" + variability_table(variability, name))
        by_stage = {r["stage"]: {k: r.get(k) for k in ("windows", "w1_ms", "hr_gen", "sdnn_gen", "rmssd_gen")}
                    for r in rows}
        for v in variability:
            by_stage[v["stage"]].update({k: v[k] for k in ("drift_ms", "beat_to_beat_ms", "spike_share")})
        real_by_stage = {r["stage"]: {k: r.get(k) for k in ("windows", "hr_real", "sdnn_real", "rmssd_real")}
                         for r in rows}
        for v in variability:
            real_by_stage[v["stage"]].update({k: v[f"real_{k}"] for k in ("drift_ms", "beat_to_beat_ms",
                                                                          "spike_share")})
        scores[name] = dict({k: summary[k] for k in SUMMARY_KEYS}, by_stage=by_stage)
    arrays_out = dict(real=real.astype(np.float32), stages=stages, owners=np.array(owners),
                      window_rows=np.array([row for _, row in windows]),
                      **{f"gen_{name}": gen.astype(np.float32) for name, gen in generated.items()})
    return scores, real_by_stage, tables, arrays_out


def main(argv=None):
    import torch

    args = parse_args(argv)
    run = args.run.expanduser().resolve()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, weights, config, path = load(run, args.checkpoint, device)
    trainer = pt.Trainer(config, run, device=str(device), log=lambda *_: None)
    if trainer.cohort.scaler["subjects"] != weights["scaler"]["subjects"]:
        raise SystemExit("The rebuilt training participants differ from the checkpoint's")
    arrays, owners = trainer._validation_arrays()
    context = trainer._validation_context()
    schedule = pt.build_diffusion(config, device)
    bad = [s for s in args.switch_steps if not 0 < s < schedule["T"]]
    if bad:
        raise SystemExit(f"--switch-steps must lie in 1 .. {schedule['T'] - 1}: {bad}")
    steps = sorted({min(schedule["T"] - 1, int(round(f * schedule["T"]))) for f in STEP_FRACTIONS})
    result = dict(run=str(run), checkpoint=str(path), checkpoint_epoch=weights.get("epoch"), device=str(device),
                  validation_windows=len(arrays),
                  with_previous=float(context[1][:, 0].mean()), with_next=float(context[1][:, 1].mean()),
                  denoising=denoising(model, arrays, context, schedule, device, config["validation"]["batch_size"],
                                      steps, args.seed))
    tables, sampled_arrays = [], None
    if args.sample:
        baseline_path = args.baseline or config["context"].get("init_checkpoint")
        baseline = load_baseline(Path(baseline_path), weights, device) if baseline_path else None
        result["baseline"] = str(baseline_path) if baseline_path else None
        result["switch_steps"] = list(args.switch_steps)
        result["sampling"], result["sampling_real_by_stage"], tables, sampled_arrays = sample_variants(
            trainer, model, baseline, arrays, owners, context, schedule, config, args.switch_steps)
    if args.output_dir is None:
        output = DEFAULT_OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    else:
        output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    text = json.dumps(result, indent=1, default=float)
    (output / "context_check.json").write_text(text, encoding="utf-8")
    print(text)
    if sampled_arrays is not None:
        np.savez_compressed(output / "sampled_windows.npz", **sampled_arrays)
        (output / "sampling_by_stage.txt").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
        print("\n\n".join(tables))
    print(json.dumps(dict(written=str(output / "context_check.json"))))
    return result


if __name__ == "__main__":
    main()
