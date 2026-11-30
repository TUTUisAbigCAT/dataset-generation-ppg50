r"""Is a context model (context_model.py) using its neighbours? Reads a run; writes a new folder only.

  python scripts/check_context.py RUN_DIR [--checkpoint last|best|<epoch>] [--sample] [--device cuda] [--output-dir DIR]

On the run's validation windows (rebuilt from its config, with their real neighbours) and the checkpoint's EMA
weights, three versions of the same model on the same noise: real neighbours, t+1 masked, both masked (the base
model's path):
  attention_share   per residual block, |what the attention adds to h| / |h| with the real neighbours
                    (0: the context is not used), by diffusion step;
  denoising         epsilon MSE and x0 MSE by diffusion step; x0 = (x_t - sqrt(1 - abar) eps) / sqrt(abar), the
                    error that matters at high noise, where epsilon is easy and the heart rate is not;
  --sample          the whole reverse process with real vs both-masked neighbours (the training's validation
                    noise): IBI W1, mean IBI bias, beats per window (ppg_training.validation_metrics).
Writes context_check.json (also printed). GPU recommended for --sample (2 x the validation of one epoch).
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

DEFAULT_OUTPUT = Path("/home/yxtao/links/scratch/dataset-generation-ppg50/context_check")
STEP_FRACTIONS = (0.1, 0.25, 0.4, 0.5, 0.6)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run folder of a context model")
    parser.add_argument("--checkpoint", default="last", help="last, best or an epoch number (checkpoints/)")
    parser.add_argument("--sample", action="store_true", help="also run the whole reverse process twice")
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
    steps = sorted({min(schedule["T"] - 1, int(round(f * schedule["T"]))) for f in STEP_FRACTIONS})
    result = dict(run=str(run), checkpoint=str(path), checkpoint_epoch=weights.get("epoch"), device=str(device),
                  validation_windows=len(arrays),
                  with_previous=float(context[1][:, 0].mean()), with_next=float(context[1][:, 1].mean()),
                  denoising=denoising(model, arrays, context, schedule, device, config["validation"]["batch_size"],
                                      steps, args.seed))
    if args.sample:
        real = arrays[:, :, 0]
        sampled = {}
        for name, available in (("real", context[1]), ("both_masked", np.zeros_like(context[1]))):
            generated = trainer.generate(model, arrays, schedule, (context[0], available))
            summary, _ = pt.validation_metrics(generated, real, owners, config)
            sampled[name] = {k: summary[k] for k in ("ibi_w1_ms", "ibi_mean_bias_ms", "beats_per_window_gen",
                                                     "beats_per_window_real", "valid_fraction_gen", "std_gen")}
        result["sampling"] = sampled
    if args.output_dir is None:
        output = DEFAULT_OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    else:
        output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    text = json.dumps(result, indent=1, default=float)
    (output / "context_check.json").write_text(text, encoding="utf-8")
    print(text)
    print(json.dumps(dict(written=str(output / "context_check.json"))))
    return result


if __name__ == "__main__":
    main()
