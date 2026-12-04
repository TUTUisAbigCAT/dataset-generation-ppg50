r"""Whole nights from a context (neighbour) model, left to right (GPU; reads the run, writes OUT only).

  python scripts/generate_context_nights.py --run CONTEXT_RUN [--checkpoint 20] --output-dir OUT
                                            [--subjects S ...] [--seed 20261123] [--max-hours 1.75]

The neighbour rule is context_night_check.py's rollout: window t sees the window just generated for t-1
when epoch t-1 is exactly 30 s earlier (the first window and a window after a gap in the recording get no
neighbour), and t+1 is always masked. Every epoch of the night is generated with the night's real
conditions (stage, events, participant), as generate_ppg_nights.py does for the independent model.

All participants move forward together, one 30-s epoch per step (one batch with every night still running),
so a run costs about (longest night in epochs) x (diffusion steps) model calls, whatever the number of
participants. The noise of step k depends only on --seed and k, so a paused run continues exactly: the
windows so far are kept in OUT/rollout/ (windows.f32, state.json; saved every --save-every steps). The job
pauses before --max-hours; rerunning the same command continues. A participant's file is written as soon
as its night is finished; OUT/rollout/windows.f32 is removed once every night is written.

The checkpoint (--checkpoint: last, best, an epoch number of RUN/checkpoints/, or a path) is copied into
OUT/checkpoint.pt first and only that copy is used.

OUT/
  generation.json       checkpoint (source, epoch, sha256), run, options, data_dir and the neighbour rule
  subjects/<SID>.npz    generated_ppg [n, 1500], stages, epoch_index, epoch_ok, apnea_25hz: the fields
                        ppg_nights_to_ibi.py reads (python scripts/ppg_nights_to_ibi.py --nights OUT)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_runtime import configure_host_threads
if __name__ == "__main__":
    configure_host_threads(2)

import numpy as np

import ppg_generation as pg
import ppg_training as pt

SCHEMA = "ppg50_context_nights_v1"
RULE = ("rollout: t-1 = the window just generated when epoch t-1 is exactly 30 s earlier (none at the first "
        "window or after a gap), t+1 masked")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder of a context model")
    parser.add_argument("--checkpoint", default="last", help="last, best, an epoch number (checkpoints/) or a path")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", default=None, help="default: every participant of the run's cohort")
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--batch-size", type=int, default=128, help="windows per model call (larger steps are split)")
    parser.add_argument("--save-every", type=int, default=20, help="steps between saves of OUT/rollout/")
    parser.add_argument("--max-hours", type=float, default=None, help="pause cleanly before this many hours")
    parser.add_argument("--device", default=None, help="cuda (default when available) or cpu")
    parser.add_argument("--allow-cpu", action="store_true", help="permit generation without CUDA (tests only)")
    return parser.parse_args(argv)


def checkpoint_source(run, name):
    if name in ("last", "best"):
        return run / f"{name}.pt"
    if str(name).isdigit():
        return run / "checkpoints" / f"epoch_{int(name):03d}.pt"
    path = Path(name).expanduser()
    return path if path.is_absolute() else (run / path if (run / path).exists() else path.resolve())


def load_model(path, device):
    """(model, weights, config) of a context checkpoint, with the EMA weights when it has them."""
    import torch

    weights = torch.load(path, map_location="cpu", weights_only=False)
    if weights.get("schema") != pt.SCHEMA:
        raise SystemExit(f"{path} is not a {pt.SCHEMA} checkpoint")
    config = pt.load_config(None, weights["config"])
    if not pt.context_enabled(config):
        raise SystemExit(f"{path} is not a context model; use generate_ppg_nights.py")
    if config["window_epochs"] != 1:
        raise SystemExit("Night generation supports models with window_epochs = 1")
    model = pt.build_model(config, len(weights["channels"]))
    model.load_state_dict(weights["ema"] if weights.get("ema") is not None else weights["model"])
    return model.to(device).eval(), weights, config


def step_seed(seed, epoch):
    return (int(seed) * 1_000_003 + int(epoch)) % (2 ** 63)


def sample_batch(model, conditions, schedule, device, generator, context):
    import torch

    c = torch.from_numpy(np.ascontiguousarray(conditions)).to(device)
    ctx = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in context)
    return pt.sample(model, c, schedule, generator=generator, context=ctx).cpu().numpy()


def save_npz(path, arrays):
    temporary = path.with_name("." + path.stem + ".partial.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def write_json(path, value):
    temporary = path.with_name("." + path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=1, default=float), encoding="utf-8")
    os.replace(temporary, path)


class Rollout:
    """The nights of `subjects` generated left to right; windows in a memory map so a run can pause."""

    def __init__(self, cohort, subjects, config, folder):
        self.cohort, self.subjects, self.config = cohort, list(subjects), config
        self.lengths = [int(cohort.records[s]["stages"].size) for s in self.subjects]
        self.columns = pt.context_channels(config)
        self.samples = pt.window_samples(config)
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        shape = (len(self.subjects), max(self.lengths), self.samples)
        path = folder / "windows.f32"
        self.windows = np.memmap(path, dtype=np.float32, mode="r+" if path.is_file() else "w+", shape=shape)

    def contiguous(self, i, k):
        index = self.cohort.records[self.subjects[i]]["epoch_index"]
        return k > 0 and int(index[k]) - int(index[k - 1]) == 1

    def step(self, model, schedule, device, generator, k, batch_size, sampler=None):
        """Generate epoch k of every night that has one; returns the indices of the nights it covered."""
        sampler = sampler or sample_batch
        active = [i for i, n in enumerate(self.lengths) if k < n]
        conditions = np.stack([self.cohort.window_array(self.subjects[i], k) for i in active])
        neighbours = np.zeros((len(active), 2, self.samples, len(self.columns)), np.float32)
        available = np.zeros((len(active), 2), bool)
        for a, i in enumerate(active):
            if self.contiguous(i, k):
                previous = self.cohort.window_array(self.subjects[i], k - 1)[:, self.columns]
                previous[:, 0] = self.windows[i, k - 1]
                neighbours[a, 0], available[a, 0] = previous, True
        out = [sampler(model, conditions[lo:lo + batch_size], schedule, device, generator,
                       (neighbours[lo:lo + batch_size], available[lo:lo + batch_size]))
               for lo in range(0, len(active), batch_size)]
        self.windows[active, k] = np.concatenate(out).astype(np.float32)
        return active

    def night(self, i):
        sid = self.subjects[i]
        r = self.cohort.records[sid]
        return dict(schema=np.array(SCHEMA), subject=np.array(sid), generated_ppg=np.array(self.windows[i, :self.lengths[i]]),
                    stages=r["stages"].astype(np.int8), epoch_index=r["epoch_index"], epoch_ok=r["epoch_ok"],
                    apnea_25hz=r["apnea"][:, ::2].astype(np.uint8), neighbour_rule=np.array(RULE))


def main(argv=None, *, sampler=None):
    import torch

    cli = parse_args(argv)
    run = cli.run.expanduser().resolve()
    source = checkpoint_source(run, cli.checkpoint)
    output = cli.output_dir.expanduser().resolve()
    manifest_path, frozen = output / "generation.json", output / "checkpoint.pt"
    device = torch.device(cli.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda" and not cli.allow_cpu:
        raise SystemExit("CUDA is required (use --allow-cpu only for tests)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if manifest is not None:
        first = Path(manifest["checkpoint"]["source"]).resolve()
        if first != source.resolve():
            raise SystemExit(f"{output} was generated from {first}, not {source}; use a new --output-dir")
        if pg.sha256_file(frozen) != manifest["checkpoint"]["sha256"]:
            raise SystemExit(f"{frozen} changed since the first run; use a new --output-dir")
    elif not source.is_file():
        raise SystemExit(f"Checkpoint not found: {source}")
    model, weights, config = load_model(frozen if manifest else source, device)
    cohort = pt.PpgCohort(config)
    cohort.scaler = weights["scaler"]
    subjects = sorted(cli.subjects or cohort.subjects)
    unknown = sorted(set(subjects) - set(cohort.subjects))
    if unknown:
        raise SystemExit(f"Not in the run's cohort (no extraction file, no participant info, or excluded): {unknown}")
    options = dict(seed=cli.seed, subjects=subjects, neighbour_rule=RULE)
    if manifest is not None and {k: manifest["options"].get(k) for k in options} != options:
        raise SystemExit(f"{output} was started with other options (seed, participants); use a new --output-dir")
    (output / "subjects").mkdir(parents=True, exist_ok=True)
    if manifest is None:
        shutil.copy2(source, frozen)
        manifest = dict(schema=SCHEMA, checkpoint=dict(source=str(source), sha256=pg.sha256_file(frozen),
                                                       epoch=weights.get("epoch"), validation=weights.get("validation")),
                        run=str(run), options=dict(options, batch_size=cli.batch_size), data_dir=config["data_dir"],
                        context=config["context"])
        write_json(manifest_path, manifest)

    state_path = output / "rollout" / "state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file()
             else dict(next_epoch=0, written=[]))
    total = max(int(cohort.records[s]["stages"].size) for s in subjects)
    written = set(state["written"])
    if state["next_epoch"] >= total and written >= set(subjects):
        result = dict(event="done", status="completed", written=len(written), remaining=0, next_epoch=total,
                      epochs_longest_night=total, output_directory=str(output))
        print(json.dumps(result), flush=True)
        return result
    rollout = Rollout(cohort, subjects, config, output / "rollout")

    def write_finished(k_done):
        for i, sid in enumerate(subjects):
            if sid not in written and rollout.lengths[i] <= k_done:
                save_npz(output / "subjects" / f"{sid}.npz", rollout.night(i))
                written.add(sid)

    def save(k_next):
        rollout.windows.flush()
        write_finished(k_next)
        write_json(state_path, dict(next_epoch=k_next, written=sorted(written), epochs=total,
                                    checkpoint_sha256=manifest["checkpoint"]["sha256"]))

    print(json.dumps(dict(status="generating", checkpoint=manifest["checkpoint"]["source"],
                          checkpoint_epoch=manifest["checkpoint"].get("epoch"), participants=len(subjects),
                          epochs_longest_night=total, epochs_total=int(sum(rollout.lengths)),
                          start_epoch=state["next_epoch"], output_directory=str(output), device=str(device)),
                     default=float), flush=True)
    schedule = pt.build_diffusion(config, device)
    started, durations, k = time.time(), [], state["next_epoch"]
    paused = False
    while k < total:
        t0 = time.time()
        generator = torch.Generator().manual_seed(step_seed(cli.seed, k))
        active = rollout.step(model, schedule, device, generator, k, cli.batch_size, sampler)
        durations.append(time.time() - t0)
        k += 1
        if k % cli.save_every == 0 or k == total:
            save(k)
        if k % 25 == 0 or k == total:
            recent = float(np.mean(durations[-25:]))
            print(json.dumps(dict(event="progress", epoch=k, of=total, nights_running=len(active),
                                  seconds_per_epoch=round(recent, 2), written=len(written),
                                  hours_left_estimate=round(recent * (total - k) / 3600.0, 2))), flush=True)
        if (cli.max_hours is not None and k < total
                and (time.time() - started + 1.5 * max(durations[-25:])) / 3600.0 > cli.max_hours):
            save(k)
            paused = True
            break
    if not paused:
        save(total)
        del rollout.windows
        (output / "rollout" / "windows.f32").unlink(missing_ok=True)
    status = "paused" if paused else "completed"
    result = dict(event="done", status=status, written=len(written), remaining=len(subjects) - len(written),
                  next_epoch=k, epochs_longest_night=total, output_directory=str(output))
    if paused:
        result["rerun_same_command"] = True
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
