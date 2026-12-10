"""Conditional diffusion on 50 Hz PPG epochs extracted by ppg_extraction.py (DREAMT 2.2.0).

Model and diffusion are the ones of the IBI work: the SSSD-S4 imputer (TSImputers), a 200-step
linear_power schedule ending at alpha_bar = 1e-8, epsilon-MSE on the signal channel only, parameter
EMA for evaluation, and the DDPM reverse step with the posterior standard deviation. What changes:

  * data: one window = `window_epochs` consecutive 30-s epochs of the stored 50 Hz PPG (1500 samples
    per epoch); by default only epochs with epoch_ok (teacher's step 4) are used;
  * channels: PPG, stage one-hot, AHI/BMI/AGE z-scores, gender F/M, optionally a 0/1
    respiratory-event channel per sample (any of the four DREAMT event columns) and, with hr_condition,
    the epoch's heart-rate level and beat-to-beat spread from the real PPG (hr_condition.py). The stage one-hot is
    W, Light = N1+N2, REM, Deep with stage_condition "light" (the default, and what a checkpoint without
    the key used) or W, N1, N2, REM, Deep with "n1n2";
  * normalization: per window, PPG minus its median divided by half its 1-99 % range, clipped to
    +-3 (wrist BVP amplitude is arbitrary; the PPG -> IBI path is scale invariant);
  * checkpoint selection: several validation participants (S092 is never one of them by default),
    chosen from the extraction report (regular ECG rhythm, good PPG, E4 clock within 3 s of the PSG)
    and spread over AHI. Every epoch
    the EMA model generates their windows, generated and real windows go through the same
    ppg_extraction.ppg_to_ibi, and the mean per-participant Wasserstein-1 distance between generated
    and real IBI values (ms) selects best.pt.
"""
from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

import hr_condition as hr
import ppg_extraction as px

SCHEMA = "ppg50_training_v1"
FS = px.FS_PPG
EPOCH_SAMPLES = px.EPOCH_PPG
STAGE_NAMES = ("W", "Light", "REM", "Deep")
STAGE_TO_CLASS = np.array([0, 1, 1, 3, 2], dtype=np.int64)       # W, N1, N2, N3, R -> W, Light, Light, Deep, REM
# stage one-hot layouts: names in channel order, and extraction code (W, N1, N2, N3, R) -> channel
STAGE_LAYOUTS = dict(light=(STAGE_NAMES, STAGE_TO_CLASS),
                     n1n2=(("W", "N1", "N2", "REM", "Deep"), np.array([0, 1, 2, 4, 3], dtype=np.int64)))
CONTINUOUS = ("AHI", "BMI", "AGE")
BASE_CHANNELS = ("PPG",) + tuple("stage_" + s for s in STAGE_NAMES) + CONTINUOUS + ("gender_F", "gender_M")
APNEA_CHANNEL = "apnea_event"

DEFAULTS = dict(
    data_dir="/home/yxtao/links/scratch/WatchSleepProcessedDataset/DREAMT22_PPG50",
    metadata_path="/home/yxtao/links/scratch/dreamt/physionet.org/files/dreamt/2.2.0/participant_info.csv",
    output_root="/home/yxtao/links/scratch/dataset-generation-ppg50/runs",
    exclude_subjects=[],
    epoch_filter="epoch_ok",
    window_epochs=1,
    stage_condition="light",
    apnea_condition=True,
    normalization=dict(low_percentile=1.0, high_percentile=99.0, clip=3.0),
    validation=dict(subjects=None, n_subjects=8, never=["S092"], windows_per_subject=32, batch_size=64,
                    seed=20261122, held_out=False, min_median_sqi=0.9, min_epoch_ok_fraction=0.95,
                    max_abs_lag_s=3.0),
    training=dict(epochs=50, batch_size=32, lr=1e-4, ema_decay=0.9999, s4_dropout=0.03, seed=42, num_workers=4,
                  log_every=200, max_steps_per_epoch=None),
    model=dict(num_res_layers=4, res_channels=64, skip_channels=64, s4_dstate=64,
               diff_step_embed_in=32, diff_step_embed_mid=64, diff_step_embed_out=64),
    diffusion=dict(timesteps=200, beta_0=1e-4, beta_T=0.02, diffusion_schedule="linear_power",
                   terminal_alpha_bar=1e-8),
    # cross-attention to the windows t-1 and t+1 (context_model.py); off: the independent-window model
    context=dict(enabled=False, patch_samples=10, encoder_layers=2, heads=4, rope_min_period_s=1.0,
                 rope_max_period_s=200.0, drop_prev=0.15, drop_next=0.3, init_checkpoint=None, attention="cross"),
    # heart-rate level and spread of the real epoch as two more condition channels (hr_condition.py); off: none
    hr_condition=dict(hr.DEFAULTS),
    # start from this checkpoint of the same training participants (any model; new hr channels start at zero
    # weight, a context part missing from it starts new); context.init_checkpoint is the older way for context runs
    init_checkpoint=None,
)


# --------------------------------------------------------------------------- configuration
def _merge(defaults, given, path=""):
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown configuration keys {sorted(path + k for k in unknown)}")
    merged = {}
    for key, value in defaults.items():
        if key in given and isinstance(value, dict) and value and isinstance(given[key], dict):
            merged[key] = _merge(value, given[key], path + key + ".")
        else:
            merged[key] = copy.deepcopy(given.get(key, value))
    return merged


def load_config(path=None, overrides=None):
    given = {}
    if path is not None:
        given = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(given, dict):
            raise ValueError("Configuration must be a JSON object")
    config = _merge(DEFAULTS, given)
    if overrides:
        config = _merge(config, overrides)
    if config["epoch_filter"] not in ("epoch_ok", "all"):
        raise ValueError("epoch_filter must be 'epoch_ok' or 'all'")
    if config["stage_condition"] not in STAGE_LAYOUTS:
        raise ValueError(f"stage_condition must be one of {sorted(STAGE_LAYOUTS)}")
    if not isinstance(config["window_epochs"], int) or config["window_epochs"] < 1:
        raise ValueError("window_epochs must be a positive integer")
    t = config["training"]
    if t["epochs"] < 1 or t["batch_size"] < 1 or not t["lr"] > 0 or not 0 <= t["ema_decay"] < 1:
        raise ValueError("training needs positive epochs/batch_size/lr and ema_decay in [0, 1)")
    v = config["validation"]
    if v["windows_per_subject"] < 1 or v["batch_size"] < 1 or (v["subjects"] is None and v["n_subjects"] < 1):
        raise ValueError("validation needs positive windows_per_subject, batch_size and n_subjects")
    c = config["context"]
    if c["enabled"]:
        dim = 2 * config["model"]["res_channels"]
        if config["window_epochs"] != 1:
            raise ValueError("context needs window_epochs = 1 (the neighbours are the epochs before and after)")
        if not isinstance(c["patch_samples"], int) or c["patch_samples"] < 1 or window_samples(config) % c["patch_samples"]:
            raise ValueError("context.patch_samples must be a positive divisor of the window length")
        if not isinstance(c["heads"], int) or c["heads"] < 1 or dim % c["heads"] or (dim // c["heads"]) % 2:
            raise ValueError("context.heads must divide 2 * res_channels into an even head size")
        if not isinstance(c["encoder_layers"], int) or c["encoder_layers"] < 0:
            raise ValueError("context.encoder_layers must be a non-negative integer")
        if not 0 < c["rope_min_period_s"] < c["rope_max_period_s"]:
            raise ValueError("context needs 0 < rope_min_period_s < rope_max_period_s")
        if not (0 <= c["drop_prev"] <= 1 and 0 <= c["drop_next"] <= 1):
            raise ValueError("context.drop_prev and drop_next are probabilities")
        if c["attention"] not in ("cross", "self"):
            raise ValueError("context.attention is 'cross' or 'self'")
    hr.check(config["hr_condition"])
    if config["init_checkpoint"] and c.get("init_checkpoint"):
        raise ValueError("set init_checkpoint or context.init_checkpoint, not both")
    return config


def context_enabled(config):
    """True for a model that attends to the neighbouring windows; a config without the key has none."""
    return bool(config.get("context", {}).get("enabled"))


def context_channels(config):
    """Channel indices of a neighbour window: PPG, stage one-hot and event flags (not the participant's)."""
    return [i for i, name in enumerate(channel_names(config))
            if name == "PPG" or name.startswith("stage_") or name == APNEA_CHANNEL]


def stage_layout(config):
    """(stage names in channel order, extraction code -> channel); a config without the key is "light"."""
    return STAGE_LAYOUTS[config.get("stage_condition", "light")]


def channel_names(config):
    names, _ = stage_layout(config)
    return (("PPG",) + tuple("stage_" + s for s in names) + CONTINUOUS + ("gender_F", "gender_M")
            + ((APNEA_CHANNEL,) if config["apnea_condition"] else ()) + (hr.HR_CHANNELS if hr.enabled(config) else ()))


def window_samples(config):
    return config["window_epochs"] * EPOCH_SAMPLES


# --------------------------------------------------------------------------- data
def normalize_window(ppg, options):
    """Median-centred PPG divided by half its low-high percentile range, clipped to +-clip."""
    ppg = np.asarray(ppg, dtype=np.float64)
    low, high = np.percentile(ppg, [options["low_percentile"], options["high_percentile"]])
    scale = (high - low) / 2.0
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.zeros_like(ppg, dtype=np.float32)
    return np.clip((ppg - np.median(ppg)) / scale, -options["clip"], options["clip"]).astype(np.float32)


def read_participants(path):
    import pandas as pd

    frame = pd.read_csv(path, dtype={"SID": str})
    missing = {"SID", "AHI", "BMI", "AGE", "GENDER"} - set(frame.columns)
    if missing:
        raise ValueError(f"participant_info.csv lacks {sorted(missing)}")
    frame["SID"] = frame["SID"].str.strip()
    return frame.set_index("SID")


class PpgCohort:
    """All extracted participants in memory (PPG float32, stages, event flags, epoch_ok)."""

    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config["data_dir"])
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"data_dir does not exist: {self.data_dir}")
        participants = read_participants(config["metadata_path"])
        files = sorted(p for p in self.data_dir.glob("S*.npz") if not p.name.startswith("."))
        excluded = set(config["exclude_subjects"])
        self.subjects, self.records, self.skipped, paths = [], {}, {}, {}
        for path in files:
            sid = path.stem
            if sid in excluded:
                self.skipped[sid] = "excluded by configuration"
                continue
            if sid not in participants.index:
                self.skipped[sid] = "not in participant_info.csv"
                continue
            with np.load(path) as z:
                schema = str(z["schema"]) if "schema" in z.files else ""
                if not schema.startswith("dreamt_ppg50_extraction_"):
                    self.skipped[sid] = f"not a PPG extraction file ({schema or 'no schema'})"
                    continue
                record = dict(ppg=z["ppg"].astype(np.float32), stages=z["stages"].astype(np.int64),
                              epoch_index=z["epoch_index"].astype(np.int64), epoch_ok=z["epoch_ok"].astype(bool),
                              apnea=z["events"].max(axis=2).astype(np.uint8), schema=schema,
                              epoch_start_s=z["epoch_start_s"].astype(np.float64) if "epoch_start_s" in z.files else None)
            row = participants.loc[sid]
            gender = str(row["GENDER"]).strip().upper()
            continuous = np.array([float(row[c]) for c in CONTINUOUS])
            if gender not in ("F", "M") or not np.isfinite(continuous).all():
                self.skipped[sid] = "incomplete participant conditions"
                continue
            record.update(continuous=continuous, gender=gender, sid=sid)
            self.records[sid] = record
            self.subjects.append(sid)
            paths[sid] = path
        if not self.subjects:
            raise ValueError(f"No usable PPG extraction files in {self.data_dir}")
        if hr.enabled(config):
            options = hr.options(config)
            cache = options["cache_dir"] or str(Path(config["output_root"]) / "hr_epoch_stats")
            stats = hr.all_stats([paths[s] for s in self.subjects], cache, options["workers"])
            for sid in self.subjects:
                r = self.records[sid]
                r["hr"], r["hr_usable"] = hr.conditions(stats[sid], r["epoch_index"], r["epoch_ok"], options,
                                                        filter_ok=config["epoch_filter"] == "epoch_ok")
        self.report = {}
        report_path = self.data_dir / "report.json"
        if report_path.is_file():
            self.report = json.loads(report_path.read_text(encoding="utf-8")).get("subjects", {})

    def windows(self, sids):
        """(sid, first epoch row) of every window of window_epochs consecutive, usable epochs."""
        count = self.config["window_epochs"]
        out = []
        for sid in sids:
            r = self.records[sid]
            usable = r["epoch_ok"] if self.config["epoch_filter"] == "epoch_ok" else np.ones(r["stages"].size, bool)
            n = r["stages"].size
            for first in range(0, n - count + 1, count):
                rows = slice(first, first + count)
                if usable[rows].all() and np.all(np.diff(r["epoch_index"][rows]) == 1):
                    out.append((sid, first))
        return out

    def fit_scaler(self, sids):
        values = np.stack([self.records[s]["continuous"] for s in sids])
        mean, std = values.mean(axis=0), values.std(axis=0)
        std = np.where(std > 0, std, 1.0)
        self.scaler = dict(subjects=list(sids), continuous=list(CONTINUOUS), mean=mean.tolist(), std=std.tolist())
        if hr.enabled(self.config):
            values = np.concatenate([self.records[s]["hr"][self.records[s]["hr_usable"]] for s in sids])
            if not len(values):
                raise ValueError("hr_condition: no usable epochs in the training participants")
            spread = values.std(axis=0)
            self.scaler["hr_condition"] = dict(channels=list(hr.HR_CHANNELS), mean=values.mean(axis=0).tolist(),
                                               std=np.where(spread > 0, spread, 1.0).tolist(),
                                               usable_epochs=int(len(values)))
        return self.scaler

    def window_array(self, sid, first):
        r = self.records[sid]
        count = self.config["window_epochs"]
        length = count * EPOCH_SAMPLES
        channels = channel_names(self.config)
        array = np.empty((length, len(channels)), dtype=np.float32)
        array[:, 0] = normalize_window(r["ppg"][first:first + count].reshape(-1), self.config["normalization"])
        names, to_channel = stage_layout(self.config)
        k = len(names)
        stage = to_channel[np.repeat(r["stages"][first:first + count], EPOCH_SAMPLES)]
        array[:, 1:1 + k] = np.eye(k, dtype=np.float32)[stage]
        array[:, 1 + k:4 + k] = (r["continuous"] - np.asarray(self.scaler["mean"])) / np.asarray(self.scaler["std"])
        array[:, 4 + k] = float(r["gender"] == "F")
        array[:, 5 + k] = float(r["gender"] == "M")
        if self.config["apnea_condition"]:
            array[:, 6 + k] = r["apnea"][first:first + count].reshape(-1)
        if hr.enabled(self.config):
            s = self.scaler["hr_condition"]
            values = r["hr"][first:first + count]
            values = np.where(np.isfinite(values), values, np.asarray(s["mean"]))      # no usable epoch at all
            z = (values - np.asarray(s["mean"])) / np.asarray(s["std"])
            array[:, -len(hr.HR_CHANNELS):] = np.repeat(z, EPOCH_SAMPLES, axis=0)
        return array

    def neighbour_rows(self, sid, row):
        """(row of epoch t-1 or None, row of t+1 or None): only a usable epoch exactly 30 s away."""
        r = self.records[sid]
        usable = r["epoch_ok"] if self.config["epoch_filter"] == "epoch_ok" else np.ones(r["stages"].size, bool)
        out = []
        for step in (-1, 1):
            other = row + step
            ok = (0 <= other < r["stages"].size and usable[other]
                  and r["epoch_index"][other] - r["epoch_index"][row] == step)
            out.append(int(other) if ok else None)
        return tuple(out)

    def context_arrays(self, sid, row):
        """(neighbours [2, L, C_context] float32, available [2] bool) of the window at `row`; zeros if missing."""
        rows = self.neighbour_rows(sid, row)
        columns = context_channels(self.config)
        neighbours = np.zeros((2, window_samples(self.config), len(columns)), dtype=np.float32)
        for side, other in enumerate(rows):
            if other is not None:
                neighbours[side] = self.window_array(sid, other)[:, columns]
        return neighbours, np.array([other is not None for other in rows])


def select_validation_subjects(cohort, config):
    """Explicit list, or n_subjects eligible participants spread evenly over AHI (never `never`)."""
    v = config["validation"]
    never = set(v["never"])
    if v["subjects"] is not None:
        chosen = [s for s in v["subjects"]]
        bad = [s for s in chosen if s in never or s not in cohort.records]
        if bad:
            raise ValueError(f"Validation subjects not usable or forbidden: {bad}")
        return chosen, dict(policy="explicit list")
    eligible, reasons = [], {}
    for sid in cohort.subjects:
        info = cohort.report.get(sid, {})
        alignment = info.get("alignment") or {}
        if sid in never:
            reasons[sid] = "never used for validation"
        elif alignment.get("ecg_irregular"):
            reasons[sid] = "irregular ECG rhythm"
        elif info and (info.get("median_sqi") or 0) < v["min_median_sqi"]:
            reasons[sid] = "low PPG quality"
        elif info and (info.get("epoch_ok_fraction") or 0) < v["min_epoch_ok_fraction"]:
            reasons[sid] = "too few usable epochs"
        elif alignment.get("lag_median_s") is not None and abs(alignment["lag_median_s"]) > v["max_abs_lag_s"]:
            reasons[sid] = "E4 clock far from PSG (stage labels shifted)"
        else:
            eligible.append(sid)
    if len(eligible) < v["n_subjects"]:
        raise ValueError(f"Only {len(eligible)} eligible validation participants; need {v['n_subjects']}")
    eligible.sort(key=lambda s: (cohort.records[s]["continuous"][0], s))
    picks = np.unique(np.round(np.linspace(0, len(eligible) - 1, v["n_subjects"])).astype(int))
    chosen = [eligible[i] for i in picks]
    return chosen, dict(policy=f"{v['n_subjects']} eligible participants evenly spaced by AHI",
                        eligible=len(eligible), not_eligible=reasons,
                        ahi={s: float(cohort.records[s]["continuous"][0]) for s in chosen})


def select_validation_windows(cohort, sids, per_subject):
    selected = []
    for sid in sids:
        candidates = cohort.windows([sid])
        if not candidates:
            continue
        index = np.unique(np.round(np.linspace(0, len(candidates) - 1, min(per_subject, len(candidates)))).astype(int))
        selected.extend(candidates[i] for i in index)
    return selected


# --------------------------------------------------------------------------- model and diffusion
def materialize_storage(model):
    """Give every parameter and buffer its own dense storage (same values).

    The S4 constructor registers B, P and w as einops-repeated views with stride 0 across the H
    features although tie_state=False: in-place optimizer updates then write many gradients into one
    memory cell, and checkpoints cannot be loaded back (resume). Dense copies make the H copies
    independent, as tie_state=False intends.
    """
    import torch

    changed = []
    for module_name, module in model.named_modules():
        for name, parameter in list(module._parameters.items()):
            if parameter is None or parameter.is_contiguous() and 0 not in parameter.stride():
                continue
            dense = torch.nn.Parameter(parameter.detach().clone(memory_format=torch.contiguous_format),
                                       requires_grad=parameter.requires_grad)
            dense.__dict__.update(parameter.__dict__)
            module._parameters[name] = dense
            changed.append(f"{module_name}.{name}")
        for name, buffer in list(module._buffers.items()):
            if buffer is not None and (not buffer.is_contiguous() or 0 in buffer.stride()):
                module._buffers[name] = buffer.detach().clone(memory_format=torch.contiguous_format)
                changed.append(f"{module_name}.{name}")
    return changed


def build_model(config, in_channels):
    from TSImputers.SSSDS4Imputer import SSSDS4Imputer

    m = config["model"]
    arguments = (in_channels, m["res_channels"], m["skip_channels"], 1, m["num_res_layers"],
                 m["diff_step_embed_in"], m["diff_step_embed_mid"], m["diff_step_embed_out"],
                 window_samples(config), m["s4_dstate"], config["training"]["s4_dropout"], True, True)
    if context_enabled(config):
        from context_model import ContextSSSDS4Imputer

        c = config["context"]
        model = ContextSSSDS4Imputer(*arguments, context_channels=len(context_channels(config)),
                                     patch_samples=c["patch_samples"], encoder_layers=c["encoder_layers"],
                                     heads=c["heads"], rope_periods_s=(c["rope_min_period_s"], c["rope_max_period_s"]),
                                     attention=c.get("attention", "cross"))
    else:
        model = SSSDS4Imputer(*arguments)
    materialize_storage(model)
    return model


INIT_CONV_WEIGHT = "init_conv.0.conv.parametrizations.weight.original1"     # weight-norm direction [res, C, 1]


def initial_checkpoint(config):
    """init_checkpoint, or for a context run the older context.init_checkpoint; None if neither is set."""
    return config.get("init_checkpoint") or (config["context"].get("init_checkpoint") if context_enabled(config) else None)


def load_initial_weights(model, config, channels, scaler):
    """Start from init_checkpoint (or context.init_checkpoint): a checkpoint of the same fold; None if unset.

    The parameters come from the checkpoint (its EMA weights). Parameters the checkpoint lacks start new: the
    context part of a context run started from an independent model (its zero output projections make the
    model start as that checkpoint). Condition channels the checkpoint lacks may only be the hr_condition
    channels, appended last: their input weights start at zero (the weight-norm direction gets zero columns,
    its norm is unchanged), so the new model again starts as the checkpoint and learns to use them. The
    checkpoint must have been trained on exactly these training participants (the scaler's list), so a
    generator of another fold - trained on this fold's test participants - cannot slip in.
    """
    path = initial_checkpoint(config)
    if not path:
        return None
    import torch
    from context_model import CONTEXT_PREFIXES

    weights = torch.load(path, map_location="cpu", weights_only=False)
    if weights.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} checkpoint")
    saved = weights["config"]
    old = list(weights["channels"])
    added = list(channels)[len(old):]
    if list(channels)[:len(old)] != old or any(c not in hr.HR_CHANNELS for c in added):
        raise ValueError(f"{path} has channels {old}, this run {list(channels)} (only hr_condition channels may be added)")
    for key in ("window_epochs", "apnea_condition", "normalization", "model", "diffusion"):
        if saved.get(key) != config[key]:
            raise ValueError(f"{path}: '{key}' differs from this run")
    if saved.get("stage_condition", "light") != config["stage_condition"]:
        raise ValueError(f"{path}: 'stage_condition' differs from this run")
    if (weights.get("scaler") or {}).get("subjects") != scaler["subjects"]:
        raise ValueError(f"{path} was trained on other participants (another fold?)")
    state = dict(weights["ema"] if weights.get("ema") is not None else weights["model"])
    if added:
        direction = state[INIT_CONV_WEIGHT]
        state[INIT_CONV_WEIGHT] = torch.cat(
            [direction, direction.new_zeros(direction.shape[0], len(added), *direction.shape[2:])], dim=1)
    result = model.load_state_dict(state, strict=False)
    wrong = [k for k in result.missing_keys if not k.startswith(CONTEXT_PREFIXES)] + list(result.unexpected_keys)
    if wrong:
        raise ValueError(f"{path} does not fit the model: {wrong[:5]}")
    return dict(checkpoint=str(path), checkpoint_epoch=weights.get("epoch"),
                checkpoint_ibi_w1_ms=(weights.get("validation") or {}).get("ibi_w1_ms"),
                loaded_tensors=len(state), new_tensors=len(result.missing_keys), added_channels=added)


def drop_context(available, options):
    """Training: hide each neighbour with probability drop_prev / drop_next (independently per window)."""
    import torch

    p = torch.tensor([options["drop_prev"], options["drop_next"]], device=available.device)
    return available.bool() & (torch.rand(available.shape, device=available.device) >= p)


def build_diffusion(config, device):
    from diffusion_schedule import build_diffusion_config

    schedule = build_diffusion_config(dict(config["diffusion"]))
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in schedule.items()}


def diffusion_loss(model, batch, schedule, *, context=None):
    """Epsilon MSE on the PPG channel; the condition channels stay clean (upstream training step).

    context: (neighbours [B, 2, L, C'], available [B, 2]) for a context model; the neighbours stay clean.
    """
    import torch

    steps = torch.randint(schedule["T"], size=(batch.shape[0],), device=batch.device)
    noise = torch.randn(batch.shape[0], batch.shape[1], 1, device=batch.device)
    alpha_bar = schedule["alpha_bars"][steps].reshape(-1, 1, 1)
    noised = batch.clone()
    noised[:, :, :1] = torch.sqrt(alpha_bar) * batch[:, :, :1] + torch.sqrt(1 - alpha_bar) * noise
    extra = () if context is None else (model.encode_context(*context),)
    predicted = model(noised, steps.reshape(-1, 1), *extra)            # [B, 1, L]
    return torch.nn.functional.mse_loss(predicted, noise.permute(0, 2, 1))


def sample(model, conditions, schedule, *, generator=None, context=None):
    """DDPM reverse process for the PPG channel given clean conditions [B, L, C] (channel 0 ignored).

    context: (neighbours, available) as in diffusion_loss, encoded once for all steps.

    x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_t) + sigma_t z, with
    sigma_t = sqrt(beta_t (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)) (posterior standard deviation)
    and no noise at the last step - the corrected upstream pipeline for all-unknown windows.
    """
    import torch

    x = conditions.clone()
    device = x.device
    x[:, :, 0] = torch.randn(x.shape[:2], generator=generator, device="cpu").to(device)
    with torch.no_grad():
        extra = () if context is None else (model.encode_context(*context),)
        for step in range(schedule["T"] - 1, -1, -1):
            times = torch.full((x.shape[0], 1), step, device=device, dtype=torch.long)
            eps = model(x, times, *extra)[:, 0, :]
            alpha, alpha_bar, beta = (schedule[k][step, 0] for k in ("alphas", "alpha_bars", "betas"))
            mean = (x[:, :, 0] - beta / torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha)
            if step > 0:
                variance = beta * (1 - schedule["alpha_bars"][step - 1, 0]) / (1 - alpha_bar)
                z = torch.randn(x.shape[:2], generator=generator, device="cpu").to(device)
                mean = mean + torch.sqrt(variance) * z
            x[:, :, 0] = mean
    return x[:, :, 0]


class EMA:
    def __init__(self, model, decay):
        self.decay, self.updates = float(decay), 0
        self.model = copy.deepcopy(model).eval() if decay > 0 else None
        if self.model is not None:
            self.model.requires_grad_(False)

    def update(self, model):
        if self.model is None:
            return
        import torch

        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        with torch.no_grad():                # S4 buffers are fixed at construction; only parameters move
            for ema_p, p in zip(self.model.parameters(), model.parameters()):
                ema_p.lerp_(p.detach(), 1.0 - decay)

    def evaluation_model(self, model):
        return self.model if self.model is not None else model


# --------------------------------------------------------------------------- validation metrics
def derived_ibi(windows, config):
    """25 Hz IBI of independent windows [N, L] through ppg_extraction.ppg_to_ibi (one block per window)."""
    windows = np.asarray(windows, dtype=np.float64)
    count = config["window_epochs"]
    epochs = windows.reshape(-1, EPOCH_SAMPLES)
    starts = (np.arange(windows.shape[0])[:, None] * 1000.0 + np.arange(count)[None, :] * 30.0).reshape(-1)
    result = px.ppg_to_ibi(epochs, FS, starts)
    return result["ibi"].reshape(windows.shape[0], -1), result["beats_per_epoch"].reshape(windows.shape[0], -1).sum(1)


def log_spectrum(windows):
    from scipy.signal import welch

    freqs, power = welch(np.asarray(windows, dtype=np.float64), fs=FS, nperseg=256, axis=-1)
    band = (freqs >= 0.5) & (freqs <= 8.0)
    return np.log10(np.maximum(power[:, band].mean(axis=0), 1e-12))


def validation_metrics(generated, real, owners, config, *, missing_penalty_ms=2000.0):
    """Per-participant and mean metrics of generated vs real PPG windows (all normalized)."""
    from scipy.stats import wasserstein_distance

    ibi_gen, beats_gen = derived_ibi(generated, config)
    ibi_real, beats_real = derived_ibi(real, config)
    per_subject = {}
    for sid in sorted(set(owners)):
        rows = np.asarray([o == sid for o in owners])
        g, r = ibi_gen[rows], ibi_real[rows]
        g_values, r_values = g[g > 0], r[r > 0]
        w1 = (wasserstein_distance(g_values, r_values) * 1000.0 if g_values.size and r_values.size
              else missing_penalty_ms)
        per_subject[sid] = dict(
            ibi_w1_ms=float(w1),
            ibi_mean_gen_ms=float(g_values.mean() * 1000) if g_values.size else None,
            ibi_mean_real_ms=float(r_values.mean() * 1000) if r_values.size else None,
            ibi_sd_gen_ms=float(g_values.std() * 1000) if g_values.size else None,
            ibi_sd_real_ms=float(r_values.std() * 1000) if r_values.size else None,
            valid_fraction_gen=float((g > 0).mean()), valid_fraction_real=float((r > 0).mean()),
            beats_per_window_gen=float(beats_gen[rows].mean()), beats_per_window_real=float(beats_real[rows].mean()),
            log_psd_distance=float(np.abs(log_spectrum(generated[rows]) - log_spectrum(real[rows])).mean()),
        )
    keys = ("ibi_w1_ms", "valid_fraction_gen", "valid_fraction_real", "beats_per_window_gen",
            "beats_per_window_real", "log_psd_distance")
    summary = {k: float(np.mean([m[k] for m in per_subject.values()])) for k in keys}
    diffs = [m["ibi_mean_gen_ms"] - m["ibi_mean_real_ms"] for m in per_subject.values()
             if m["ibi_mean_gen_ms"] is not None and m["ibi_mean_real_ms"] is not None]
    summary["ibi_mean_bias_ms"] = float(np.mean(diffs)) if diffs else None
    # amplitude in normalized units: an untrained reverse process can grow far beyond the data scale
    summary["std_gen"] = float(np.std(generated))
    summary["std_real"] = float(np.std(real))
    summary["max_abs_gen"] = float(np.max(np.abs(generated)))
    return summary, per_subject


# --------------------------------------------------------------------------- training run
def _without_epochs(config):
    config = copy.deepcopy(config)
    config["training"].pop("epochs", None)
    config.setdefault("stage_condition", "light")        # a run saved before the key existed used "light"
    config["context"] = dict(copy.deepcopy(DEFAULTS["context"]), **config.get("context", {}))   # ... or older keys
    config["hr_condition"] = dict(copy.deepcopy(DEFAULTS["hr_condition"]), **config.get("hr_condition", {}))
    config.setdefault("init_checkpoint", None)
    return config


def _save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


class Trainer:
    def __init__(self, config, output_dir, *, device=None, resume=False, log=print):
        import torch

        self.config, self.output, self.log = config, Path(output_dir), log
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cohort = PpgCohort(config)
        self.validation_subjects, self.validation_selection = select_validation_subjects(self.cohort, config)
        held_out = config["validation"]["held_out"]
        self.training_subjects = [s for s in self.cohort.subjects
                                  if not (held_out and s in self.validation_subjects)]
        self.cohort.fit_scaler(self.training_subjects)
        self.training_windows = self.cohort.windows(self.training_subjects)
        self.validation_windows = select_validation_windows(self.cohort, self.validation_subjects,
                                                            config["validation"]["windows_per_subject"])
        if not self.training_windows or not self.validation_windows:
            raise ValueError("No training or validation windows")
        self.channels = channel_names(config)
        self.resume = resume

    def summary(self):
        from collections import Counter

        counts = Counter(s for s, _ in self.training_windows)
        out = dict(schema=SCHEMA, channels=list(self.channels), window_samples=window_samples(self.config),
                    sample_rate_hz=FS, training_subjects=len(self.training_subjects),
                    training_windows=len(self.training_windows), validation_subjects=self.validation_subjects,
                    validation_windows=len(self.validation_windows), validation_selection=self.validation_selection,
                    validation_included_in_training=not self.config["validation"]["held_out"],
                    skipped_subjects=self.cohort.skipped, scaler=self.cohort.scaler,
                    windows_per_training_subject=dict(sorted(counts.items())))
        if hr.enabled(self.config):
            out["hr_condition"] = dict(hr.options(self.config), scaler=self.cohort.scaler["hr_condition"])
        if context_enabled(self.config):
            rows = [self.cohort.neighbour_rows(*w) for w in self.training_windows]
            out["context"] = dict(self.config["context"],
                                  channels=[self.channels[i] for i in context_channels(self.config)],
                                  training_windows_with_previous=sum(p is not None for p, _ in rows),
                                  training_windows_with_next=sum(n is not None for _, n in rows))
        return out

    def _dataset(self):
        import torch
        from torch.utils.data import Dataset

        cohort, windows, with_context = self.cohort, self.training_windows, context_enabled(self.config)

        class Windows(Dataset):
            def __len__(self):
                return len(windows)

            def __getitem__(self, index):
                window = torch.from_numpy(cohort.window_array(*windows[index]))
                if not with_context:
                    return window
                neighbours, available = cohort.context_arrays(*windows[index])
                return window, torch.from_numpy(neighbours), torch.from_numpy(available)

        return Windows()

    def _validation_arrays(self):
        arrays = np.stack([self.cohort.window_array(*w) for w in self.validation_windows])
        owners = [s for s, _ in self.validation_windows]
        return arrays, owners

    def _validation_context(self):
        """Real neighbours of the validation windows (none dropped), or None without context."""
        if not context_enabled(self.config):
            return None
        pairs = [self.cohort.context_arrays(*w) for w in self.validation_windows]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    def run(self, *, max_hours=None):
        import torch
        from torch.utils.data import DataLoader

        cfg, t = self.config, self.config["training"]
        started = time.time()
        self.output.mkdir(parents=True, exist_ok=True)
        state_path = self.output / "state.pt"
        torch.manual_seed(t["seed"])
        np.random.seed(t["seed"])
        model = build_model(cfg, len(self.channels)).to(self.device)
        resuming = self.resume and state_path.is_file()
        initial = None if resuming else load_initial_weights(model, cfg, self.channels, self.cohort.scaler)
        ema = EMA(model, t["ema_decay"])
        optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
        schedule = build_diffusion(cfg, self.device)
        first_epoch, best = 1, dict(epoch=None, ibi_w1_ms=math.inf)
        if resuming:
            # read on the CPU: RNG states must stay CPU ByteTensors; weights and optimizer state are
            # copied to the model's device by load_state_dict
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            if _without_epochs(state["config"]) != _without_epochs(cfg):
                raise ValueError("Resume configuration differs from the saved run (only training.epochs may change)")
            model.load_state_dict(state["model"])
            if ema.model is not None:
                ema.model.load_state_dict(state["ema"])
                ema.updates = state["ema_updates"]
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["torch_rng"].cpu())
            if self.device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            first_epoch, best = state["epoch"] + 1, state["best"]
            self.log(json.dumps(dict(event="resumed", from_epoch=state["epoch"])))
        else:
            _save_json(self.output / "config.json", cfg)
            summary = self.summary()
            if initial:
                summary["initialized_from"] = initial
                self.log(json.dumps(dict(event="initialized", **initial)))
            _save_json(self.output / "run_summary.json", summary)
        loader = DataLoader(self._dataset(), batch_size=t["batch_size"], shuffle=True, drop_last=True,
                            num_workers=t["num_workers"], pin_memory=self.device.type == "cuda",
                            persistent_workers=t["num_workers"] > 0)
        validation_arrays, owners = self._validation_arrays()
        validation_context = self._validation_context()
        metrics_path = self.output / "metrics.csv"
        (self.output / "validation").mkdir(exist_ok=True)
        epoch_seconds = []
        for epoch in range(first_epoch, t["epochs"] + 1):
            epoch_start = time.time()
            model.train()
            total, count, steps_done = 0.0, 0, 0
            limit = t.get("max_steps_per_epoch")
            for step, batch in enumerate(loader, 1):
                if limit is not None and step > limit:              # quick tests only
                    break
                if max_hours is not None and (time.time() - started) / 3600.0 > max_hours:
                    # out of time inside an epoch: keep the last completed epoch's state.pt
                    status = dict(status="paused", epoch=epoch - 1, best=best,
                                  note="time ran out inside an epoch; that epoch restarts on resume")
                    if not epoch_seconds:
                        status["note"] = ("no epoch finished in this job: one epoch takes longer than --max-hours; "
                                          "give the job more time")
                    _save_json(self.output / "status.json", status)
                    self.log(json.dumps(dict(event="paused_for_time", **status, resume_with=str(self.output))))
                    return status
                context = None
                if isinstance(batch, (list, tuple)):                 # context model: (window, neighbours, available)
                    batch, neighbours, available = (b.to(self.device, non_blocking=True) for b in batch)
                    context = (neighbours, drop_context(available, cfg["context"]))
                else:
                    batch = batch.to(self.device, non_blocking=True)
                loss = diffusion_loss(model, batch, schedule, context=context)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                ema.update(model)
                total += float(loss.detach()) * batch.shape[0]
                count += batch.shape[0]
                steps_done = step
                if step % t["log_every"] == 0:
                    self.log(json.dumps(dict(epoch=epoch, step=step, steps=len(loader), loss=total / count)))
            train_seconds = time.time() - epoch_start
            evaluation = ema.evaluation_model(model).eval()
            validation_start = time.time()
            generated = self.generate(evaluation, validation_arrays, schedule, validation_context)
            summary, per_subject = validation_metrics(generated, validation_arrays[:, :, 0], owners, cfg)
            row = dict(epoch=epoch, train_loss=total / max(count, 1), **summary,
                       steps=steps_done, steps_per_full_epoch=len(loader),
                       seconds_per_step=round(train_seconds / max(steps_done, 1), 4),
                       validation_seconds=round(time.time() - validation_start, 1),
                       seconds=round(time.time() - epoch_start, 1))
            is_best = summary["ibi_w1_ms"] < best["ibi_w1_ms"]
            if is_best:
                best = dict(epoch=epoch, ibi_w1_ms=summary["ibi_w1_ms"])
            row["best_epoch"] = best["epoch"]
            new_file = not metrics_path.exists()
            with metrics_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            np.savez_compressed(self.output / "validation" / f"epoch_{epoch:03d}.npz", generated=generated,
                                real=validation_arrays[:, :, 0], owners=np.array(owners),
                                per_subject=np.array(json.dumps(per_subject)))
            weights = dict(model=model.state_dict(), ema=None if ema.model is None else ema.model.state_dict(),
                           config=cfg, channels=list(self.channels), scaler=self.cohort.scaler, epoch=epoch,
                           validation=summary, schema=SCHEMA)
            torch.save(weights, self.output / "last.pt")
            if is_best:
                torch.save(weights, self.output / "best.pt")
            if epoch % 10 == 0:                                   # kept, so epochs can be compared later
                (self.output / "checkpoints").mkdir(exist_ok=True)
                torch.save(weights, self.output / "checkpoints" / f"epoch_{epoch:03d}.pt")
            temporary = state_path.with_suffix(".pt.partial")              # never leave a half-written state
            torch.save(dict(model=model.state_dict(), ema=None if ema.model is None else ema.model.state_dict(),
                            ema_updates=ema.updates, optimizer=optimizer.state_dict(), epoch=epoch, best=best,
                            config=cfg, torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None),
                       temporary)
            temporary.replace(state_path)
            self.log(json.dumps(dict(event="epoch", **row)))
            epoch_seconds.append(time.time() - epoch_start)
            if max_hours is not None and epoch < t["epochs"]:
                elapsed = (time.time() - started) / 3600.0
                if elapsed + 1.2 * max(epoch_seconds) / 3600.0 > max_hours:
                    _save_json(self.output / "status.json", dict(status="paused", epoch=epoch, best=best))
                    self.log(json.dumps(dict(event="paused_for_time", epoch=epoch, resume_with=str(self.output))))
                    return dict(status="paused", epoch=epoch, best=best)
        _save_json(self.output / "status.json", dict(status="completed", epoch=t["epochs"], best=best))
        return dict(status="completed", epoch=t["epochs"], best=best)

    def generate(self, model, arrays, schedule, context=None):
        import torch

        v = self.config["validation"]
        generator = torch.Generator().manual_seed(v["seed"])        # the same noise every epoch
        out = []
        for lo in range(0, len(arrays), v["batch_size"]):
            conditions = torch.from_numpy(arrays[lo:lo + v["batch_size"]]).to(self.device)
            extra = None if context is None else tuple(
                torch.from_numpy(c[lo:lo + v["batch_size"]]).to(self.device) for c in context)
            out.append(sample(model, conditions, schedule, generator=generator, context=extra).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
