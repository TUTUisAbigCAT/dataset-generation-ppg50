r"""Configurations of heart-rate-conditioned generators, one per fold, from finished runs (new files only).

  python scripts/make_hr_fold_configs.py --runs RUNS --source "ppg50ctx_fold{fold}_self" --checkpoint 20 \
      --output-dir FOLD_CONFIGS [--folds 0 1 2 3 4] [--epochs 20] [--name "fold{fold}_context_hr.json"] \
      [--level-epochs 11] [--spread rmssd] [--spread-epochs 1] [--min-valid 0.5]

For each fold, RUNS/<source>/config.json (the configuration that run actually used: data, participants,
validation, model, context) is copied with:
  hr_condition     enabled, with the given options (hr_condition.py: the smoothed IBI level of the real epochs
                   and the log beat-to-beat spread as two more condition channels);
  init_checkpoint  RUNS/<source>/checkpoints/epoch_<N>.pt (--checkpoint N), or best.pt / last.pt: training starts
                   from that model, the new channels with zero weight, so it starts as that generator;
  context.init_checkpoint  cleared (the start is init_checkpoint);
  training.epochs  --epochs.
The checkpoint must exist; training refuses it unless it was trained on the same participants. Existing files are
never overwritten. Train each fold (the run keeps its own config.json once it has started):
  sbatch --export=ALL,EPOCHS=20 submit_train_ppg.sh RUNS/ppg50ctxhr_fold<k> FOLD_CONFIGS/fold<k>_context_hr.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ppg_training as pt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="folder of the training runs")
    parser.add_argument("--source", default="ppg50ctx_fold{fold}_self", help="run name per fold ({fold})")
    parser.add_argument("--checkpoint", default="20", help="epoch number, best or last")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--name", default="fold{fold}_context_hr.json")
    parser.add_argument("--level-epochs", type=int, default=11)
    parser.add_argument("--spread", choices=("rmssd", "sd"), default="rmssd")
    parser.add_argument("--spread-epochs", type=int, default=1)
    parser.add_argument("--min-valid", type=float, default=0.5)
    return parser.parse_args(argv)


def checkpoint_path(run, name):
    if name in ("best", "last"):
        return run / f"{name}.pt"
    if not str(name).isdigit():
        raise SystemExit(f"--checkpoint is an epoch number, best or last, not {name!r}")
    return run / "checkpoints" / f"epoch_{int(name):03d}.pt"


def main(argv=None):
    args = parse_args(argv)
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    planned = {}
    for k in args.folds:
        run = args.runs / args.source.format(fold=k)
        source = run / "config.json"
        if not source.is_file():
            raise SystemExit(f"fold {k}: no {source}")
        start = checkpoint_path(run, args.checkpoint)
        if not start.is_file():
            raise SystemExit(f"fold {k}: no checkpoint {start}")
        target = args.output_dir / args.name.format(fold=k)
        if target.exists():
            raise SystemExit(f"never overwritten: {target}")
        config = copy.deepcopy(json.loads(source.read_text(encoding="utf-8-sig")))
        config["hr_condition"] = dict(enabled=True, level_epochs=args.level_epochs, spread=args.spread,
                                      spread_epochs=args.spread_epochs, min_valid=args.min_valid)
        config["init_checkpoint"] = str(start)
        if isinstance(config.get("context"), dict):
            config["context"]["init_checkpoint"] = None
        config.setdefault("training", {})["epochs"] = args.epochs
        try:
            pt.load_config(None, config)                    # loads as is
        except ValueError as error:
            raise SystemExit(f"fold {k}: {error}")
        planned[target] = (config, start)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for target, (config, start) in planned.items():
        target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"{target.name}: starts from {start}; {len(config.get('exclude_subjects', []))} participants excluded; "
              f"context {'on' if (config.get('context') or {}).get('enabled') else 'off'}")
    print(f"hr_condition: level over {args.level_epochs} epochs, log {args.spread} over {args.spread_epochs}; "
          f"{args.epochs} epochs; output: {args.output_dir}")
    return dict(written=[str(t) for t in planned])


if __name__ == "__main__":
    main()
