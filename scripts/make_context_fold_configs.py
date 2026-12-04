r"""Neighbour-model configurations for other folds from one fold's (reads fold_configs/; new files only).

  python scripts/make_context_fold_configs.py --template DIR/fold0_context_self.json [--folds 1 2 3 4]

The template is a context configuration written for one fold (fold0_context_self.json was made from
DIR/fold0.json). Every setting in which the template differs from its fold's configuration (the context
block, epochs, ...) is applied to DIR/fold<k>.json, whose exclude_subjects (fold k's test participants)
stay as they are. context.init_checkpoint becomes the template's path with fold<template> replaced by
fold<k> (RUNS/ppg50n1n2_fold<k>/best.pt: the independent generator of the same training participants,
the only start training accepts), and that file must exist. Written next to the template:
fold<k>_context_self.json (the template's name with fold<k>); existing files are never overwritten.

Train each fold as the template's run was trained, e.g. 20 epochs:
  sbatch --export=ALL,EPOCHS=20 submit_train_ppg.sh RUNS/ppg50ctx_fold<k>_self DIR/fold<k>_context_self.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ppg_training as pt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, required=True, help="a context configuration of one fold")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    return parser.parse_args(argv)


def changes(base, template, path=()):
    """[(key path, value)] of every setting in which `template` differs from `base` (nested dictionaries)."""
    out = []
    for key, value in template.items():
        if isinstance(value, dict):
            out += changes(base[key] if isinstance(base.get(key), dict) else {}, value, path + (key,))
        elif key not in base or base[key] != value:
            out.append((path + (key,), copy.deepcopy(value)))
    return out


def renamed(text, source, fold):
    return re.sub(rf"fold{source}(?!\d)", f"fold{fold}", text)


def context_config(fold_config, diff, source, fold):
    config = copy.deepcopy(fold_config)
    for keys, value in diff:
        if keys == ("context", "init_checkpoint"):
            value = renamed(value, source, fold)
        elif re.search(rf"fold{source}(?!\d)", json.dumps(value)):
            raise SystemExit(f"{'.'.join(keys)} = {value!r} names fold {source}; edit the template")
        target = config
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = value
    return config


def main(argv=None):
    args = parse_args(argv)
    template_path = args.template.expanduser().resolve()
    folder = template_path.parent
    match = re.search(r"fold(\d+)", template_path.name)
    if not match:
        raise SystemExit(f"{template_path.name}: the template's name must contain fold<k>")
    source = int(match.group(1))
    template = json.loads(template_path.read_text(encoding="utf-8-sig"))
    base = json.loads((folder / f"fold{source}.json").read_text(encoding="utf-8-sig"))
    if sorted(template.get("exclude_subjects", [])) != sorted(base.get("exclude_subjects", [])):
        raise SystemExit(f"{template_path.name} excludes other participants than fold{source}.json")
    if not (template.get("context") or {}).get("enabled") or not template["context"].get("init_checkpoint"):
        raise SystemExit(f"{template_path.name} is not a context configuration with an init_checkpoint")
    diff = changes(base, template)
    planned = {}
    for k in args.folds:
        if k == source:
            raise SystemExit(f"fold {k} is the template's own fold")
        name = renamed(template_path.name, source, k)
        if (folder / name).exists():
            raise SystemExit(f"never overwritten: {folder / name}")
        config = context_config(json.loads((folder / f"fold{k}.json").read_text(encoding="utf-8-sig")), diff,
                                source, k)
        start = Path(config["context"]["init_checkpoint"])
        if not start.is_file():
            raise SystemExit(f"fold {k}: no independent generator at {start} (train ppg50n1n2_fold{k} first)")
        pt.load_config(None, config)                          # loads as is
        planned[name] = config
    for name, config in planned.items():
        (folder / name).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"template {template_path.name} (fold {source}) differs from fold{source}.json in: "
          + ", ".join(".".join(keys) for keys, _ in diff))
    for name, config in planned.items():
        print(f"  {name}: starts from {config['context']['init_checkpoint']}, "
              f"{len(config['exclude_subjects'])} participants excluded")
    print(f"output: {folder}")
    return dict(written=sorted(planned), changed=[".".join(keys) for keys, _ in diff])


if __name__ == "__main__":
    main()
