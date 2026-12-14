"""Train the released ContextFlow on one OPTIC suite.

Runs in the ContextFlow environment. The ContextFlow checkout (third_party/contextflow) is used as is: this script
builds the OPTIC TrainConfig, writes the normalization statistics of the training episodes, installs the dataset hook
and calls ContextFlow's own ``scripts/train.py:main``.

    python -m contextflow_optic.train --suite 3 --model location --data DATA/suite3 --run-dir runs/contextflow/s3_location

Models: match, object, location (one rule's training pairs) and unified (the object and location pairs of every
target). --text fixed gives every sample the sentence "do the same as the demonstration"; --text description gives it
the target episode's instruction (meta/scenes.jsonl). The paper trains match, object and location with the fixed
sentence and unified with the description (the defaults). The run directory gets checkpoints/<config>/<exp>/<step>,
assets/ (the normalization statistics) and receipt.json. --stats-only writes the statistics and the receipt and
stops (to prepare a run on a machine without GPUs). A smoke run on one GPU: --steps 200 --batch-size 4.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path

from contextflow_optic import norm_stats as _norm_stats
from contextflow_optic import pairs as _pairs
from contextflow_optic import suites, train_config
from contextflow_optic.data_config import install_dataset_hook

RELEASED_COMMIT = "c6dee891f0afd520aec5a8869891e9b06b99f856"
DEFAULT_CONTEXTFLOW = suites.REPOSITORY / "third_party/contextflow"


def load_contextflow_train(contextflow: Path):
    path = contextflow / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("contextflow_train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def git_dirty(path: Path) -> bool | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", type=int, required=True, choices=suites.SUITES)
    p.add_argument("--model", required=True, choices=suites.MODELS)
    p.add_argument("--text", choices=suites.TEXTS, help="default: fixed, unified: description")
    p.add_argument("--data", type=Path, required=True, help="the suite's data directory, e.g. DATA/suite3")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--exp-name", help="default: the model name")
    p.add_argument("--steps", type=int, default=train_config.DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, help="default: the released 32 (over all visible GPUs)")
    p.add_argument("--fsdp-devices", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=train_config.DEFAULT_WORKERS)
    p.add_argument("--pi0-base", help="local pi0_base params directory (default: ContextFlow's download)")
    p.add_argument("--contextflow", type=Path, default=DEFAULT_CONTEXTFLOW, help="the ContextFlow checkout")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stats-only", action="store_true", help="write the statistics and the receipt, then stop")
    return p


def main() -> None:
    args = parser().parse_args()
    text = args.text or suites.DEFAULT_TEXT[args.model]
    head = git_head(args.contextflow)
    if head != RELEASED_COMMIT:
        raise SystemExit(f"ContextFlow checkout {args.contextflow} is at {head}, expected {RELEASED_COMMIT}")
    if git_dirty(args.contextflow):
        raise SystemExit("The ContextFlow checkout has local changes; this baseline uses it unmodified")

    audit = _pairs.audit(args.suite, args.model, args.data)
    if not audit["ok"]:
        raise SystemExit(f"pair check failed: {audit['problems']}")

    config = train_config.make(
        suite=args.suite, model=args.model, text=text, data_dir=args.data, run_dir=args.run_dir,
        exp_name=args.exp_name or args.model, num_train_steps=args.steps, batch_size=args.batch_size,
        fsdp_devices=args.fsdp_devices, num_workers=args.num_workers, pi0_base=args.pi0_base,
        wandb_enabled=args.wandb, resume=args.resume, overwrite=args.overwrite,
    )

    stats_dir = train_config.norm_stats_dir(config)
    if not (stats_dir / "norm_stats.json").exists():
        stats, stats_receipt = _norm_stats.compute(config.data.data_root(), suites.train_episodes(args.data))
        _norm_stats.write(stats_dir, stats, stats_receipt)
        print(f"wrote the normalization statistics of the training episodes to {stats_dir}", flush=True)

    receipt = {
        "suite": args.suite,
        "model": args.model,
        "text": text,
        "config_name": config.name,
        "exp_name": config.exp_name,
        "checkpoint_dir": str(config.checkpoint_dir),
        "contextflow_commit": head,
        "optic_commit": git_head(suites.REPOSITORY),
        "optic_dirty": git_dirty(suites.REPOSITORY),
        "data": str(args.data.resolve()),
        "pair_check": audit,
        "norm_stats_sha256": sha256(stats_dir / "norm_stats.json"),
        "num_train_steps": config.num_train_steps,
        "lr_schedule": dataclasses.asdict(config.lr_schedule),
        "batch_size": config.batch_size,
        "fsdp_devices": config.fsdp_devices,
        "seed": config.seed,
        "num_workers": config.num_workers,
        "weight_loader": repr(config.weight_loader),
        "python": sys.version.split()[0],
        "host": platform.node(),
        "argv": sys.argv,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("config_name", "exp_name", "text", "num_train_steps", "batch_size",
                                             "norm_stats_sha256")}), flush=True)
    if args.stats_only:
        return

    install_dataset_hook()
    load_contextflow_train(args.contextflow).main(config)


if __name__ == "__main__":
    main()
