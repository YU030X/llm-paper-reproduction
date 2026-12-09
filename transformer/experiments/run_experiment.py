"""Run a single ablation experiment.

Usage (from ``01-transformer/``):

    python experiments/run_experiment.py --config configs/T0_baseline.yaml
    python experiments/run_experiment.py --exp T2_no_pos --epochs 1   # smoke test

``--exp`` accepts either a config stem (``T2_no_pos``) or a full/relative path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import TrainConfig, run_training  # noqa: E402

CONFIG_DIR = ROOT / "configs"


def resolve_config(name_or_path: str) -> Path:
    """``T2_no_pos`` | ``configs/T2_no_pos.yaml`` | absolute path -> Path."""
    candidate = Path(name_or_path)
    if candidate.exists():
        return candidate
    if not candidate.suffix:
        candidate = candidate.with_suffix(".yaml")
    for base in (Path.cwd(), CONFIG_DIR, ROOT):
        resolved = (base / candidate)
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f"config {name_or_path!r} not found (looked in {Path.cwd()} and {CONFIG_DIR})"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one Transformer ablation from a YAML config"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--config", type=str, help="path to a YAML config")
    group.add_argument("--exp", type=str, help="config name, e.g. T1_no_scale")
    parser.add_argument("--epochs", type=int, default=None, help="override epoch count")
    parser.add_argument("--exp-name", type=str, default=None, help="override output dir name")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    raw = args.config or args.exp or "configs/T0_baseline.yaml"
    cfg = TrainConfig.from_yaml(resolve_config(raw))
    overrides = {
        "exp_name": args.exp_name,
        "epochs": args.epochs,
        "device": args.device,
        "batch_size": args.batch_size,
        "train_subset": args.train_subset,
        "val_subset": args.val_subset,
        "warmup_steps": args.warmup_steps,
        "log_every": args.log_every,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    run_training(cfg, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
