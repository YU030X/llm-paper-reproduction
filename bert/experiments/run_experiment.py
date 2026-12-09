"""Run one experiment group (B0..B5) end to end.

Examples
--------
    # full B4 run
    python experiments/run_experiment.py --config configs/B4_full_ft.yaml

    # 2-minute smoke test on 512 examples
    python experiments/run_experiment.py --config configs/B4_full_ft.yaml \\
        --max-train-samples 512 --max-val-samples 256 --epochs 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import run_tfidf_lr  # noqa: E402
from src.train import TrainConfig, run_from_config_dict, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single BERT/SST-2 experiment")
    parser.add_argument("--config", required=True, help="path to a YAML config (configs/*.yaml)")
    parser.add_argument("--exp-name", default=None, help="override exp_name (results sub-dir)")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto | cuda | cpu")
    parser.add_argument("--local-files-only", action="store_true", help="no network access")
    parser.add_argument("--results-dir", default=None, help="override output root (default results/)")
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def run_baseline(raw: dict, args: argparse.Namespace) -> dict:
    cfg = raw.get("baseline", {})
    summary = run_tfidf_lr(
        max_train_samples=args.max_train_samples
        if args.max_train_samples is not None
        else raw.get("max_train_samples"),
        max_val_samples=args.max_val_samples
        if args.max_val_samples is not None
        else raw.get("max_val_samples"),
        seed=raw.get("seed", 42),
        ngram_range=tuple(cfg.get("ngram_range", (1, 2))),
        max_features=cfg.get("max_features", 50_000),
        min_df=cfg.get("min_df", 2),
        C=cfg.get("C", 1.0),
        max_iter=cfg.get("max_iter", 1000),
        local_files_only=args.local_files_only,
    )
    summary["exp_name"] = args.exp_name or summary["exp_name"]
    out_dir = (Path(args.results_dir) if args.results_dir else PROJECT_ROOT / "results") / summary["exp_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    import json

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[{summary['exp_name']}] accuracy={summary['accuracy']:.4f} "
        f"macro_f1={summary['macro_f1']:.4f} train_time={summary['train_time_s']:.1f}s"
    )
    return summary


def main() -> None:
    args = parse_args()
    raw = load_yaml(args.config)
    kind = raw.get("kind", "bert")
    if args.device:
        raw["device"] = args.device
    if args.local_files_only:
        raw["local_files_only"] = True
    if args.results_dir:
        raw["output_dir"] = args.results_dir
    if args.batch_size is not None:
        raw["batch_size"] = args.batch_size
        raw["eval_batch_size"] = args.batch_size * 4

    if kind == "baseline":
        run_baseline(raw, args)
        return

    overrides = {
        "exp_name": args.exp_name,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "epochs": args.epochs,
        "lr": args.lr,
    }
    set_seed(raw.get("seed", 42))
    run_from_config_dict(raw, overrides)


if __name__ == "__main__":
    main()
