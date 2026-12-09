"""Run the whole B0..B5 ablation suite and aggregate the results.

    python experiments/run_all_ablations.py                       # full SST-2
    python experiments/run_all_ablations.py --max-train-samples 64 --max-val-samples 64 \\
        --epochs 1 --exp-suffix _smoke                           # ~2 min pipeline check

Outputs:
    results/<exp_name>/summary.json + metrics.json   (per group)
    results/ablation_summary.csv
    results/ablation_summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import run_tfidf_lr  # noqa: E402
from src.train import set_seed  # noqa: E402

CONFIG_ORDER = [
    "B0_tfidf_lr.yaml",
    "B1_random_init.yaml",
    "B2_frozen_head.yaml",
    "B3_last2.yaml",
    "B4_full_ft.yaml",
    "B5_mean.yaml",
]

GROUPS = {
    "B0": "TF-IDF (1-2 gram) + Logistic Regression",
    "B1": "Random-init BERT + Head (full training)",
    "B2": "Frozen BERT, Head only",
    "B3": "Last 2 layers + Head",
    "B4": "Full fine-tuning, [CLS] pooling",
    "B5": "Full fine-tuning, Mean pooling",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run every BERT/SST-2 ablation group")
    parser.add_argument("--configs-dir", default=str(PROJECT_ROOT / "configs"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--only", nargs="*", default=None, help="subset, e.g. --only B3 B4")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--exp-suffix", default="", help="appended to every exp_name")
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def group_of(config_file: str) -> str:
    return config_file.split("_", 1)[0]


def run_bert_group(
    raw: dict, args: argparse.Namespace, exp_name: str
) -> dict:
    from src.train import run_from_config_dict

    raw = dict(raw)
    raw["exp_name"] = exp_name
    raw["output_dir"] = args.results_dir
    if args.device:
        raw["device"] = args.device
    if args.local_files_only:
        raw["local_files_only"] = True
    if args.batch_size:
        raw["batch_size"] = args.batch_size
        raw["eval_batch_size"] = args.batch_size * 4
    overrides = {
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "epochs": args.epochs,
    }
    set_seed(raw.get("seed", 42))
    return run_from_config_dict(raw, overrides)


def run_baseline_group(raw: dict, args: argparse.Namespace, exp_name: str) -> dict:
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
    summary["exp_name"] = exp_name
    out_dir = Path(args.results_dir) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def write_summaries(summaries: list[dict], results_dir: Path) -> None:
    """Aggregate per-group summaries into CSV + Markdown sorted by group id."""
    results_dir.mkdir(parents=True, exist_ok=True)
    summaries = sorted(summaries, key=lambda s: s["_group"])
    columns = [
        ("group", lambda s: s["_group"]),
        ("exp_name", lambda s: s["exp_name"]),
        ("pooling", lambda s: s.get("pooling", "tfidf")),
        ("random_init", lambda s: s.get("random_init", False)),
        ("freeze", lambda s: s.get("freeze", "n/a")),
        ("trainable_params", lambda s: s.get("trainable_params", 0)),
        ("total_params", lambda s: s.get("total_params", 0)),
        ("trainable_ratio", lambda s: round(float(s.get("trainable_ratio", 0.0)), 6)),
        ("val_accuracy", lambda s: round(float(s.get("val_accuracy", s.get("accuracy", 0.0))), 4)),
        ("val_macro_f1", lambda s: round(float(s.get("val_macro_f1", s.get("macro_f1", 0.0))), 4)),
        ("train_time_s", lambda s: round(float(s.get("train_time_s", 0.0)), 2)),
        ("peak_memory_mb", lambda s: round(float(s.get("peak_memory_mb", 0.0)), 1)),
        ("n_train", lambda s: s.get("n_train", 0)),
        ("epochs", lambda s: s.get("epochs", 0)),
    ]
    header = [name for name, _ in columns]
    rows = [[str(getter(summary)) for _, getter in columns] for summary in summaries]

    csv_path = results_dir / "ablation_summary.csv"
    csv_path.write_text(
        "\n".join([",".join(header)] + [",".join(row) for row in rows]) + "\n",
        encoding="utf-8",
    )

    acc_of = {row[0]: float(row[header.index("val_accuracy")]) for row in rows}
    best = max(acc_of, key=acc_of.get) if acc_of else "-"
    lines = [
        "# SST-2 Ablation Summary",
        "",
        f"Best group by validation accuracy: **{best}**",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    lines += [
        "",
        "## Group legend",
        "",
        "| Group | Method |",
        "| --- | --- |",
    ]
    lines += [f"| {key} | {value} |" for key, value in GROUPS.items()]
    md_path = results_dir / "ablation_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print("\n".join(lines[2:4]))


def main() -> None:
    args = parse_args()
    configs_dir = Path(args.configs_dir)
    results_dir = Path(args.results_dir)

    plans: list[tuple[str, Path, dict]] = []
    for name in CONFIG_ORDER:
        path = configs_dir / name
        if not path.exists():
            print(f"[skip] missing config {path}")
            continue
        group = group_of(name)
        if args.only and group not in args.only and name not in args.only:
            continue
        plans.append((group, path, load_yaml(path)))

    if not plans:
        raise SystemExit("no configs selected")

    print("plan:")
    for group, path, raw in plans:
        print(
            f"  {group}: {path.name} -> exp_name={raw.get('exp_name')}{args.exp_suffix} "
            f"epochs={args.epochs or raw.get('epochs')}"
        )
    if args.dry_run:
        return

    collected: list[dict] = []
    for group, path, raw in plans:
        exp_name = f"{raw.get('exp_name')}{args.exp_suffix}"
        print(f"\n=== {group} ({exp_name}) ===")
        started = time.perf_counter()
        if raw.get("kind", "bert") == "baseline":
            summary = run_baseline_group(raw, args, exp_name)
        else:
            summary = run_bert_group(raw, args, exp_name)
        summary["elapsed_s"] = round(time.perf_counter() - started, 2)
        summary["_group"] = group
        collected.append(summary)
        print(
            f"[{exp_name}] val_acc={summary.get('val_accuracy', summary.get('accuracy')):.4f} "
            f"val_f1={summary.get('val_macro_f1', summary.get('macro_f1', 0.0)):.4f} "
            f"trainable={summary.get('trainable_params', 0):,} "
            f"({summary['elapsed_s']}s)"
        )

    write_summaries(collected, results_dir)
    (results_dir / "ablation_summary.json").write_text(
        json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
