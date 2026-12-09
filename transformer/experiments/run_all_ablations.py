"""Run the full ablation suite and aggregate the results.

Usage (from ``01-transformer/``):

    python experiments/run_all_ablations.py                  # all 8 runs
    python experiments/run_all_ablations.py --only T0_baseline T2_no_pos
    python experiments/run_all_ablations.py --epochs 1 --train-subset 512  # smoke test

Outputs:
    results/<exp_name>/{metrics.json, summary.json}
    results/ablation_summary.csv
    results/ablation_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import RESULTS_DIR, TrainConfig, run_training  # noqa: E402

CONFIG_DIR = ROOT / "configs"

# order matters: T0 first (baseline reference), then the single-knob ablations,
# then the head-count sweep.
ABLATIONS: list[tuple[str, str, str]] = [
    ("T0_baseline", "T0_baseline.yaml", "Full Transformer baseline (h=4)"),
    ("T1_no_scale", "T1_no_scale.yaml", "No 1/sqrt(d_k) scaling"),
    ("T2_no_pos", "T2_no_pos.yaml", "No positional encoding"),
    ("T3_no_residual", "T3_no_residual.yaml", "No residual connections"),
    ("T4_constant_lr", "T4_constant_lr.yaml", "Constant LR instead of Noam warmup"),
    ("T5_h1", "T5_h1.yaml", "Head sweep: 1 head"),
    ("T5_h2", "T5_h2.yaml", "Head sweep: 2 heads"),
    ("T5_h8", "T5_h8.yaml", "Head sweep: 8 heads"),
]

CSV_FIELDS = [
    "exp_name", "description", "knob", "value",
    "best_val_bleu", "final_val_bleu", "best_val_bleu_shuffled_src",
    "final_val_bleu_shuffled_src", "val_bleu_order_drop",
    "final_val_loss", "final_train_loss", "best_epoch",
    "grad_norm_mean", "grad_norm_max", "peak_vram_mb",
    "trainable_params", "total_time_sec", "epoch_time_mean",
]


def _knob(cfg: TrainConfig) -> tuple[str, str]:
    """Human-readable description of the single knob an experiment changes."""
    arch = cfg.arch
    if not arch.get("use_scale", True):
        return "use_scale", "False"
    if not arch.get("use_pos_encoding", True):
        return "use_pos_encoding", "False"
    if not arch.get("use_residual", True):
        return "use_residual", "False"
    if cfg.lr_schedule != "noam":
        return "lr_schedule", cfg.lr_schedule
    if arch.get("n_heads") != 4:
        return "n_heads", str(arch.get("n_heads"))
    return "baseline", "h=4"


def load_summary(exp_name: str) -> dict | None:
    path = RESULTS_DIR / exp_name / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_history(exp_name: str) -> list[dict]:
    path = RESULTS_DIR / exp_name / "metrics.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("history", [])


def summarize_run(exp_name: str, description: str, cfg: TrainConfig) -> dict | None:
    summary = load_summary(exp_name)
    if summary is None:
        return None
    history = load_history(exp_name)
    last = history[-1] if history else {}
    norms_mean = [h.get("train_grad_norm_mean", 0.0) for h in history]
    norms_max = [h.get("train_grad_norm_max", 0.0) for h in history]
    knob, value = _knob(cfg)
    return {
        "exp_name": exp_name,
        "description": description,
        "knob": knob,
        "value": value,
        "best_val_bleu": summary.get("best_val_bleu"),
        "final_val_bleu": last.get("val_bleu"),
        "best_val_bleu_shuffled_src": summary.get("best_val_bleu_shuffled_src"),
        "final_val_bleu_shuffled_src": last.get("val_bleu_shuffled_src"),
        "val_bleu_order_drop": last.get("val_bleu_order_drop"),
        "final_val_loss": summary.get("final_val_loss"),
        "final_train_loss": summary.get("final_train_loss"),
        "best_epoch": summary.get("best_epoch"),
        "grad_norm_mean": sum(norms_mean) / len(norms_mean) if norms_mean else None,
        "grad_norm_max": max(norms_max) if norms_max else None,
        "peak_vram_mb": summary.get("peak_vram_mb"),
        "trainable_params": summary.get("trainable_params"),
        "total_time_sec": summary.get("total_time_sec"),
        "epoch_time_mean": summary.get("epoch_time_mean"),
    }


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CSV_FIELDS})


def write_markdown(rows: list[dict], path: Path) -> None:
    """Human-readable ablation table for the report / blog."""
    base = next((r for r in rows if r["exp_name"] == "T0_baseline"), None)
    header = (
        "| 实验 | 变量 | 最优 BLEU | 末轮 BLEU | 打乱词序 BLEU | 词序敏感度 Δ | "
        "末轮 val loss | 梯度范数(均值/最大) | 峰值显存 | 参数 | 总耗时 |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |\n"
    )
    lines = []
    for row in rows:
        delta = None
        if row.get("val_bleu_order_drop") is not None:
            delta = row["val_bleu_order_drop"]
        lines.append(
            "| {exp} | {knob}={value} | {best} | {final} | {shuf} | {delta} | {vloss} | "
            "{gmean}/{gmax} | {vram:.0f} MB | {params:,} | {secs:.0f}s |".format(
                exp=row["exp_name"],
                knob=row["knob"],
                value=row["value"],
                best=_fmt(row.get("best_val_bleu")),
                final=_fmt(row.get("final_val_bleu")),
                shuf=_fmt(row.get("best_val_bleu_shuffled_src")),
                delta=_fmt(delta),
                vloss=_fmt(row.get("final_val_loss"), 3),
                gmean=_fmt(row.get("grad_norm_mean"), 2),
                gmax=_fmt(row.get("grad_norm_max"), 2),
                vram=row.get("peak_vram_mb") or 0.0,
                params=row.get("trainable_params") or 0,
                secs=row.get("total_time_sec") or 0.0,
            )
        )
    lines.append("")

    if base is not None:
        lines.append("## 相对 T0 的变化\n")
        lines.append("| 实验 | ΔBLEU(最优) | Δval loss | Δ耗时 |\n| :--- | ---: | ---: | ---: |")
        for row in rows:
            if row["exp_name"] == "T0_baseline":
                continue
            d_bleu = (row.get("best_val_bleu") or 0.0) - (base.get("best_val_bleu") or 0.0)
            d_loss = (row.get("final_val_loss") or 0.0) - (base.get("final_val_loss") or 0.0)
            d_time = (row.get("total_time_sec") or 0.0) - (base.get("total_time_sec") or 0.0)
            lines.append(
                f"| {row['exp_name']} | {d_bleu:+.2f} | {d_loss:+.3f} | {d_time:+.0f}s |"
            )
        lines.append("")

    path.write_text(
        "# Transformer 消融实验汇总\n\n" + header + "\n".join(lines), encoding="utf-8"
    )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the whole Transformer ablation suite")
    parser.add_argument("--only", nargs="*", default=None,
                        help="subset of exp names / config stems to run")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs for all runs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--skip-run", action="store_true",
                        help="do not train, only re-aggregate existing results")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    selected = ABLATIONS
    if args.only:
        wanted = set(args.only)
        selected = [
            entry for entry in ABLATIONS
            if entry[0] in wanted or Path(entry[1]).stem in wanted
        ]
        if not selected:
            print(f"no experiment matched {args.only}", file=sys.stderr)
            return 2

    configs: list[tuple[str, str, TrainConfig]] = []
    for exp_name, config_file, description in selected:
        cfg = TrainConfig.from_yaml(CONFIG_DIR / config_file)
        cfg.exp_name = exp_name
        for key in ("epochs", "batch_size", "train_subset", "val_subset", "device"):
            value = getattr(args, key, None)
            if value is not None:
                setattr(cfg, key, value)
        configs.append((exp_name, description, cfg))

    if not args.skip_run:
        print(f"running {len(configs)} experiment(s)\n", flush=True)
        suite_start = time.perf_counter()
        for idx, (exp_name, description, cfg) in enumerate(configs, start=1):
            print(f"=== [{idx}/{len(configs)}] {exp_name} — {description} ===", flush=True)
            t0 = time.perf_counter()
            run_training(cfg, verbose=not args.quiet)
            print(f"=== {exp_name} finished in {time.perf_counter() - t0:.0f}s ===\n", flush=True)
        print(f"suite total: {time.perf_counter() - suite_start:.0f}s", flush=True)

    rows = []
    for exp_name, description, cfg in configs:
        row = summarize_run(exp_name, description, cfg)
        if row is None:
            print(f"[warn] no summary found for {exp_name}, skipped", file=sys.stderr)
            continue
        rows.append(row)

    if not rows:
        print("nothing to aggregate", file=sys.stderr)
        return 1

    csv_path = RESULTS_DIR / "ablation_summary.csv"
    md_path = RESULTS_DIR / "ablation_summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)

    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print()
    print(f"{'experiment':<16}{'best BLEU':>10}{'final BLEU':>12}{'val loss':>10}{'time(s)':>9}")
    for row in rows:
        print(
            f"{row['exp_name']:<16}"
            f"{_fmt(row.get('best_val_bleu')):>10}"
            f"{_fmt(row.get('final_val_bleu')):>12}"
            f"{_fmt(row.get('final_val_loss'), 3):>10}"
            f"{_fmt(row.get('total_time_sec'), 0):>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
