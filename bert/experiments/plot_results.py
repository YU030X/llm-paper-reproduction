"""Build the B0..B5 comparison figures from ``results/``.

    python experiments/plot_results.py                    # all figures
    python experiments/plot_results.py --results-dir results --figures-dir figures
    python experiments/plot_results.py --suffix _smoke    # plot the smoke-test run

Figures written to ``02-bert/figures/``:
    fig1_accuracy_f1.png       Accuracy & Macro F1 per group
    fig2_params_vs_score.png   trainable parameters vs accuracy (cost/benefit)
    fig3_memory_time.png       peak GPU memory and wall-clock time
    fig4_pooling_cls_vs_mean.png  B4 ([CLS]) vs B5 (mean) head-to-head
    fig5_learning_curves.png   validation accuracy / loss per epoch (BERT groups)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GROUPS = ["B0", "B1", "B2", "B3", "B4", "B5"]
LABELS = {
    "B0": "B0 TF-IDF+LR",
    "B1": "B1 Random-init",
    "B2": "B2 Frozen+Head",
    "B3": "B3 Last-2 layers",
    "B4": "B4 Full FT [CLS]",
    "B5": "B5 Full FT Mean",
}
COLORS = {
    "B0": "#8d99ae",
    "B1": "#ef8354",
    "B2": "#4f79a8",
    "B3": "#6bbf59",
    "B4": "#c0392b",
    "B5": "#7d3c98",
}
MARKERS = {"B0": "s", "B1": "v", "B2": "^", "B3": "D", "B4": "o", "B5": "P"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot BERT/SST-2 ablation results")
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--figures-dir", default=str(PROJECT_ROOT / "figures"))
    parser.add_argument("--suffix", default="", help="exp_name suffix, e.g. _smoke")
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def load_summaries(results_dir: Path, suffix: str) -> dict[str, dict]:
    """Collect ``results/*/summary.json`` into ``{"B4": {...}}`` keyed by group id."""
    collected: dict[str, dict] = {}
    for path in sorted(results_dir.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        exp_name = summary.get("exp_name", path.parent.name)
        if suffix and not exp_name.endswith(suffix):
            continue
        if suffix:
            exp_name = exp_name[: -len(suffix)] if suffix else exp_name
        group = exp_name.split("_", 1)[0]
        if group not in GROUPS:
            continue
        summary["_exp_name"] = exp_name
        collected[group] = summary
    return collected


def metric(summary: dict, key: str, default: float = 0.0) -> float:
    """Read a metric from a BERT summary or a B0 baseline summary."""
    aliases = {
        "val_accuracy": ("val_accuracy", "accuracy"),
        "val_macro_f1": ("val_macro_f1", "macro_f1"),
    }
    for candidate in aliases.get(key, (key,)):
        if summary.get(candidate) is not None:
            return float(summary[candidate])
    return default


def ordered(groups) -> list[str]:
    return [g for g in GROUPS if g in groups]


def format_params(params: float) -> str:
    """Human label for a parameter count (326 -> '326', 1.5k, 14.2M, 108.9M)."""
    if params < 1e3:
        return f"{params:.0f}"
    if params < 1e6:
        return f"{params / 1e3:.1f}k"
    return f"{params / 1e6:.1f}M"


def fig_accuracy_f1(summaries: dict, out: Path, dpi: int) -> None:
    groups = ordered(summaries)
    acc = [metric(summaries[g], "val_accuracy") for g in groups]
    f1 = [metric(summaries[g], "val_macro_f1") for g in groups]
    x = range(len(groups))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars_a = ax.bar([i - width / 2 for i in x], acc, width, label="Accuracy", color="#2c6e9b")
    bars_f = ax.bar([i + width / 2 for i in x], f1, width, label="Macro F1", color="#e08b3c")
    for bars in (bars_a, bars_f):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[g] for g in groups], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Validation score")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("SST-2: B0-B5 validation Accuracy and Macro F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_params_vs_score(summaries: dict, out: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for offset, group in enumerate(ordered(summaries)):
        summary = summaries[group]
        params = max(float(summary.get("trainable_params", 0)), 1.0)
        acc = metric(summary, "val_accuracy")
        ax.scatter(
            params,
            acc,
            s=110,
            color=COLORS[group],
            marker=MARKERS[group],
            label=LABELS[group],
            zorder=3,
        )
        ax.annotate(
            format_params(params),
            (params, acc),
            textcoords="offset points",
            xytext=(7, -10 - 4 * (offset % 3)),
            fontsize=8,
        )
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Validation accuracy")
    ax.set_xscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Cost/benefit: trainable parameters vs accuracy")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_memory_time(summaries: dict, out: Path, dpi: int) -> None:
    groups = ordered(summaries)
    mem = [float(summaries[g].get("peak_memory_mb", 0.0)) for g in groups]
    secs = [float(summaries[g].get("train_time_s", 0.0)) for g in groups]
    x = range(len(groups))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar([LABELS[g] for g in groups], mem, color=[COLORS[g] for g in groups])
    for i, value in enumerate(mem):
        ax1.annotate(f"{value:.0f}", (i, value), ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylabel("Peak GPU memory (MiB)")
    ax1.set_title("Peak memory per group")
    ax1.grid(axis="y", alpha=0.3)
    ax1.tick_params(axis="x", rotation=30, labelsize=8)

    ax2.bar([LABELS[g] for g in groups], secs, color=[COLORS[g] for g in groups])
    for i, value in enumerate(secs):
        ax2.annotate(f"{value:.1f}s", (i, value), ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylabel("Wall-clock training time (s)")
    ax2.set_title("Training time per group")
    ax2.grid(axis="y", alpha=0.3)
    ax2.tick_params(axis="x", rotation=30, labelsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_pooling(summaries: dict, out: Path, dpi: int) -> None:
    available = [g for g in ("B4", "B5") if g in summaries]
    if not available:
        print("[plot] B4/B5 missing, skipping pooling figure")
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    acc = [metric(summaries[g], "val_accuracy") for g in available]
    f1 = [metric(summaries[g], "val_macro_f1") for g in available]
    x = range(len(available))
    width = 0.34
    ax.bar([i - width / 2 for i in x], acc, width, label="Accuracy", color="#2c6e9b")
    ax.bar([i + width / 2 for i in x], f1, width, label="Macro F1", color="#e08b3c")
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.annotate(f"{a:.3f}", (i - width / 2, a), ha="center", va="bottom", fontsize=8)
        ax.annotate(f"{f:.3f}", (i + width / 2, f), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[g] for g in available])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Validation score")
    ax.set_title("[CLS] vs masked-mean pooling (full fine-tuning)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_learning_curves(summaries: dict, out: Path, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    plotted = False
    for group in ordered(summaries):
        history = summaries[group].get("history") or []
        if not history:
            continue
        plotted = True
        epochs = [row["epoch"] for row in history]
        ax1.plot(
            epochs,
            [row["val_accuracy"] for row in history],
            marker=MARKERS[group],
            color=COLORS[group],
            label=LABELS[group],
        )
        ax2.plot(
            epochs,
            [row["val_loss"] for row in history],
            marker=MARKERS[group],
            color=COLORS[group],
            label=LABELS[group],
        )
    if not plotted:
        plt.close(fig)
        print("[plot] no epoch histories, skipping learning curves")
        return
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation accuracy")
    ax1.set_title("Validation accuracy per epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation loss")
    ax2.set_title("Validation loss per epoch")
    for axis in (ax1, ax2):
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries(results_dir, args.suffix)
    if not summaries:
        raise SystemExit(f"no summaries found under {results_dir} (suffix={args.suffix!r})")
    print(f"loaded groups: {', '.join(ordered(summaries))}")

    fig_accuracy_f1(summaries, figures_dir / "fig1_accuracy_f1.png", args.dpi)
    fig_params_vs_score(summaries, figures_dir / "fig2_params_vs_score.png", args.dpi)
    fig_memory_time(summaries, figures_dir / "fig3_memory_time.png", args.dpi)
    fig_pooling(summaries, figures_dir / "fig4_pooling_cls_vs_mean.png", args.dpi)
    fig_learning_curves(summaries, figures_dir / "fig5_learning_curves.png", args.dpi)
    print(f"figures written to {figures_dir}")


if __name__ == "__main__":
    main()
