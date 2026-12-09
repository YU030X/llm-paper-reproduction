"""Plot the ablation results into ``figures/``.

Usage (from ``01-transformer/``):

    python experiments/plot_results.py                 # every figure that has data
    python experiments/plot_results.py --only loss grad # subset

Figures produced (only when the corresponding results exist):

  fig1_loss_curves.png          train/val loss of every run
  fig2_grad_norm_curves.png     per-epoch mean gradient norm
  fig3_bleu_ablation.png        BLEU bar chart for T0~T4
  fig4_head_sweep.png           n_heads vs BLEU and wall-clock time
  fig5_word_order_sensitivity.png  T0 vs T2 BLEU with original vs shuffled source words
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# consistent styling
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    }
)

# display order + colour for the main experiments
ORDER = [
    "T0_baseline", "T1_no_scale", "T2_no_pos", "T3_no_residual",
    "T4_constant_lr", "T5_h1", "T5_h2", "T5_h8",
]
LABELS = {
    "T0_baseline": "T0 baseline (h=4)",
    "T1_no_scale": "T1 no scaling",
    "T2_no_pos": "T2 no pos-enc",
    "T3_no_residual": "T3 no residual",
    "T4_constant_lr": "T4 constant lr",
    "T5_h1": "T5 h=1",
    "T5_h2": "T5 h=2",
    "T5_h8": "T5 h=8",
}
COLORS = {
    "T0_baseline": "#1f77b4",
    "T1_no_scale": "#d62728",
    "T2_no_pos": "#ff7f0e",
    "T3_no_residual": "#2ca02c",
    "T4_constant_lr": "#9467bd",
    "T5_h1": "#8c564b",
    "T5_h2": "#e377c2",
    "T5_h8": "#17becf",
}
ABLATIONS_T0_T4 = ["T0_baseline", "T1_no_scale", "T2_no_pos", "T3_no_residual", "T4_constant_lr"]
HEAD_RUNS = ["T5_h1", "T5_h2", "T0_baseline", "T5_h8"]  # h = 1, 2, 4, 8
HEAD_NUMBERS = {"T5_h1": 1, "T5_h2": 2, "T0_baseline": 4, "T5_h8": 8}


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def load_metrics(exp_name: str) -> dict | None:
    path = RESULTS_DIR / exp_name / "metrics.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("history"):
        return None
    return payload


def available(names: list[str]) -> list[str]:
    return [n for n in names if load_metrics(n) is not None]


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def fig_loss_curves(names: list[str], out: Path) -> bool:
    names = available(names)
    if not names:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name in names:
        history = load_metrics(name)["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_loss"] for h in history],
                     label=LABELS.get(name, name), color=COLORS.get(name), lw=1.8)
        axes[1].plot(epochs, [h["val_loss"] for h in history],
                     label=LABELS.get(name, name), color=COLORS.get(name), lw=1.8)
    axes[0].set(title="Training loss", xlabel="epoch", ylabel="cross-entropy (label smoothed)")
    axes[1].set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy (label smoothed)")
    axes[0].legend(fontsize=8, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_grad_norm_curves(names: list[str], out: Path) -> bool:
    names = available(names)
    if not names:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in names:
        history = load_metrics(name)["history"]
        epochs = [h["epoch"] for h in history]
        ax.plot(epochs, [h["train_grad_norm_mean"] for h in history],
                label=LABELS.get(name, name), color=COLORS.get(name), lw=1.8)
    ax.set(title="Mean gradient norm per epoch (pre-clipping)",
           xlabel="epoch", ylabel="‖∇‖₂ (mean over steps)", yscale="log")
    ax.legend(fontsize=8, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_bleu_ablation(names: list[str], out: Path) -> bool:
    names = available(names)
    if not names:
        return False
    summaries = {n: load_metrics(n) for n in names}
    best = [summaries[n]["summary"]["best_val_bleu"] for n in names]
    final = [summaries[n]["history"][-1]["val_bleu"] for n in names]
    x = range(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bars1 = ax.bar([i - width / 2 for i in x], best, width,
                   label="best epoch", color=[COLORS.get(n) for n in names])
    bars2 = ax.bar([i + width / 2 for i in x], final, width,
                   label="final epoch", color=[COLORS.get(n) for n in names], alpha=0.45,
                   hatch="//", edgecolor="white")
    ax.bar_label(bars1, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(bars2, fmt="%.1f", fontsize=8, padding=2, color="#555555")
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS.get(n, n) for n in names], rotation=12, fontsize=9)
    ax.set(title="BLEU ablation: full model vs. single-design removals (Multi30k val)",
           ylabel="corpus BLEU")
    ax.legend(frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_head_sweep(names: list[str], out: Path) -> bool:
    names = available(names)
    if len(names) < 2:
        return False
    points = sorted(
        ((HEAD_NUMBERS[n], load_metrics(n)) for n in names), key=lambda kv: kv[0]
    )
    heads = [h for h, _ in points]
    best_bleu = [m["summary"]["best_val_bleu"] for _, m in points]
    times = [m["summary"]["epoch_time_mean"] for _, m in points]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(heads, best_bleu, "o-", color="#1f77b4", lw=2, ms=7, label="best val BLEU")
    for h, bleu in zip(heads, best_bleu):
        ax.annotate(f"{bleu:.1f}", (h, bleu), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8)
    ax.set(xscale="log", xlabel="number of heads (log scale)", ylabel="best val BLEU",
           title=f"Head count vs. quality & cost (d_model={load_metrics(names[0])['summary']['resolved_arch']['d_model']})")
    ax.set_xticks(heads)
    ax.set_xticklabels([str(h) for h in heads])

    ax2 = ax.twinx()
    ax2.plot(heads, times, "s--", color="#d62728", lw=1.6, ms=6, label="epoch time")
    ax2.set_ylabel("mean epoch time (s)", color="#d62728")
    ax2.tick_params(axis="y", colors="#d62728")
    ax2.grid(False)

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=9, loc="lower right")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_word_order(names: list[str], out: Path) -> bool:
    """T0 vs T2: BLEU on the original vs. word-shuffled source sentences."""
    usable = []
    for name in names:
        metrics = load_metrics(name)
        if metrics is None:
            continue
        history = metrics["history"]
        if "val_bleu_shuffled_src" not in history[0]:
            continue
        usable.append((name, metrics))
    if not usable:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for name, metrics in usable:
        history = metrics["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["val_bleu"] for h in history], "-",
                     color=COLORS.get(name), lw=2, label=f"{LABELS.get(name, name)} — original")
        axes[0].plot(epochs, [h["val_bleu_shuffled_src"] for h in history], "--",
                     color=COLORS.get(name), lw=1.6, alpha=0.8,
                     label=f"{LABELS.get(name, name)} — shuffled src")
    axes[0].set(title="BLEU vs. source word order", xlabel="epoch", ylabel="corpus BLEU")
    axes[0].legend(fontsize=7.5, frameon=False)

    labels, original, shuffled = [], [], []
    for name, metrics in usable:
        best = max(metrics["history"], key=lambda h: h["val_bleu"])
        labels.append(LABELS.get(name, name))
        original.append(best["val_bleu"])
        shuffled.append(best.get("val_bleu_shuffled_src", 0.0))
    x = range(len(labels))
    width = 0.36
    b1 = axes[1].bar([i - width / 2 for i in x], original, width, label="original order",
                     color=[COLORS.get(n) for n, _ in usable])
    b2 = axes[1].bar([i + width / 2 for i in x], shuffled, width, label="shuffled words",
                     color=[COLORS.get(n) for n, _ in usable], alpha=0.45, hatch="\\\\",
                     edgecolor="white")
    axes[1].bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    axes[1].bar_label(b2, fmt="%.1f", fontsize=8, padding=2, color="#555")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set(title="Best-epoch BLEU: word order sensitivity", ylabel="corpus BLEU")
    axes[1].legend(frameon=False, fontsize=9)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


FIGURES = {
    "loss": ("fig1_loss_curves.png", lambda out: fig_loss_curves(ORDER, out)),
    "grad": ("fig2_grad_norm_curves.png", lambda out: fig_grad_norm_curves(ORDER, out)),
    "bleu": ("fig3_bleu_ablation.png", lambda out: fig_bleu_ablation(ABLATIONS_T0_T4, out)),
    "heads": ("fig4_head_sweep.png", lambda out: fig_head_sweep(HEAD_RUNS, out)),
    "order": ("fig5_word_order_sensitivity.png",
              lambda out: fig_word_order(["T0_baseline", "T2_no_pos"], out)),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plot ablation results into figures/")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), default=None)
    args = parser.parse_args(argv)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    wanted = args.only or list(FIGURES)
    made, skipped = [], []
    for key in wanted:
        filename, builder = FIGURES[key]
        out = FIGURES_DIR / filename
        if builder(out):
            made.append(filename)
        else:
            skipped.append(filename)

    for name in made:
        print(f"wrote {FIGURES_DIR / name}")
    if skipped:
        print("skipped (missing results): " + ", ".join(skipped))
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
