"""Plot the ablation results from results/ into figures/.

    python experiments/plot_results.py                     # everything available
    python experiments/plot_results.py --only rank init    # subset
    python experiments/plot_results.py --results results --figures figures

Every figure is skipped (with a message) when its input data is missing, so this is
safe to run before the full sweep finishes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.train import load_record  # noqa: E402

# consistent styling across every figure
COLORS = {
    "frozen": "#7f8c8d",
    "full_ft": "#c0392b",
    "lora": "#2980b9",
    "primary": "#2471a3",
    "accent": "#e67e22",
    "green": "#1e8449",
    "purple": "#7d3c98",
}
GRID = {"alpha": 0.3, "linestyle": "--", "linewidth": 0.6}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.autolayout": True,
    }
)


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def load_group(results: Path, names: list[str]) -> dict[str, dict]:
    """Load every experiment directory in ``names`` that has a history.json."""
    out: dict[str, dict] = {}
    for name in names:
        d = results / name
        if (d / "history.json").exists():
            out[name] = load_record(d)
        elif (d / "metrics.json").exists():
            out[name] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return out


def sweep_dirs(results: Path, prefixes: tuple[str, ...]) -> list[str]:
    """Experiment directory names in `results/` matching any prefix."""
    if not results.exists():
        return []
    return sorted(
        p.name for p in results.iterdir() if p.is_dir() and p.name.startswith(prefixes)
    )


def save(fig, path: Path, produced: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    produced.append(path)
    print(f"[figure] {path}")


# --------------------------------------------------------------------------------------
# 1. baseline comparison
# --------------------------------------------------------------------------------------
def plot_baseline(results: Path, figures: Path, produced: list[Path]) -> None:
    names = ["baseline_frozen", "baseline_full_ft", "baseline_lora_qv_r8"]
    data = load_group(results, names)
    if len(data) < 2:
        print("[skip] baseline: need at least 2 of", names)
        return

    labels = list(data)
    short = [n.replace("baseline_", "").replace("_", " ") for n in labels]
    palette = [COLORS["frozen"], COLORS["full_ft"], COLORS["lora"]][: len(labels)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) accuracy vs F1
    ax = axes[0]
    acc = [data[n].get("test", data[n]).get("accuracy", 0) * 100 for n in labels]
    f1 = [data[n].get("test", data[n]).get("macro_f1", 0) * 100 for n in labels]
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], acc, 0.4, label="Accuracy", color=palette)
    ax.bar([i + 0.2 for i in x], f1, 0.4, label="Macro F1",
           color=palette, alpha=0.55, hatch="//", edgecolor="white")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short, rotation=15, ha="right")
    ax.set_ylabel("%")
    ax.set_title("(a) Test quality")
    ax.legend(fontsize=8)
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.text(i - 0.2, a + 0.6, f"{a:.1f}", ha="center", fontsize=7)
        ax.text(i + 0.2, f + 0.6, f"{f:.1f}", ha="center", fontsize=7)

    # (b) cost: trainable params (log) vs peak VRAM
    ax = axes[1]
    params = [data[n].get("params", {}).get("trainable", 0) for n in labels]
    vram = [data[n].get("peak_vram_mb", 0) for n in labels]
    bars = ax.bar(short, params, color=palette)
    ax.set_yscale("log")
    ax.set_ylabel("trainable parameters (log)")
    ax.set_title("(b) Trainable parameter budget")
    ax.tick_params(axis="x", rotation=15)
    for bar, value in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15,
                f"{value / 1e6:.2f}M", ha="center", fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(short, vram, "o--", color=COLORS["accent"], label="peak VRAM")
    ax2.set_ylabel("peak VRAM (MB)", color=COLORS["accent"])
    ax2.tick_params(axis="y", colors=COLORS["accent"])
    ax2.grid(False)

    # (c) validation loss curves
    ax = axes[2]
    for name, color in zip(labels, palette):
        hist = data[name].get("history") or []
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        ax.plot(epochs, [h["val_loss"] for h in hist], "o-", color=color,
                label=name.replace("baseline_", ""), linewidth=1.8, markersize=4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("(c) Convergence")
    ax.legend(fontsize=8)

    save(fig, figures / "01_baseline_comparison.png", produced)


# --------------------------------------------------------------------------------------
# 2. rank sweep
# --------------------------------------------------------------------------------------
def plot_rank(results: Path, figures: Path, produced: list[Path]) -> None:
    names = sweep_dirs(results, ("rank_r",))
    if len(names) < 2:
        print("[skip] rank: need >= 2 rank_* dirs")
        return
    data = load_group(results, names)
    order = sorted(data, key=lambda n: data[n].get("r") or 0)
    ranks = [data[n]["r"] for n in order]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    ax = axes[0]
    acc = [data[n]["test"]["accuracy"] * 100 for n in order]
    f1 = [data[n]["test"]["macro_f1"] * 100 for n in order]
    ax.plot(ranks, acc, "o-", color=COLORS["primary"], label="Accuracy", lw=1.8)
    ax.plot(ranks, f1, "s--", color=COLORS["accent"], label="Macro F1", lw=1.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("rank r")
    ax.set_ylabel("%")
    ax.set_title("(a) Quality vs rank")
    ax.legend(fontsize=8)

    ax = axes[1]
    lora_params = [data[n]["params"]["lora"] for n in order]
    adapter = [data[n].get("adapter_kb", 0) for n in order]
    ax.plot(ranks, lora_params, "o-", color=COLORS["purple"], label="LoRA params", lw=1.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("rank r")
    ax.set_ylabel("LoRA parameters (log)")
    ax.set_title("(b) Capacity cost")
    ax2 = ax.twinx()
    ax2.plot(ranks, adapter, "s--", color=COLORS["green"], label="adapter KB")
    ax2.set_ylabel("adapter file (KB)", color=COLORS["green"])
    ax2.tick_params(axis="y", colors=COLORS["green"])
    ax2.grid(False)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[2]
    for name in order:
        hist = data[name].get("history") or []
        if not hist:
            continue
        ax.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist],
                "o-", label=f"r={data[name]['r']}", lw=1.6, markersize=4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("(c) Convergence vs rank")
    ax.legend(fontsize=8)

    save(fig, figures / "02_rank_ablation.png", produced)


# --------------------------------------------------------------------------------------
# 3. placement (+ matched budget)
# --------------------------------------------------------------------------------------
def _placement_panel(ax, data: dict[str, dict], title: str, strip: str) -> None:
    """One panel: bars = test accuracy, sorted by LoRA budget, params annotated."""
    if len(data) < 2:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    # sort by budget so the parameter cost reads left-to-right, independent of placement
    names = sorted(data, key=lambda n: data[n]["params"]["lora"])
    labels = [n.replace(strip, "") for n in names]
    acc = [data[n]["test"]["accuracy"] * 100 for n in names]
    params = [data[n]["params"]["lora"] for n in names]
    reference = max(params)

    colors = [COLORS["primary"]] * len(names)
    # highlight rows whose budget is within 12% of the largest, i.e. actually comparable
    for i, p in enumerate(params):
        if abs(p - reference) / reference <= 0.12:
            colors[i] = COLORS["green"]

    bars = ax.bar(range(len(names)), acc, color=colors, alpha=0.88, width=0.62)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(title)

    lo = min(acc)
    hi = max(acc)
    pad = max(0.8, (hi - lo) * 0.45)
    ax.set_ylim(max(0.0, lo - pad * 2.2), hi + pad)

    for bar, a, p in zip(bars, acc, params):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + pad * 0.12,
            f"{a:.2f}%\n{p / 1024:.0f}K ({p / reference * 100:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            linespacing=1.25,
        )
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=COLORS["green"], alpha=0.88),
            plt.Rectangle((0, 0), 1, 1, color=COLORS["primary"], alpha=0.88),
        ],
        labels=["budget matched (within 12%)", "budget differs"],
        fontsize=7.5,
        loc="lower right",
    )


def plot_placement(results: Path, figures: Path, produced: list[Path]) -> None:
    plain = sweep_dirs(results, ("place_",))
    matched = sweep_dirs(results, ("matched_",))
    if len(plain) < 2 and len(matched) < 2:
        print("[skip] placement: not enough runs")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    _placement_panel(
        axes[0],
        load_group(results, plain),
        "(a) Fixed r = 8 — placement and capacity both move",
        "place_",
    )
    _placement_panel(
        axes[1],
        load_group(results, matched),
        "(b) Matched budget — the controlled comparison",
        "matched_",
    )

    save(fig, figures / "03_placement_ablation.png", produced)


# --------------------------------------------------------------------------------------
# 4. initialisation (loss + grad norms)
# --------------------------------------------------------------------------------------
def plot_init(results: Path, figures: Path, produced: list[Path]) -> None:
    names = sweep_dirs(results, ("init_",))
    data = load_group(results, names)
    if len(data) < 2:
        print("[skip] init: need >= 2 init_* dirs")
        return

    palette = [COLORS["lora"], COLORS["accent"], COLORS["purple"], COLORS["green"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) first-step losses
    ax = axes[0]
    for (name, rec), color in zip(data.items(), palette):
        grad_log = rec.get("grad_log") or []
        if not grad_log:
            continue
        ax.plot([g["step"] for g in grad_log], [g["loss"] for g in grad_log],
                "o-", label=name.replace("init_", ""), color=color, lw=1.8, markersize=5)
    ax.set_xlabel("step")
    ax.set_ylabel("training loss")
    ax.set_title("(a) Loss at the first steps")
    ax.legend(fontsize=8)

    # (b) grad norm of A
    ax = axes[1]
    for (name, rec), color in zip(data.items(), palette):
        grad_log = rec.get("grad_log") or []
        if not grad_log:
            continue
        ax.plot([g["step"] for g in grad_log],
                [max(g["grad_norm_A"], 1e-12) for g in grad_log],
                "o-", label=name.replace("init_", ""), color=color, lw=1.8, markersize=5)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("||grad A|| (log)")
    ax.set_title("(b) A receives no gradient while B = 0")
    ax.legend(fontsize=8)

    # (c) grad norm of B
    ax = axes[2]
    for (name, rec), color in zip(data.items(), palette):
        grad_log = rec.get("grad_log") or []
        if not grad_log:
            continue
        ax.plot([g["step"] for g in grad_log],
                [max(g["grad_norm_B"], 1e-12) for g in grad_log],
                "o-", label=name.replace("init_", ""), color=color, lw=1.8, markersize=5)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("||grad B|| (log)")
    ax.set_title("(c) B gradient is live from step 0")
    ax.legend(fontsize=8)

    save(fig, figures / "04_init_ablation.png", produced)


# --------------------------------------------------------------------------------------
# 5. scaling sweep
# --------------------------------------------------------------------------------------
def plot_scaling(results: Path, figures: Path, produced: list[Path]) -> None:
    names = sweep_dirs(results, ("scaling_",))
    data = load_group(results, names)
    if len(data) < 2:
        print("[skip] scaling: need >= 2 scaling_* dirs")
        return

    order = sorted(data, key=lambda n: data[n].get("scaling") or 0)
    scalings = [data[n]["scaling"] for n in order]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    acc = [data[n]["test"]["accuracy"] * 100 for n in order]
    f1 = [data[n]["test"]["macro_f1"] * 100 for n in order]
    ax.plot(scalings, acc, "o-", color=COLORS["primary"], label="Accuracy", lw=1.8)
    ax.plot(scalings, f1, "s--", color=COLORS["accent"], label="Macro F1", lw=1.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(scalings)
    ax.set_xticklabels([f"{s:g}" for s in scalings])
    ax.set_xlabel("alpha / r")
    ax.set_ylabel("test %")
    ax.set_title("(a) Quality vs scaling")
    ax.legend(fontsize=8)

    ax = axes[1]
    for name in order:
        hist = data[name].get("history") or []
        if not hist:
            continue
        ax.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist],
                "o-", label=f"α/r={data[name]['scaling']:g}", lw=1.6, markersize=4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("(b) Convergence vs scaling")
    ax.legend(fontsize=8)

    save(fig, figures / "05_scaling_ablation.png", produced)


# --------------------------------------------------------------------------------------
# 6. merge verification
# --------------------------------------------------------------------------------------
def plot_merge(results: Path, figures: Path, produced: list[Path]) -> None:
    path = results / "verify_merge.json"
    if not path.exists():
        print("[skip] merge: results/verify_merge.json missing (run experiments/verify_merge.py)")
        return
    rep = json.loads(path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    latency = rep["latency_ms"]
    flops = rep.get("theoretical_flops") or {}
    bars = ["unmerged\n(BA path)", "merged\n(W0+BA)"]
    values = [latency["unmerged"]["min_ms"], latency["merged"]["min_ms"]]
    ax.bar(bars, values, color=[COLORS["accent"], COLORS["primary"]], alpha=0.85)
    for i, value in enumerate(values):
        ax.text(i, value + max(values) * 0.02, f"{value:.2f} ms", ha="center", fontsize=8)
    ax.set_ylabel("min latency per batch (ms)")
    ax.set_title("(a) Wall-clock: merge vs no-merge", fontsize=10.5)
    ax.set_ylim(0, max(values) * 1.28)
    ax.text(
        0.5,
        0.06,
        f"unmerged − merged = {latency.get('measured_unmerged_overhead_pct', 0):+.1f}%,\n"
        f"but timer noise floor is {latency.get('noise_floor_pct', 0):.0f}%\n"
        f"theoretical MAC overhead (unmerged): "
        f"{flops.get('overhead_pct_unmerged', 0):.2f}%",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fdf3e7", "edgecolor": COLORS["accent"]},
    )

    ax = axes[1]
    eq = rep["equivalence"]
    checks = [
        f"max |Δlogit| (merge)\n{eq['max_abs_logit_diff']:.1e}",
        f"prediction agreement\n{eq['prediction_agreement'] * 100:.1f}%",
        f"double-merge drift\n{rep['idempotency']['max_weight_drift_after_double_merge']:.1e}",
        f"W0 drift (unmerge)\n{rep['unmerge']['max_w0_drift']:.1e}",
    ]
    ax.axis("off")
    ax.set_title("(b) Equivalence checks (all must be ~0)")
    for i, text in enumerate(checks):
        y = 0.85 - i * 0.22
        ax.add_patch(plt.Rectangle((0.05, y - 0.08), 0.9, 0.16,
                                   transform=ax.transAxes, facecolor="#eaf3fb",
                                   edgecolor=COLORS["primary"], linewidth=0.8))
        ax.text(0.5, y, text, ha="center", va="center", transform=ax.transAxes, fontsize=9)

    save(fig, figures / "06_merge_verification.png", produced)


# --------------------------------------------------------------------------------------
# 7. loss curves overview (all LoRA runs)
# --------------------------------------------------------------------------------------
def plot_loss_overview(results: Path, figures: Path, produced: list[Path]) -> None:
    names = sweep_dirs(results, ("baseline_", "rank_", "place_", "matched_", "init_", "scaling_"))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    plotted = 0
    for name in names:
        d = results / name
        if not (d / "history.json").exists():
            continue
        hist = load_record(d).get("history") or []
        if not hist:
            continue
        ax.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist],
                "-", alpha=0.55, lw=1.2, label=name if plotted < 8 else None)
        plotted += 1
    if plotted < 2:
        plt.close(fig)
        print("[skip] loss overview: need >= 2 runs with history.json")
        return
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title(f"Validation loss across {plotted} runs")
    ax.legend(fontsize=7, ncol=2)
    save(fig, figures / "00_loss_overview.png", produced)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
PLOTTERS = {
    "baseline": plot_baseline,
    "rank": plot_rank,
    "placement": plot_placement,
    "init": plot_init,
    "scaling": plot_scaling,
    "merge": plot_merge,
    "overview": plot_loss_overview,
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Plot LoRA ablation results")
    p.add_argument("--results", type=str, default=str(ROOT / "results"))
    p.add_argument("--figures", type=str, default=str(ROOT / "figures"))
    p.add_argument("--only", nargs="*", default=None, choices=list(PLOTTERS))
    args = p.parse_args(argv)

    results = Path(args.results)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)

    produced: list[Path] = []
    for key in args.only or list(PLOTTERS):
        try:
            PLOTTERS[key](results, figures, produced)
        except Exception as exc:  # noqa: BLE001 - one broken figure must not stop the rest
            print(f"[warn] {key} plot failed: {type(exc).__name__}: {exc}")

    print(f"\n[done] {len(produced)} figure(s) in {figures}")
    return 0 if produced else 1


if __name__ == "__main__":
    raise SystemExit(main())
