"""生成 04 阶段图表到 figures/。

用法：
    python experiments/plot_results.py                      # 用 results/ 下已有汇总
    python experiments/plot_results.py --dataset eval_50     # 指定数据集
    python experiments/plot_results.py --dpi 200

图表清单：
    1. fig_compare.png      E0~E6 综合对比（多子图雷达式柱状）
    2. fig_ablation.png     A1~A6 相对完整基线的能力缺口
    3. fig_stress.png       100%→0% 检索质量退化曲线
    4. fig_pareto.png       准确性-开销帕累托前沿
    5. fig_refusal.png      拒答召回 vs 可回答问题误拒率
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

PALETTE = ["#5B8FF9", "#61DDAA", "#65789B", "#F6BD16", "#7262FD", "#78D3F8", "#9661BC"]
MODE_ORDER = ["E0", "E1", "E2", "E3", "E4", "E5", "E6"]
ABLATION_ORDER = ["A1", "A2", "A3", "A4", "A5", "A6"]


def load_summary(name: str) -> dict | None:
    path = RESULTS_DIR / name
    if not path.is_file():
        print(f"[SKIP] 缺少 {name}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _methods(summary: dict) -> dict[str, dict]:
    return summary.get("methods") or {}


def _ordered(methods: dict[str, dict], order: list[str]) -> list[tuple[str, dict]]:
    return [(label, methods[label]) for label in order if label in methods]


def _bar(value: float | None) -> float:
    return 0.0 if value is None else float(value)


# --------------------------------------------------------------------------- #
def plot_compare(summary: dict, *, dpi: int) -> Path | None:
    methods = _methods(summary)
    entries = _ordered(methods, MODE_ORDER)
    if not entries:
        return None
    labels = [label for label, _ in entries]
    panels = [
        ("召回率 Recall@K", "recall_at_k"),
        ("答案正确率", "accuracy"),
        ("要点覆盖率", "snippet_coverage"),
        ("Faithfulness", "faithfulness"),
        ("拒答 Recall", "refusal_recall"),
        ("误拒率（越低越好）", "answerable_false_refusal"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (title, key) in zip(axes.flat, panels, strict=True):
        values = [_bar(entry.get(key)) for _, entry in entries]
        bars = ax.bar(labels, values, color=PALETTE[: len(labels)])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.05)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", fontsize=8)
    fig.suptitle(f"E0~E6 对照组综合对比（{summary.get('dataset', '')}）", fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / "fig_compare.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_ablation(
    summary: dict, *, dpi: int, baseline: dict[str, dict] | None = None
) -> Path | None:
    methods = _methods(summary)
    entries = _ordered(methods, ABLATION_ORDER)
    if not entries:
        return None
    metrics = [
        ("答案正确率", "accuracy"),
        ("Recall@K", "recall_at_k"),
        ("Faithfulness", "faithfulness"),
        ("拒答 Recall", "refusal_recall"),
    ]
    labels = [label for label, _ in entries]
    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, (title, key) in enumerate(metrics):
        values = [_bar(entry.get(key)) for _, entry in entries]
        ax.bar(x + (index - 1.5) * width, values, width, label=title,
               color=PALETTE[index % len(PALETTE)])
        # 完整基线（E5；A6 用 E6）参考线：没有它就分不清「消融掉了多少」
        base = (baseline or {}).get("E5") or {}
        base_value = base.get(key)
        if base_value is not None:
            ax.axhline(float(base_value), linestyle=":", linewidth=1.0,
                       color=PALETTE[index % len(PALETTE)], alpha=0.65)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("分数")
    ax.set_title(f"A1~A6 消融：相对完整基线的能力缺口（{summary.get('dataset', '')}）")
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    path = FIGURES_DIR / "fig_ablation.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_stress(summary: dict, *, dpi: int) -> Path | None:
    methods = _methods(summary)
    if not methods:
        return None
    # 汇总已按模式聚合：每个模式自带 ratios/accuracy_curve/recall_curve 三条平行数组。
    by_mode = {
        label: data for label, data in methods.items()
        if isinstance(data, dict) and data.get("ratios")
    }
    if not by_mode:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ordered = sorted(
        by_mode.items(),
        key=lambda item: MODE_ORDER.index(item[0]) if item[0] in MODE_ORDER else 99,
    )
    for index, (mode, data) in enumerate(ordered):
        pairs = sorted(zip(data["ratios"], data["accuracy_curve"], data["recall_curve"]),
                       key=lambda item: item[0])
        ratios = [p[0] for p in pairs]
        accuracy = [p[1] for p in pairs]
        recall = [p[2] for p in pairs]
        color = PALETTE[index % len(PALETTE)]
        slope = (data.get("metrics") or {}).get("degradation_slope")
        label = f"{mode}（斜率 {slope:.2f}）" if isinstance(slope, float) else mode
        axes[0].plot(ratios, accuracy, marker="o", label=label, color=color)
        axes[1].plot(ratios, recall, marker="s", label=mode, color=color)
    for ax, title in zip(axes, ("答案正确率", "Recall@K"), strict=True):
        ax.set_title(f"{title} vs 相关证据比例")
        ax.set_xlabel("相关证据比例（10 条槽位）")
        ax.set_ylabel(title)
        ax.invert_xaxis()
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=9)
        ax.set_xticks(sorted({1.0, 0.8, 0.6, 0.4, 0.2, 0.0}))
    fig.suptitle(f"检索质量压力测试退化曲线（{summary.get('dataset', '')}）", fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / "fig_stress.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_pareto(compare: dict, *, dpi: int) -> Path | None:
    methods = _methods(compare)
    entries = _ordered(methods, MODE_ORDER)
    if not entries:
        return None
    fig, ax = plt.subplots(figsize=(9, 6))
    points = []
    for label, data in entries:
        accuracy = _bar(data.get("accuracy"))
        tokens = _bar(data.get("avg_total_tokens"))
        latency = _bar(data.get("p50_latency_ms"))
        points.append((tokens, accuracy, label, latency))
        ax.scatter(tokens, accuracy, s=90, color=PALETTE[MODE_ORDER.index(label) % len(PALETTE)])
        ax.annotate(f"{label}\n{latency:.0f}ms", (tokens, accuracy),
                    textcoords="offset points", xytext=(8, 6), fontsize=8)
    frontier: list[tuple[float, float]] = []
    best = -1.0
    for tokens, accuracy, _, _ in sorted(points):
        if accuracy > best:
            frontier.append((tokens, accuracy))
            best = accuracy
    if len(frontier) >= 2:
        fx, fy = zip(*frontier, strict=True)
        ax.plot(fx, fy, linestyle="--", color="#888888", linewidth=1.2, label="帕累托前沿")
        ax.legend(fontsize=9)
    ax.set_xlabel("平均 Token 消耗 / 条")
    ax.set_ylabel("答案正确率")
    ax.set_title(f"准确性-开销帕累托图（{compare.get('dataset', '')}）")
    fig.tight_layout()
    path = FIGURES_DIR / "fig_pareto.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_refusal(compare: dict, *, dpi: int) -> Path | None:
    methods = _methods(compare)
    entries = _ordered(methods, MODE_ORDER)
    if not entries:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for label, data in entries:
        recall = _bar(data.get("refusal_recall"))
        false_refusal = _bar(data.get("answerable_false_refusal"))
        ax.scatter(false_refusal, recall, s=110,
                   color=PALETTE[MODE_ORDER.index(label) % len(PALETTE)])
        ax.annotate(label, (false_refusal, recall), textcoords="offset points",
                    xytext=(7, 5), fontsize=9)
    ax.plot([0, 1], [0, 1], linestyle=":", color="#cccccc", label="随机基线")
    ax.set_xlabel("可回答问题误拒率（越低越好）")
    ax.set_ylabel("拒答 Recall（越高越好）")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"拒答能力：拒答召回 vs 误拒率（{compare.get('dataset', '')}）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = FIGURES_DIR / "fig_refusal.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 04 阶段图表")
    parser.add_argument("--dataset", default="eval_50")
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args(argv)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    compare = load_summary(f"summary_compare_{args.dataset}.json")
    ablation = load_summary(f"summary_ablation_{args.dataset}.json")
    stress = load_summary(f"summary_stress_{args.dataset}.json")

    if compare:
        for maker in (plot_compare, plot_pareto, plot_refusal):
            path = maker(compare, dpi=args.dpi)
            if path:
                produced.append(path)
    if ablation:
        path = plot_ablation(ablation, dpi=args.dpi,
                             baseline=_methods(compare) if compare else None)
        if path:
            produced.append(path)
    if stress:
        path = plot_stress(stress, dpi=args.dpi)
        if path:
            produced.append(path)

    if not produced:
        print("[FAIL] 没有可绘图的数据，请先运行 experiments/run_experiments.py")
        return 1
    for path in produced:
        print(f"[OK] {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
