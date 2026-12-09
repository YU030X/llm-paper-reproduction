"""统一实验运行器：compare / ablation / stress 三套实验 + 断点续跑。

用法：
    python experiments/run_experiments.py --dataset eval_50 --suite compare
    python experiments/run_experiments.py --dataset eval_200 --suite all --resume
    python experiments/run_experiments.py --dataset eval_50 --suite stress --modes E1,E5

产物（results/）：
    cases_<suite>_<dataset>.jsonl      逐条用例结果（追加写，断点续跑的数据源）
    summary_<suite>_<dataset>.json     六维指标汇总
    summary_<suite>_<dataset>.csv      汇总表（可直接贴进报告）
    summary_<suite>_<dataset>.md       Markdown 汇总表
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bridge import CallMeter, LocalKnowledgeBase, load_endpoint_config  # noqa: E402
from src.datasets import load_dataset, summarize  # noqa: E402
from src.fixed_pool import RATIO_LEVELS  # noqa: E402
from src.metrics import (  # noqa: E402
    CaseResult,
    aggregate,
    curve_auc,
    degradation_slope,
    format_markdown_table,
    metrics_row,
)
from src.pipeline import (  # noqa: E402
    ExperimentConfig,
    Pipeline,
    build_context,
    build_pipeline_configs,
)

RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "configs"
STRESS_MODE_ORDER = ["E1", "E3", "E4", "E5", "E6"]


def load_thresholds() -> tuple[float, float]:
    path = CONFIG_DIR / "thresholds.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        thresholds = payload.get("thresholds") or {}
        return float(thresholds.get("tau_high", 0.55)), float(thresholds.get("tau_low", 0.08))
    print("[WARN] 未找到 configs/thresholds.json，使用默认 tau_high=0.55 / tau_low=0.08")
    return 0.55, 0.08


def apply_gate(configs: list[ExperimentConfig], tau_high: float, tau_low: float) -> list[ExperimentConfig]:
    return [
        ExperimentConfig(**{**asdict(cfg), "tau_high": tau_high, "tau_low": tau_low})
        for cfg in configs
    ]


def case_key(config: ExperimentConfig, sample_id: str) -> str:
    return f"{config.display_name()}|{sample_id}|{config.relevant_ratio}|{config.seed}"


def load_done(cases_path: Path) -> tuple[set[str], int]:
    """返回（已完成 key 集合, 需剔除的报错行数）。

    报错用例不算「已完成」：它们会在续跑时被重试，而不是把一次上游故障永久钉进结果。
    """
    done: set[str] = set()
    errors = 0
    if not cases_path.is_file():
        return done, errors
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("error"):
            errors += 1
            continue
        done.add(
            f"{row.get('_label') or row.get('mode')}|{row.get('sample_id')}|"
            f"{row.get('relevant_ratio')}|{row.get('seed')}"
        )
    return done, errors


async def run_suite(
    *,
    dataset: str,
    suite: str,
    configs: list[ExperimentConfig],
    samples: list[dict],
    resume: bool,
    concurrency: int,
    limit: int | None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases_path = RESULTS_DIR / f"cases_{suite}_{dataset}.jsonl"
    done, error_lines = load_done(cases_path) if resume else (set(), 0)
    if not resume and cases_path.is_file():
        cases_path.unlink()
    elif resume and error_lines:
        # 续跑前剔掉历史报错行，避免同一用例出现两条（一条失败、一条成功）。
        keep = [
            line for line in cases_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not json.loads(line).get("error")
        ]
        cases_path.write_text(
            "\n".join(keep) + "\n", encoding="utf-8"
        )
        print(f"[resume] 剔除 {error_lines} 条历史报错用例以便重试")

    endpoint = load_endpoint_config()
    kb = LocalKnowledgeBase()
    active_samples = samples[:limit] if limit else samples
    total = len(configs) * len(active_samples)
    print(f"[{suite}/{dataset}] 配置 {len(configs)} × 样本 {len(active_samples)} = {total} 条用例；"
          f"已完成 {len(done)} 条")

    semaphore = asyncio.Semaphore(max(1, concurrency))
    completed = 0
    started = time.perf_counter()
    lock = asyncio.Lock()

    async def one(config: ExperimentConfig, sample: dict) -> None:
        nonlocal completed
        key = case_key(config, sample["id"])
        if key in done:
            completed += 1
            return
        async with semaphore:
            meter = CallMeter()
            ctx = build_context(kb=kb, endpoint=endpoint, config=config, meter=meter)
            try:
                pipeline = Pipeline(ctx, config)
                result = await pipeline.answer(_with_distractors(sample))
            finally:
                # 共用底层客户端时不要重复关闭；此处每个用例独立装配，安全
                for client in (ctx.llm, ctx.embedder, ctx.reranker):
                    if client is not None:
                        await client.aclose()
        async with lock:
            completed += 1
            payload = result.as_dict()
            payload["_label"] = config.display_name()
            payload["_config"] = config.as_dict()
            with cases_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - started
            eta_min = (elapsed / completed) * (total - completed) / 60 if completed else 0.0
            status = "OK" if not result.error else f"ERR({result.error[:40]})"
            print(f"  [{completed}/{total}] {config.display_name():<10} {sample['id']:<10} "
                  f"{status} {result.latency_total_ms:.0f}ms tokens={result.total_tokens} "
                  f"已耗时 {elapsed / 60:.1f}min ETA {eta_min:.1f}min")

    await asyncio.gather(*(one(cfg, sample) for cfg in configs for sample in active_samples))
    print(f"[{suite}/{dataset}] 完成，用时 {(time.perf_counter() - started) / 60:.1f} 分钟")
    return cases_path


def _with_distractors(sample: dict) -> dict:
    """干扰题：把 distractor_docs 注入样本，供固定池构造使用。"""

    if sample.get("distractor_docs"):
        enriched = dict(sample)
        enriched["stress"] = True
        return enriched
    return sample


def read_cases(cases_path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def to_case_result(row: dict) -> CaseResult:
    fields = {k: v for k, v in row.items() if not k.startswith("_")}
    known = set(CaseResult.__dataclass_fields__)
    return CaseResult(**{k: v for k, v in fields.items() if k in known})


def summarize_suite(cases_path: Path, suite: str, dataset: str) -> dict[str, object]:
    rows = read_cases(cases_path)
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    errored: dict[str, int] = defaultdict(int)
    for row in rows:
        raw_label = row.get("_label") or row["mode"]
        if row.get("error"):
            # 上游失败（如余额耗尽 402）不是模型能力，直接排除出指标计算并单独计数，
            # 否则这些空答案会被当作 0 分，把整条曲线压平。
            errored[raw_label] += 1
            continue
        # 压力测试按「模式」聚合（E1/E3/E4/E5/E6），否则每个比例档各成一组，
        # 退化斜率会因为组内只有一个 ratio 而恒为空。
        label = raw_label.split("@")[0] if suite == "stress" else raw_label
        grouped[label].append(to_case_result(row))

    summary: dict[str, object] = {
        "suite": suite,
        "dataset": dataset,
        "cases": len(rows),
        "valid_cases": len(rows) - sum(errored.values()),
        "errored_cases": dict(sorted(errored.items())),
        "methods": {},
    }
    table_rows: list[dict[str, object]] = []
    for label, records in sorted(
        grouped.items(),
        key=lambda item: (STRESS_MODE_ORDER.index(item[0]) if item[0] in STRESS_MODE_ORDER else 99),
    ):
        metrics = aggregate(records)
        if suite == "stress":
            ratios = sorted({r.relevant_ratio for r in records})
            accuracy_curve = []
            recall_curve = []
            for ratio in ratios:
                subset = [r for r in records if r.relevant_ratio == ratio]
                sub_metrics = aggregate(subset)
                accuracy_curve.append(sub_metrics.accuracy)
                recall_curve.append(sub_metrics.recall_at_k)
            metrics.degradation_slope = degradation_slope(ratios, accuracy_curve)
            metrics.curve_auc = curve_auc(ratios, accuracy_curve)
            summary["methods"][label] = {  # type: ignore[index]
                "ratios": ratios,
                "accuracy_curve": accuracy_curve,
                "recall_curve": recall_curve,
                "metrics": asdict(metrics),
            }
        else:
            summary["methods"][label] = asdict(metrics)  # type: ignore[index]
        row = metrics_row(metrics, label=label)
        row["errored"] = errored.get(label, 0)
        table_rows.append(row)

    summary["table_markdown"] = format_markdown_table(table_rows)  # type: ignore[index]
    summary["table_rows"] = table_rows  # type: ignore[index]

    base = RESULTS_DIR / f"summary_{suite}_{dataset}"
    base.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    base.with_suffix(".md").write_text(
        f"# {suite} / {dataset}\n\n" + str(summary["table_markdown"]) + "\n",  # type: ignore[index]
        encoding="utf-8",
    )
    with base.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"[OK] 汇总写入 {base}.json/.csv/.md")
    return summary


async def main_async(args: argparse.Namespace) -> int:
    samples, meta = load_dataset(args.dataset)
    print(f"数据集 {args.dataset}: {len(samples)} 条 {summarize(samples)} corpus={meta.corpus_sha256}")
    tau_high, tau_low = load_thresholds()
    print(f"门控阈值（来自 dev_20 校准）: tau_high={tau_high} tau_low={tau_low}")

    suites = ["compare", "ablation", "stress"] if args.suite == "all" else [args.suite]
    for suite in suites:
        configs = build_pipeline_configs(suite)
        if args.modes:
            wanted = {m.strip() for m in args.modes.split(",") if m.strip()}
            configs = [c for c in configs if c.mode in wanted]
        if suite == "stress":
            configs = [
                ExperimentConfig(**{**asdict(c), "pool_docs": args.pool_docs})
                for c in configs
            ]
        configs = apply_gate(configs, tau_high, tau_low)
        stress_samples = _stress_samples(samples) if suite == "stress" else samples
        cases_path = await run_suite(
            dataset=args.dataset,
            suite=suite,
            configs=configs,
            samples=stress_samples,
            resume=args.resume,
            concurrency=args.concurrency,
            limit=args.limit,
        )
        summarize_suite(cases_path, suite, args.dataset)
    return 0


def _stress_samples(samples: list[dict]) -> list[dict]:
    """压力测试只取有相关文档的样本（含干扰题的独立文档槽位）。"""

    picked = [s for s in samples if s.get("expected_docs")]
    return [dict(s, stress=True) for s in picked]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="04 阶段统一实验运行器")
    parser.add_argument("--dataset", default="eval_50", choices=["eval_50", "eval_200", "dev_20"])
    parser.add_argument("--suite", default="compare", choices=["compare", "ablation", "stress", "all"])
    parser.add_argument("--resume", action="store_true", help="断点续跑（跳过已完成用例）")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条样本（调试用）")
    parser.add_argument("--modes", default=None, help="压力测试限定模式，逗号分隔，如 E1,E5")
    parser.add_argument("--pool-docs", type=int, default=10)
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
