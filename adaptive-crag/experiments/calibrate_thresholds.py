"""在 dev_20.jsonl 上校准 CRAG 三态门控阈值（tau_high / tau_low）。

校准策略（与测试集完全隔离，避免阈值泄漏）：
1. `tau_low`：取「不可回答样本最高 top 分数」与「最低的、高于它的可回答 top 分数」之间的
   分离中点；这一步只追求「有没有可用证据」的二分类可分性。
2. `tau_high`：在高于 `tau_low` 的可回答样本 top 分数上取分位数（默认 P25），
   让约 75% 的可回答问题落入 Correct，其余进入 Ambiguous 走纠错动作。

为什么不用纯网格搜索最大化 F1：本基准的开发集只有 3 条不可回答样本，全部 top<0.03，
任何 `tau_high ∈ (tau_low, 0.13)` 都能拿到相同的 F1，网格会退化到 `tau_high≈tau_low`，
使三态门控塌成二态、CRAG 机制空转。脚本会同时打印网格搜索的最优解作为对照。

用法：
    python experiments/calibrate_thresholds.py            # 校准并写 configs/thresholds.json
    python experiments/calibrate_thresholds.py --dry-run   # 只打印
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bridge import (  # noqa: E402
    InstrumentedEmbeddingClient,
    InstrumentedRerankerClient,
    LocalKnowledgeBase,
    load_endpoint_config,
)
from src.crag import CRAGState, score_stats  # noqa: E402
from src.datasets import load_dataset  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "thresholds.json"
RESULTS_DIR = PROJECT_ROOT / "results"
TAU_LOW_FLOOR = 0.05
TAU_HIGH_MIN_GAP = 0.10


@dataclass
class DevRecord:
    sample_id: str
    category: str
    query: str
    scores: list[float]
    answerable: bool

    @property
    def top(self) -> float | None:
        return score_stats(self.scores).top


async def collect(kb: LocalKnowledgeBase, samples: list[dict], endpoint, top_k: int) -> list[DevRecord]:
    reranker = InstrumentedRerankerClient(endpoint)
    embedder = InstrumentedEmbeddingClient(endpoint)
    records: list[DevRecord] = []
    try:
        for index, sample in enumerate(samples, start=1):
            query = str(sample["query"])
            result = await kb.search(query, top_k=top_k, embedder=embedder)
            passages = result.passages
            ranked = (
                await reranker.rerank(query, [p.as_prompt_block(0) for p in passages])
                if passages else []
            )
            scores = [score for _, score in ranked]
            answerable = bool(sample["expected_docs"]) and not sample["expect_refusal"]
            records.append(DevRecord(sample["id"], sample["category"], query, scores, answerable))
            top = score_stats(scores).top
            print(f"[{index}/{len(samples)}] {sample['id']:<10} top={'—' if top is None else f'{top:.3f}'} "
                  f"passages={len(passages)} answerable={answerable}")
    finally:
        await reranker.aclose()
        await embedder.aclose()
    return records


def calibrate(records: list[DevRecord], *, quantile: float) -> dict[str, object]:
    pos = sorted(r.top for r in records if r.answerable and r.top is not None)
    neg = sorted(r.top for r in records if not r.answerable and r.top is not None)

    max_neg = max(neg) if neg else 0.0
    above = [s for s in pos if s > max_neg]
    if not above:
        raise RuntimeError("开发集上无法分离可回答/不可回答样本，请检查语料或标注")
    tau_low = max(TAU_LOW_FLOOR, round((max_neg + above[0]) / 2, 4))

    high_pool = [s for s in pos if s >= tau_low]
    tau_high = float(np.quantile(high_pool, quantile))
    tau_high = round(max(tau_high, tau_low + TAU_HIGH_MIN_GAP), 4)
    tau_high = round(min(tau_high, max(high_pool)), 4)
    return {
        "tau_low": tau_low,
        "tau_high": tau_high,
        "max_unanswerable_top": round(max_neg, 4),
        "lowest_answerable_top": round(pos[0], 4),
        "lowest_answerable_top_above_negatives": round(above[0], 4),
        "answerable_tops_above_tau_low": [round(s, 4) for s in high_pool],
        "quantile": quantile,
    }


def grid_reference(records: list[DevRecord]) -> dict[str, object]:
    """纯 F1 网格搜索的最优解，仅作对照（本基准上会退化，不采用）。"""

    best = (-1.0, {})
    for tau_high in np.round(np.arange(0.20, 0.96, 0.02), 4):
        for tau_low in np.round(np.arange(0.05, 0.61, 0.02), 4):
            if tau_low >= tau_high:
                continue
            tp = fp = fn = tn = 0
            for record in records:
                covered = record.top is not None and record.top >= tau_low
                if record.answerable:
                    tp, fn = (tp + 1, fn) if covered else (tp, fn + 1)
                else:
                    fp, tn = (fp + 1, tn) if covered else (fp, tn + 1)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1_pos = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            f1_neg = tn / (tn + fp) if (tn + fp) else 0.0
            macro = (f1_pos + f1_neg) / 2
            if macro > best[0]:
                best = (macro, {"tau_high": float(tau_high), "tau_low": float(tau_low),
                                "macro_f1": round(macro, 4),
                                "f1_answerable_correct": round(f1_pos, 4),
                                "f1_unanswerable_incorrect": round(f1_neg, 4),
                                "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return best[1]


def three_state(records: list[DevRecord], tau_high: float, tau_low: float) -> dict[str, object]:
    counts = {state.value: 0 for state in CRAGState}
    per_state: dict[str, list[str]] = {state.value: [] for state in CRAGState}
    for record in records:
        top = record.top
        if top is None or top < tau_low:
            state = CRAGState.INCORRECT
        elif top >= tau_high:
            state = CRAGState.CORRECT
        else:
            state = CRAGState.AMBIGUOUS
        counts[state.value] += 1
        per_state[state.value].append(record.sample_id)
    answered = counts[CRAGState.CORRECT.value] + counts[CRAGState.AMBIGUOUS.value]
    answer_should = sum(1 for r in records if r.answerable)
    return {
        "distribution": counts,
        "members": per_state,
        "answered": answered,
        "should_answer": answer_should,
        "answer_decision_accuracy": round(
            (min(answered, answer_should)
             + (len(records) - answer_should - max(0, answered - answer_should))) / len(records), 4
        ),
    }


async def main_async(args: argparse.Namespace) -> int:
    samples, meta = load_dataset("dev_20")
    print(f"dev_20: {len(samples)} 条  corpus_sha256={meta.corpus_sha256 or '(未写入)'}")
    endpoint = load_endpoint_config()
    kb = LocalKnowledgeBase()
    records = await collect(kb, samples, endpoint, args.top_k)

    calibration = calibrate(records, quantile=args.quantile)
    tau_high = float(calibration["tau_high"])
    tau_low = float(calibration["tau_low"])
    states = three_state(records, tau_high, tau_low)
    reference = grid_reference(records)

    payload = {
        "calibrated_on": "dev_20.jsonl",
        "dev_size": len(records),
        "method": "分离中点定 tau_low + 可回答分位数定 tau_high（网格 F1 最优解仅作对照）",
        "thresholds": {"tau_high": tau_high, "tau_low": tau_low},
        "calibration": calibration,
        "dev_state_distribution": states["distribution"],
        "dev_state_members": states["members"],
        "dev_answer_decision_accuracy": states["answer_decision_accuracy"],
        "grid_search_reference": reference,
        "corpus_sha256": meta.corpus_sha256,
        "note": "开发集仅 3 条不可回答样本，纯 F1 网格会退化到 tau_high≈tau_low；"
                "因此以分位数法确定工作点。",
    }
    print(json.dumps({k: payload[k] for k in
                      ("thresholds", "dev_state_distribution", "grid_search_reference")},
                     ensure_ascii=False, indent=2))

    if args.dry_run:
        print("[dry-run] 未写入配置文件")
        return 0
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "calibration.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] 写入 {CONFIG_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在 dev_20 上校准 CRAG 三态阈值")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--quantile", type=float, default=0.25, help="tau_high 的分位数")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
