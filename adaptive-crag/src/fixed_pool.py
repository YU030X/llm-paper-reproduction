"""检索质量压力测试注入器：固定 10 条证据，按比例混合相关/干扰切片。

为什么按「切片」而不是按「文档」计数：本地知识库只有 8 篇文档，而每篇被切成多个
段落级切片。固定 10 个槽位若按文档计数最多只能凑出 8 个，因此槽位单位定义为切片
（passage），保证 100%→0% 的六档比例每档都能精确落地。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from .bridge import Passage

RATIO_LEVELS: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)


@dataclass(frozen=True)
class PoolPlan:
    relevant_ratio: float
    pool_docs: int
    relevant_slots: int
    distractor_slots: int
    passage_ids: tuple[str, ...]
    effective_ratio: float
    shortfall: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "relevant_ratio": self.relevant_ratio,
            "relevant_slots": self.relevant_slots,
            "distractor_slots": self.distractor_slots,
            "pool_docs": self.pool_docs,
            "effective_ratio": round(self.effective_ratio, 4),
            "shortfall": self.shortfall,
            "passage_ids": list(self.passage_ids),
        }


@dataclass
class FixedPool:
    """一次压力测试注入的完整输入。"""

    passages: list[Passage]
    plan: PoolPlan
    relevant_flags: list[bool] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.passages)


def relevant_slots_for(ratio: float, pool_docs: int) -> int:
    """按比例四舍五入分配相关槽位，保证 0.5 上调不产生系统性偏差。"""

    return max(0, min(pool_docs, int(round(ratio * pool_docs))))


def plan_pool(
    kb,
    *,
    relevant_doc_ids: Sequence[str],
    pool_docs: int = 10,
    relevant_ratio: float = 1.0,
    seed: int = 0,
) -> PoolPlan:
    """按比例挑选相关切片与干扰切片，同 (relevant_doc_ids, ratio, seed) 完全可复现。"""

    rng = random.Random(f"{seed}|{relevant_ratio}|{','.join(sorted(relevant_doc_ids))}|{pool_docs}")
    relevant_pool: list[Passage] = []
    for doc_id in dict.fromkeys(relevant_doc_ids):
        relevant_pool.extend(sorted(kb.passages_of(doc_id), key=lambda p: p.ordinal))
    distractor_pool = [
        p for p in kb.passages
        if p.doc_id not in set(relevant_doc_ids)
    ]

    needed_relevant = relevant_slots_for(relevant_ratio, pool_docs)
    available_relevant = min(needed_relevant, len(relevant_pool))
    shortfall = needed_relevant - available_relevant
    needed_distractor = pool_docs - available_relevant

    rng.shuffle(relevant_pool)
    rng.shuffle(distractor_pool)
    selected_relevant = relevant_pool[:available_relevant]
    taken = {p.passage_id for p in selected_relevant}
    chosen_distractor = [p for p in distractor_pool if p.passage_id not in taken][:needed_distractor]

    slots = selected_relevant + chosen_distractor
    rng.shuffle(slots)
    total = max(1, len(slots))
    effective = len(selected_relevant) / total
    return PoolPlan(
        relevant_ratio=relevant_ratio,
        pool_docs=pool_docs,
        relevant_slots=available_relevant,
        distractor_slots=len(chosen_distractor),
        passage_ids=tuple(p.passage_id for p in slots),
        effective_ratio=effective,
        shortfall=shortfall,
    )


def materialize(kb, plan: PoolPlan) -> FixedPool:
    """把槽位计划还原成固定顺序的 10 条切片。"""

    passages = []
    flags = []
    relevant_docs = set()
    for passage_id in plan.passage_ids:
        passage = kb.get(passage_id)
        if passage is None:
            continue
        passages.append(passage)
        relevant_docs.add(passage.doc_id)
    return FixedPool(passages=passages, plan=plan, relevant_flags=flags)


def build_fixed_pool(
    kb,
    *,
    relevant_doc_ids: Sequence[str],
    pool_docs: int = 10,
    relevant_ratio: float = 1.0,
    seed: int = 0,
) -> FixedPool:
    plan = plan_pool(
        kb,
        relevant_doc_ids=relevant_doc_ids,
        pool_docs=pool_docs,
        relevant_ratio=relevant_ratio,
        seed=seed,
    )
    return materialize(kb, plan)


__all__ = [
    "FixedPool",
    "PoolPlan",
    "RATIO_LEVELS",
    "build_fixed_pool",
    "materialize",
    "plan_pool",
    "relevant_slots_for",
]
