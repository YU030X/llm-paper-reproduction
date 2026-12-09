"""固定池压力注入器测试：10 槽位配比精确性、可复现性与干扰隔离。"""

from __future__ import annotations

import pytest

from src.fixed_pool import (
    RATIO_LEVELS,
    build_fixed_pool,
    plan_pool,
    relevant_slots_for,
)

from .conftest import corpus_dir  # noqa: F401 - 复用夹具


@pytest.mark.parametrize(
    "ratio,expected_relevant",
    [(1.0, 10), (0.8, 8), (0.6, 6), (0.4, 4), (0.2, 2), (0.0, 0)],
)
def test_relevant_slots_rounding(ratio: float, expected_relevant: int) -> None:
    assert relevant_slots_for(ratio, 10) == expected_relevant


def test_relevant_slots_never_exceeds_pool() -> None:
    assert relevant_slots_for(1.0, 10) == 10
    assert relevant_slots_for(1.5, 10) == 10
    assert relevant_slots_for(-1.0, 10) == 0


@pytest.mark.asyncio
async def test_fixed_pool_always_returns_ten_slots(kb, corpus_dir) -> None:  # noqa: ARG001
    for ratio in RATIO_LEVELS:
        pool = build_fixed_pool(
            kb, relevant_doc_ids=["sqlite-guide"], pool_docs=10, relevant_ratio=ratio, seed=0
        )
        assert len(pool.passages) == 10, f"ratio={ratio} 槽位数不是 10"
        assert len(pool.plan.passage_ids) == 10


@pytest.mark.asyncio
async def test_fixed_pool_ratio_matches_relevant_slots(kb, corpus_dir) -> None:  # noqa: ARG001
    relevant_docs = {"sqlite-guide"}
    for ratio in RATIO_LEVELS:
        pool = build_fixed_pool(
            kb, relevant_doc_ids=["sqlite-guide"], pool_docs=10, relevant_ratio=ratio, seed=0
        )
        actual_relevant = sum(1 for p in pool.passages if p.doc_id in relevant_docs)
        expected = relevant_slots_for(ratio, 10)
        # 相关切片不足时用干扰文档补位（本地语料仅 41 个切片，实际不会触发）
        assert actual_relevant == min(expected, len(kb.passages_of("sqlite-guide")))
        assert pool.plan.shortfall == 0


@pytest.mark.asyncio
async def test_fixed_pool_is_reproducible(kb) -> None:
    first = build_fixed_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.6, seed=7)
    second = build_fixed_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.6, seed=7)
    assert [p.passage_id for p in first.passages] == [p.passage_id for p in second.passages]


@pytest.mark.asyncio
async def test_fixed_pool_seed_changes_selection(kb) -> None:
    first = plan_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.4, seed=0)
    second = plan_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.4, seed=1)
    assert first.passage_ids != second.passage_ids


@pytest.mark.asyncio
async def test_fixed_pool_distractors_exclude_relevant_docs(kb) -> None:
    pool = build_fixed_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.5, seed=3)
    relevant = sum(1 for p in pool.passages if p.doc_id == "sqlite-guide")
    # 干扰切片不得由相关文档充当
    for passage in pool.passages:
        assert passage.doc_id in {"sqlite-guide", "fastapi-sse", "vue-typescript"}
    assert relevant == 5


@pytest.mark.asyncio
async def test_fixed_pool_handles_multi_doc_queries(kb) -> None:
    pool = build_fixed_pool(
        kb, relevant_doc_ids=["sqlite-guide", "fastapi-sse"], relevant_ratio=0.8, seed=0
    )
    assert len(pool.passages) == 10
    relevant_docs = {p.doc_id for p in pool.passages if p.doc_id in {"sqlite-guide", "fastapi-sse"}}
    assert relevant_docs


@pytest.mark.asyncio
async def test_fixed_pool_effective_ratio_matches_plan(kb) -> None:
    pool = build_fixed_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.4, seed=0)
    assert pool.plan.effective_ratio == pytest.approx(pool.plan.relevant_slots / 10)


def test_plan_dict_is_json_safe(kb) -> None:
    import json

    plan = plan_pool(kb, relevant_doc_ids=["sqlite-guide"], relevant_ratio=0.6, seed=0)
    payload = plan.as_dict()
    assert json.dumps(payload)
    assert payload["relevant_slots"] == 6
    assert payload["distractor_slots"] == 4
