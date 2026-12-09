"""CRAG 机制测试：三态门控边界、评估器分数统计、知识提炼与纠错动作。"""

from __future__ import annotations

import asyncio

import pytest

from src.bridge import Passage, SearchResult
from src.crag import (
    CRAGState,
    CorrectivePolicy,
    KnowledgeRefiner,
    RetrievalEvaluator,
    rewrite_query,
    score_stats,
)

from .conftest import FakeReranker


def _passages(n: int) -> list[Passage]:
    return [
        Passage(f"doc#p{i}", "doc", "标题", ("标题", f"小节{i}"),
                f"第 {i} 段的正文，讨论 busy_timeout 与 WAL 检查点。", i)
        for i in range(1, n + 1)
    ]


def test_score_stats_empty() -> None:
    stats = score_stats([])
    assert stats.top is None and stats.count == 0


def test_score_stats_zscore() -> None:
    stats = score_stats([0.9, 0.1, 0.1, 0.1])
    assert stats.top == 0.9
    assert stats.z_score > 0
    single = score_stats([0.5])
    assert single.std == 0.0 and single.z_score == 0.0


@pytest.mark.parametrize(
    "top,tau_high,tau_low,expected",
    [
        (0.95, 0.55, 0.08, CRAGState.CORRECT),
        (0.55, 0.55, 0.08, CRAGState.CORRECT),      # 边界含等于
        (0.54, 0.55, 0.08, CRAGState.AMBIGUOUS),
        (0.08, 0.55, 0.08, CRAGState.AMBIGUOUS),    # tau_low 边界归入 Ambiguous
        (0.07, 0.55, 0.08, CRAGState.INCORRECT),
        (0.0, 0.55, 0.08, CRAGState.INCORRECT),
    ],
)
def test_classify_boundaries(top: float, tau_high: float, tau_low: float, expected: CRAGState) -> None:
    evaluator = RetrievalEvaluator(FakeReranker(), tau_high=tau_high, tau_low=tau_low,
                                   use_zscore=False)
    decision = evaluator.classify([top, top * 0.1, 0.0])
    assert decision.state is expected


def test_classify_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError):
        RetrievalEvaluator(FakeReranker(), tau_high=0.2, tau_low=0.5)


def test_classify_no_scores_is_incorrect() -> None:
    evaluator = RetrievalEvaluator(FakeReranker(), tau_high=0.5, tau_low=0.1)
    assert evaluator.classify([]).state is CRAGState.INCORRECT


def test_zscore_downgrades_marginal_correct() -> None:
    evaluator = RetrievalEvaluator(FakeReranker(), tau_high=0.4, tau_low=0.05,
                                   use_zscore=True, z_min=1.8)
    # top 刚过 tau_high，且与其余分数几乎无区分度 → 降级为 Ambiguous
    decision = evaluator.classify([0.42, 0.41, 0.40])
    assert decision.state is CRAGState.AMBIGUOUS
    assert "区分度不足" in decision.reason


@pytest.mark.asyncio
async def test_evaluate_correct_keeps_high_band() -> None:
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.9, 0.6, 0.05, 0.02]),
                                   tau_high=0.5, tau_low=0.1, use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(4))
    assert decision.state is CRAGState.CORRECT
    assert 1 <= len(decision.kept) <= 4
    assert decision.kept[0][1] == 0.9


@pytest.mark.asyncio
async def test_evaluate_incorrect_drops_all() -> None:
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.05, 0.02]), tau_high=0.5,
                                   tau_low=0.1, use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(2))
    assert decision.state is CRAGState.INCORRECT
    assert decision.kept == []


@pytest.mark.asyncio
async def test_evaluate_ambiguous_keeps_head() -> None:
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.3, 0.25, 0.2, 0.18]),
                                   tau_high=0.5, tau_low=0.1, use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(4), keep_ratio=0.5)
    assert decision.state is CRAGState.AMBIGUOUS
    assert len(decision.kept) == 2


@pytest.mark.asyncio
async def test_score_only_path_used_by_a2_ablation() -> None:
    reranker = FakeReranker(scores=[0.1, 0.9])
    evaluator = RetrievalEvaluator(reranker, tau_high=0.5, tau_low=0.1)
    scored = await evaluator.score("q", _passages(2))
    assert scored[0][1] == 0.9  # 打分路径不做任何门控截断
    assert len(scored) == 2
    assert reranker.calls == 1


@pytest.mark.asyncio
async def test_refiner_keeps_relevant_sentences() -> None:
    refiner = KnowledgeRefiner(threshold=0.3, min_sentences=1)
    passages = [
        Passage("doc#p1", "doc", "标题", ("标题",), 
                "busy_timeout 用于锁等待。天气很好。WAL 检查点需要读者结束。", 1),
    ]
    result = await refiner.refine("busy_timeout 锁等待", passages)
    assert "busy_timeout" in result.text
    assert result.dropped
    assert result.kept


@pytest.mark.asyncio
async def test_refiner_never_returns_empty() -> None:
    refiner = KnowledgeRefiner(threshold=0.99, min_sentences=1)
    passages = [Passage("doc#p1", "doc", "标题", ("标题",), "完全不相关的内容。", 1)]
    result = await refiner.refine("busy_timeout", passages)
    assert result.text
    assert len(result.kept) == 1


@pytest.mark.asyncio
async def test_corrective_policy_correct_direct_use() -> None:
    policy = CorrectivePolicy(refiner=None, max_retrieval_calls=2)
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.9, 0.8]), tau_high=0.5, tau_low=0.1,
                                   use_zscore=False)
    passages = _passages(2)
    decision = await evaluator.evaluate("q", passages)

    async def search(query: str, top_k: int) -> SearchResult:
        raise AssertionError("Correct 态不应触发二次检索")

    outcome = await policy.act(decision, query="q", search=search, top_k=2)
    assert outcome.action == "direct_use"
    assert outcome.retrieval_calls == 1


@pytest.mark.asyncio
async def test_corrective_policy_ambiguous_triggers_second_pass() -> None:
    policy = CorrectivePolicy(refiner=None, max_retrieval_calls=2)
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.3, 0.2]), tau_high=0.5, tau_low=0.1,
                                   use_zscore=False)
    passages = _passages(2)
    decision = await evaluator.evaluate("q", passages)
    calls: list[str] = []

    async def search(query: str, top_k: int) -> SearchResult:
        calls.append(query)
        return SearchResult(passages=_passages(3))

    outcome = await policy.act(decision, query="busy_timeout 怎么设", search=search, top_k=2)
    assert outcome.action == "refine_plus_second_pass"
    assert outcome.retrieval_calls == 2
    assert calls  # 发生了二次检索
    assert outcome.second_pass_query


@pytest.mark.asyncio
async def test_corrective_policy_incorrect_wide_retrieval() -> None:
    policy = CorrectivePolicy(refiner=None, max_retrieval_calls=2)
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.02, 0.01]), tau_high=0.5, tau_low=0.1,
                                   use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(2))
    assert decision.state is CRAGState.INCORRECT

    async def search(query: str, top_k: int) -> SearchResult:
        return SearchResult(passages=_passages(1))

    outcome = await policy.act(decision, query="完全无关的问题", search=search, top_k=2)
    assert outcome.action == "wide_retrieval"
    assert outcome.passages


@pytest.mark.asyncio
async def test_corrective_policy_incorrect_refuses_without_second_pass() -> None:
    policy = CorrectivePolicy(refiner=None, max_retrieval_calls=1)
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.01]), tau_high=0.5, tau_low=0.1,
                                   use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(1))

    async def search(query: str, top_k: int) -> SearchResult:
        raise AssertionError("已达到 max_retrieval_calls，不应再次检索")

    outcome = await policy.act(decision, query="q", search=search, top_k=2)
    assert outcome.action == "refuse"
    assert outcome.passages == []


@pytest.mark.asyncio
async def test_corrective_policy_a4_disables_second_pass() -> None:
    policy = CorrectivePolicy(refiner=None, max_retrieval_calls=2)
    evaluator = RetrievalEvaluator(FakeReranker(scores=[0.3, 0.2]), tau_high=0.5, tau_low=0.1,
                                   use_zscore=False)
    decision = await evaluator.evaluate("q", _passages(2))

    async def search(query: str, top_k: int) -> SearchResult:
        raise AssertionError("A4 消融不应触发补充检索")

    outcome = await policy.act(decision, query="q", search=search, top_k=2,
                               use_second_pass=False)
    assert outcome.retrieval_calls == 1


def test_rewrite_query_strips_question_words() -> None:
    assert "如何" not in rewrite_query("如何设置 busy_timeout？")
    assert "busy_timeout" in rewrite_query("如何设置 busy_timeout？")
    assert rewrite_query("") == ""
