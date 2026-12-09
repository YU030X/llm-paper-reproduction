"""六维指标测试：检索质量、生成准确性、证据可靠性、拒答、开销与鲁棒性。"""

from __future__ import annotations

import math

import pytest

from src.metrics import (
    CaseResult,
    RetrievalJudgement,
    aggregate,
    answer_correct,
    citation_accuracy,
    curve_auc,
    degradation_slope,
    exact_match,
    format_markdown_table,
    heuristic_faithfulness,
    metrics_row,
    ndcg_at_k,
    normalize_answer,
    recall_at_k,
    reciprocal_rank,
    refusal_metrics,
    snippet_coverage,
    token_f1,
    token_statistics,
)


# ---------------- 生成准确性 ---------------- #
def test_normalize_answer_handles_case_punct_width() -> None:
    assert normalize_answer("Ａ, B!") == normalize_answer("a b")
    assert normalize_answer("the WAL!") == normalize_answer("wal")


def test_exact_match() -> None:
    assert exact_match("391", "391") == 1.0
    assert exact_match("391 个", "391") == 0.0
    assert exact_match("x", "") is None


def test_token_f1_partial_overlap() -> None:
    assert token_f1("只有一个 writer", "只有一个 writer") == 1.0
    score = token_f1("WAL 允许读写并行", "WAL 允许读写并行，只有一个 writer")
    assert 0 < score < 1
    assert token_f1("", "gold") == 0.0
    assert token_f1("x", "") is None


def test_answer_correct_contains_and_f1() -> None:
    assert answer_correct("结果是 391 个", "391") == 1.0
    assert answer_correct("完全不相关", "391") == 0.0
    assert answer_correct("x", "") is None


def test_snippet_coverage() -> None:
    answer = "WAL 允许读写并行，但同一时刻只有一个 writer。"
    assert snippet_coverage(answer, ["读写并行", "只有一个 writer"]) == 1.0
    assert snippet_coverage(answer, ["读写并行", "不存在的片段"]) == 0.5
    assert snippet_coverage(answer, []) is None


# ---------------- 检索质量 ---------------- #
def test_retrieval_metrics() -> None:
    flags = [False, True, False, True]
    assert recall_at_k(flags, 2) == 1.0
    assert recall_at_k(flags, 1) == 0.0
    assert reciprocal_rank(flags, 4) == pytest.approx(0.5)
    assert reciprocal_rank([False, False], 2) == 0.0


def test_ndcg_at_k_range() -> None:
    assert ndcg_at_k([True, False, False], 3) == pytest.approx(1.0)
    perfect = ndcg_at_k([True, True, True], 3, total_relevant=3)
    assert perfect == pytest.approx(1.0)
    partial = ndcg_at_k([False, True, False], 3, total_relevant=2)
    assert 0 < partial < 1
    assert ndcg_at_k([False, False], 2) == 0.0


def test_retrieval_judgement_doc_and_snippet_rules() -> None:
    judgement = RetrievalJudgement(relevant_doc_ids={"sqlite-guide"},
                                   snippets=["busy_timeout", "BEGIN IMMEDIATE"])
    assert judgement.is_relevant("sqlite-guide", "busy_timeout 与 BEGIN IMMEDIATE 都在这里")
    assert not judgement.is_relevant("sqlite-guide", "只有 busy_timeout")
    assert not judgement.is_relevant("git-ci", "busy_timeout BEGIN IMMEDIATE")


def test_retrieval_judgement_required_facts_isolated_per_doc() -> None:
    judgement = RetrievalJudgement(
        relevant_doc_ids={"a", "b"},
        required_facts=[("a", "fact-a"), ("b", "fact-b")],
        multi_doc=True,
    )
    assert judgement.is_relevant("a", "包含 fact-a")
    assert not judgement.is_relevant("a", "包含 fact-b")
    assert judgement.is_relevant("b", "包含 fact-b")


def test_retrieval_judgement_multi_doc_accepts_partial() -> None:
    judgement = RetrievalJudgement(relevant_doc_ids={"a", "b"}, snippets=["s1", "s2"],
                                   multi_doc=True)
    assert judgement.is_relevant("a", "只有 s1")


# ---------------- 证据可靠性 ---------------- #
def test_faithfulness_and_citation() -> None:
    evidence = ["busy_timeout 让锁争用有等待窗口"]
    assert heuristic_faithfulness("busy_timeout 等待", evidence) > 0.5
    assert heuristic_faithfulness("", evidence) is None
    assert heuristic_faithfulness("answer", []) is None

    texts = ["p1\nbusy_timeout 让锁争用有等待窗口"]
    assert citation_accuracy("busy_timeout 等待", ["p1"], texts) == 1.0
    assert citation_accuracy("不相干", ["p1"], texts) == 0.0
    assert citation_accuracy("答案", [], texts) is None


# ---------------- 拒答能力 ---------------- #
def _record(**kwargs) -> CaseResult:
    base = dict(sample_id="s", mode="E1", category="fact")
    base.update(kwargs)
    return CaseResult(**base)


def test_refusal_metrics() -> None:
    records = [
        _record(expect_refusal=True, refused=True, answerable=False),     # TP
        _record(expect_refusal=True, refused=False, answerable=False),    # FN
        _record(expect_refusal=False, refused=True, answerable=True),     # FP
        _record(expect_refusal=False, refused=False, answerable=True),    # TN
    ]
    metrics = refusal_metrics(records)
    assert metrics["refusal_precision"] == 0.5
    assert metrics["refusal_recall"] == 0.5
    assert metrics["answerable_false_refusal"] == 0.5


def test_refusal_metrics_all_positive() -> None:
    metrics = refusal_metrics([_record(expect_refusal=True, refused=True, answerable=False)])
    assert metrics["refusal_precision"] == 1.0
    assert metrics["refusal_recall"] == 1.0


# ---------------- 鲁棒性 ---------------- #
def test_degradation_slope_and_auc() -> None:
    ratios = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    values = [0.9, 0.85, 0.7, 0.5, 0.3, 0.1]
    slope = degradation_slope(ratios, values)
    assert slope is not None and 0.5 < slope < 1.0   # 随相关比升高而上升
    auc = curve_auc(ratios, values)
    assert auc is not None and 0 < auc < 1.0


def test_slope_handles_insufficient_data() -> None:
    assert degradation_slope([1.0], [0.5]) is None
    assert degradation_slope([1.0, 1.0], [0.5, 0.6]) is None
    assert curve_auc([1.0], [0.5]) is None
    assert degradation_slope([1.0, 0.0], [None, None]) is None


# ---------------- 汇总 ---------------- #
def test_aggregate_six_dimensions() -> None:
    records = [
        _record(sample_id="a", recall_at_k=1.0, mrr=1.0, ndcg_at_k=1.0, correct=1.0, f1=0.8,
                em=0.0, faithfulness=0.9, citation_accuracy=1.0, total_tokens=100,
                latency_total_ms=200.0, retrieval_calls=1, judge_calls=2),
        _record(sample_id="b", recall_at_k=0.0, mrr=0.0, ndcg_at_k=0.0, correct=0.0, f1=0.2,
                em=0.0, faithfulness=0.5, citation_accuracy=0.0, total_tokens=300,
                latency_total_ms=400.0, retrieval_calls=3, judge_calls=4, refused=True),
    ]
    metrics = aggregate(records)
    assert metrics.n == 2
    assert metrics.recall_at_k == 0.5
    assert metrics.mrr == 0.5
    assert metrics.accuracy == 0.5
    assert metrics.avg_total_tokens == 200.0
    assert metrics.p50_latency_ms == 300.0
    assert metrics.avg_retrieval_calls == 2.0
    assert metrics.avg_judge_calls == 3.0
    assert metrics.refusal_accuracy == 0.5


def test_aggregate_empty() -> None:
    metrics = aggregate([])
    assert metrics.n == 0
    assert metrics.accuracy is None


def test_metrics_row_and_markdown_table() -> None:
    metrics = aggregate([_record(correct=1.0, f1=0.5)])
    row = metrics_row(metrics, label="E1")
    assert row["label"] == "E1"
    assert "categories" not in row
    table = format_markdown_table([row])
    assert "| 方案 |" in table
    assert "| E1 |" in table


def test_token_statistics() -> None:
    stats = token_statistics(["中文", "hello world", ""])
    assert stats["n"] == 3
    assert stats["total"] > 0
    assert token_statistics([])["n"] == 0


def test_aggregate_ignores_nan() -> None:
    metrics = aggregate([_record(f1=float("nan"), correct=1.0),
                         _record(f1=0.5, correct=1.0)])
    assert metrics.f1 == 0.5
    assert not math.isnan(metrics.f1)
