"""Self-RAG 四类 Reflection Token 判定测试（全部离线，Mock LLM）。"""

from __future__ import annotations

import asyncio

import pytest

from src.self_rag import (
    HeuristicJudge,
    RelToken,
    RetrieveToken,
    SelfRAGJudge,
    SupToken,
    UseToken,
)

from .conftest import FakeLLM


def _judge(replies: dict[str, str], *, strict: bool = True) -> SelfRAGJudge:
    return SelfRAGJudge(FakeLLM(judge_replies=replies), strict_kb_mode=strict, retries=0)


def test_retrieve_returns_retrieve_token() -> None:
    judge = _judge({"判断回答": '{"decision": "RETRIEVE", "reason": "涉及库内事实"}'})
    result = asyncio.run(judge.retrieve("SQLite 的 WAL 机制怎么工作？", kb_topics=["sqlite-guide"]))
    assert result.token == RetrieveToken.RETRIEVE.value
    assert result.ok
    assert "库内事实" in result.reason


def test_retrieve_no_retrieve_token() -> None:
    judge = _judge({"判断回答": '{"decision": "NO_RETRIEVE", "reason": "常识问题"}'})
    result = asyncio.run(judge.retrieve("17 乘 23 等于多少？"))
    assert result.token == RetrieveToken.NO_RETRIEVE.value


def test_retrieve_fallback_is_conservative_in_strict_mode() -> None:
    judge = _judge({"判断回答": "我无法判断"})
    result = asyncio.run(judge.retrieve("随便问一句"))
    assert result.token == RetrieveToken.RETRIEVE.value
    assert result.ok is False


def test_retrieve_fallback_is_permissive_in_open_mode() -> None:
    judge = _judge({"判断回答": "not json"}, strict=False)
    result = asyncio.run(judge.retrieve("随便问一句"))
    assert result.token == RetrieveToken.NO_RETRIEVE.value
    assert result.ok is False


def test_retrieve_normalizes_lowercase_and_spaces() -> None:
    judge = _judge({"判断回答": '{"decision": "no retrieve"}'})
    result = asyncio.run(judge.retrieve("翻译一句话"))
    assert result.token == RetrieveToken.NO_RETRIEVE.value
    assert result.ok is True


def test_is_rel_relevant_and_irrelevant(passages) -> None:
    judge = _judge({"判断检索到的文档片段": '{"decision": "RELEVANT"}'})
    assert asyncio.run(judge.is_rel("WAL writer", passages[0])).token == RelToken.RELEVANT.value

    judge2 = _judge({"判断检索到的文档片段": '{"decision": "IRRELEVANT"}'})
    assert asyncio.run(judge2.is_rel("WAL writer", passages[1])).token == RelToken.IRRELEVANT.value


def test_filter_relevant_keeps_top1_when_all_irrelevant(passages) -> None:
    judge = _judge({"判断检索到的文档片段": '{"decision": "IRRELEVANT"}'})
    kept, trace = asyncio.run(judge.filter_relevant("WAL writer", passages))
    assert len(kept) == 1 and kept[0].passage_id == passages[0].passage_id
    assert any(entry.get("fallback") == "all_irrelevant_keep_top1" for entry in trace)


def test_filter_relevant_trace_records_each_decision(passages) -> None:
    judge = HeuristicJudge()
    kept, trace = asyncio.run(judge.filter_relevant("WAL", passages))
    assert len(kept) == len(passages)
    assert len(trace) == len(passages)


def test_is_sup_three_states(passages) -> None:
    for expected in (SupToken.FULLY_SUPPORTED, SupToken.PARTIALLY_SUPPORTED, SupToken.NO_SUPPORT):
        judge = _judge({"判断候选答案": f'{{"decision": "{expected.value}"}}'})
        result = asyncio.run(judge.is_sup("问题", "答案", passages))
        assert result.token == expected.value
        assert result.ok


def test_is_sup_without_evidence_is_no_support() -> None:
    judge = _judge({})
    result = asyncio.run(judge.is_sup("问题", "答案", []))
    assert result.token == SupToken.NO_SUPPORT.value


def test_is_sup_unparseable_falls_back_to_partial(passages) -> None:
    judge = _judge({"判断候选答案": "无法判断"})
    result = asyncio.run(judge.is_sup("问题", "答案", passages))
    assert result.token == SupToken.PARTIALLY_SUPPORTED.value
    assert result.ok is False


def test_is_use_score_normalized() -> None:
    judge = _judge({"评估答案": '{"score": 5, "useful": "USEFUL"}'})
    result = asyncio.run(judge.is_use("问题", "答案"))
    assert result.token == UseToken.USEFUL.value
    assert result.score == 1.0

    low = _judge({"评估答案": '{"score": 1, "useful": "NOT_USEFUL"}'})
    assert asyncio.run(low.is_use("问题", "答案")).score == 0.0


def test_is_use_missing_score_uses_default() -> None:
    judge = _judge({"评估答案": '{"useful": "USEFUL"}'})
    result = asyncio.run(judge.is_use("问题", "答案"))
    assert result.score == 0.5


def test_heuristic_judge_is_deterministic(passages) -> None:
    judge = HeuristicJudge()
    assert asyncio.run(judge.retrieve("x")).token == RetrieveToken.RETRIEVE.value
    assert asyncio.run(judge.retrieve("  ")).token == RetrieveToken.NO_RETRIEVE.value
    assert asyncio.run(judge.is_sup("q", "a", passages)).token == SupToken.FULLY_SUPPORTED.value
    assert asyncio.run(judge.is_sup("q", "a", [])).token == SupToken.NO_SUPPORT.value
    assert asyncio.run(judge.is_use("q", "a")).score == 0.75


@pytest.mark.parametrize("concurrency", [1, 4])
def test_judge_concurrency_setting(passages, concurrency: int) -> None:
    judge = SelfRAGJudge(FakeLLM(), concurrency=concurrency, retries=0)
    assert judge._semaphore._value == concurrency
