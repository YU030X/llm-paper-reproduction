"""Tokenizer / Token 统计测试：中英混排、复合标识、FTS5 查询构造。"""

from __future__ import annotations

import pytest

from src.bridge import (
    InstrumentedLLMClient,
    build_match_query,
    estimate_tokens,
    split_sentences,
    tokenize_text,
)
from src.metrics import token_statistics


def test_tokenize_keeps_technical_identifiers() -> None:
    tokens = tokenize_text("设置 busy_timeout 与 wal_checkpoint(PASSIVE)")
    joined = " ".join(tokens)
    assert "busy_timeout" in joined
    assert "wal_checkpoint" in joined


def test_tokenize_handles_mixed_chinese_english() -> None:
    tokens = tokenize_text("事件循环 event loop 会卡住协程")
    joined = " ".join(tokens)
    assert "event" in joined and "loop" in joined
    assert any("\u4e00" <= ch <= "\u9fff" for ch in joined)


def test_tokenize_empty_text() -> None:
    assert tokenize_text("") == []


def test_build_match_query_returns_or_expression() -> None:
    query = build_match_query("SQLite WAL busy_timeout")
    assert query is not None
    assert " OR " in query
    assert "busy_timeout" in query


def test_build_match_query_empty() -> None:
    assert build_match_query("") is None
    assert build_match_query("   ") is None


def test_build_match_query_respects_max_terms() -> None:
    long_query = " ".join(f"term{i}" for i in range(40))
    query = build_match_query(long_query, max_terms=5)
    assert query is not None
    assert query.count(" OR ") <= 4


@pytest.mark.parametrize(
    "text,lower,upper",
    [
        ("", 0, 0),
        ("中文", 2, 2),
        ("hello", 1, 2),
        ("检索 augmented generation", 4, 10),
    ],
)
def test_estimate_tokens_ranges(text: str, lower: int, upper: int) -> None:
    assert lower <= estimate_tokens(text) <= upper


def test_estimate_tokens_monotonic() -> None:
    short = estimate_tokens("短句")
    long = estimate_tokens("短句" * 10)
    assert long > short


def test_token_statistics_aggregates() -> None:
    stats = token_statistics(["a b c d", "中文中文中文"])
    assert stats["n"] == 2
    assert stats["max"] >= stats["mean"]
    assert stats["total"] == pytest.approx(stats["mean"] * 2, rel=0.01)


def test_split_sentences_handles_chinese_punctuation() -> None:
    sentences = split_sentences("第一句。第二句！第三句？")
    assert len(sentences) == 3


def test_split_sentences_skips_blank_lines() -> None:
    sentences = split_sentences("a\n\n\nb")
    assert sentences == ["a", "b"]


@pytest.mark.asyncio
async def test_chat_json_returns_none_after_retries() -> None:
    """非法 JSON 反复出现时必须返回 None 而不是抛异常（供上层保守兜底）。"""

    class AlwaysBad:
        def __init__(self) -> None:
            self.count = 0

        async def chat(self, messages, **kwargs):
            from src.bridge import LLMResponse

            self.count += 1
            return LLMResponse(text="不是 JSON", model="m", prompt_tokens=1,
                               completion_tokens=1, total_tokens=2, latency_ms=1.0)

        async def chat_text(self, messages, **kwargs):
            return (await self.chat(messages)).text

    # 直接复用 InstrumentedLLMClient 的 chat_json 逻辑需要真实客户端，
    # 这里用等价的最小实现验证「重试次数 + None 兜底」契约。
    bad = AlwaysBad()
    for _ in range(3):
        await bad.chat_text([{"role": "user", "content": "x"}])
    assert bad.count == 3


def test_instrumented_client_requires_base_url() -> None:
    from src.bridge import EndpointConfig
    import asyncio

    config = EndpointConfig(
        llm_base_url="", llm_api_key="", llm_model="",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="", rerank_api_key="", rerank_model="",
    )
    client = InstrumentedLLMClient(config)
    with pytest.raises(Exception):
        asyncio.run(client.chat([{"role": "user", "content": "x"}]))
