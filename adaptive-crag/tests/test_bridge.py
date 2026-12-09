"""bridge 层单元测试：端点配置、Token 埋点、JSON 抽取、索引与混合检索。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.bridge import (
    CallMeter,
    EndpointConfig,
    InstrumentedLLMClient,
    InstrumentedRerankerClient,
    LocalKnowledgeBase,
    build_match_query,
    extract_json_object,
    estimate_tokens,
    load_endpoint_config,
    split_sentences,
    tokenize_text,
)

from .conftest import FakeEmbedder, FakeLLM, FakeReranker


def test_load_endpoint_config_masks_secrets(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "LLM_BASE_URL=https://api.example.com/v1\n"
        "LLM_API_KEY=secret-llm-key\n"
        "LLM_MODEL=test-model\n"
        "EMBEDDING_MODEL=emb-model\n"
        "RERANK_MODEL=rerank-model\n"
        "RETRIEVAL_TOP_K=8\n",
        encoding="utf-8",
    )
    config = load_endpoint_config(env)
    assert config.llm_base_url == "https://api.example.com/v1"
    assert config.embedding_base_url == config.llm_base_url  # 继承 LLM 端点
    assert config.embedding_api_key == "secret-llm-key"
    assert config.retrieval_top_k == 8
    described = json.dumps(config.describe(), ensure_ascii=False)
    assert "secret-llm-key" not in described
    assert described.count('"api_key_set": true') == 3


def test_load_endpoint_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_endpoint_config(tmp_path / "nope.env")


def test_estimate_tokens_counts_cjk_and_words() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("中文四个字") == 5
    assert estimate_tokens("hello world") >= 2
    # 中英混排：中文按字、英文按词（1.3 权重系数）
    mixed = estimate_tokens("检索 retrieval")
    assert 3 <= mixed <= 5
    assert mixed > estimate_tokens("检索")


def test_extract_json_object_handles_fences_and_prose() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('前缀说明\n```json\n{"b": [1, 2]}\n```\n后缀') == {"b": [1, 2]}
    assert extract_json_object('答案在 {"c": {"d": 2}} 里面') == {"c": {"d": 2}}
    assert extract_json_object("没有 JSON") is None
    assert extract_json_object("") is None


def test_split_sentences_keeps_tables_and_code() -> None:
    text = "# 标题\n第一句。第二句！\n| a | b |\n```py\nprint(1)\n```\n结尾"
    sentences = split_sentences(text)
    assert "# 标题" in sentences
    assert "第一句。" in sentences
    assert "第二句！" in sentences
    assert "| a | b |" in sentences


def test_tokenize_and_match_query_are_stable() -> None:
    tokens = tokenize_text("busy_timeout 与事件循环")
    assert tokens
    query = build_match_query("busy_timeout 事件循环")
    assert query is not None and "OR" in query


def test_meter_accumulates_usage() -> None:
    from src.bridge import CallRecord

    meter = CallMeter()
    meter.add(CallRecord(
        "chat", "m", 10.0, prompt_tokens=5, completion_tokens=3, total_tokens=8))
    summary = meter.summary()
    assert summary["chat_calls"] == 1
    assert summary["total_tokens"] == 8
    assert summary["latency_ms"] == 10.0
    meter.reset()
    assert meter.summary()["calls"] == 0


@pytest.mark.asyncio
async def test_local_kb_build_and_hybrid_search(corpus_dir: Path, tmp_path: Path) -> None:
    kb = LocalKnowledgeBase(tmp_path / "idx")
    manifest = await kb.build(corpus_dir, FakeEmbedder())
    assert manifest["passages"] > 0
    assert kb.has_dense()
    result = await kb.search("WAL writer", top_k=3, embedder=FakeEmbedder())
    assert result.passages
    assert result.mode == "hybrid"
    assert any(p.doc_id == "sqlite-guide" for p in result.passages)
    assert set(kb.doc_ids) == {"sqlite-guide", "fastapi-sse", "vue-typescript"}


@pytest.mark.asyncio
async def test_local_kb_keyword_only_without_embedder(corpus_dir: Path, tmp_path: Path) -> None:
    kb = LocalKnowledgeBase(tmp_path / "idx")
    await kb.build(corpus_dir, None)
    assert not kb.has_dense()
    result = await kb.search("checkpoint", top_k=3)
    assert result.mode == "keyword"
    assert result.dense_hits == 0


@pytest.mark.asyncio
async def test_local_kb_reuses_index_when_corpus_unchanged(corpus_dir: Path, tmp_path: Path) -> None:
    kb = LocalKnowledgeBase(tmp_path / "idx")
    first = await kb.build(corpus_dir, None)
    second = await kb.build(corpus_dir, None)
    assert first["corpus_sha256"] == second["corpus_sha256"]
    assert first["built_at"] == second["built_at"]


@pytest.mark.asyncio
async def test_local_kb_rebuilds_when_corpus_changes(corpus_dir: Path, tmp_path: Path) -> None:
    kb = LocalKnowledgeBase(tmp_path / "idx")
    await kb.build(corpus_dir, None)
    (corpus_dir / "new-doc.md").write_text("# 新文档\n\n## 小节\n内容。\n", encoding="utf-8")
    manifest = await kb.build(corpus_dir, None)
    assert "new-doc" in manifest["documents"]


@pytest.mark.asyncio
async def test_llm_client_records_usage_with_mock_transport() -> None:
    import httpx

    payload = {
        "model": "fake",
        "choices": [{"message": {"content": '{"ok": true}'}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=payload)

    config = EndpointConfig(
        llm_base_url="http://fake", llm_api_key="k", llm_model="fake",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="", rerank_api_key="", rerank_model="",
    )
    meter = CallMeter()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = InstrumentedLLMClient(config, meter=meter, client=client)
        response = await llm.chat([{"role": "user", "content": "hi"}])
    assert response.text == '{"ok": true}'
    assert response.prompt_tokens == 11
    assert response.total_tokens == 16
    summary = meter.summary()
    assert summary["chat_calls"] == 1 and summary["total_tokens"] == 16


@pytest.mark.asyncio
async def test_llm_client_estimates_usage_when_missing() -> None:
    import httpx

    payload = {"model": "fake", "choices": [{"message": {"content": "回答内容"}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    config = EndpointConfig(
        llm_base_url="http://fake", llm_api_key="", llm_model="fake",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="", rerank_api_key="", rerank_model="",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = InstrumentedLLMClient(config, client=client)
        response = await llm.chat([{"role": "user", "content": "请问"}])
    assert response.prompt_tokens > 0
    assert response.completion_tokens > 0
    assert llm.meter.records[0].usage_source == "estimated"


@pytest.mark.asyncio
async def test_reranker_http_mode_and_fallback(monkeypatch) -> None:
    config = EndpointConfig(
        llm_base_url="http://fake", llm_api_key="", llm_model="fake",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="http://fake", rerank_api_key="", rerank_model="fake-rerank",
    )
    reranker = InstrumentedRerankerClient(config)

    async def fake_http(query, documents, *, top_n=None):
        return [(0, 0.9), (1, 0.1)]

    monkeypatch.setattr(reranker, "_http_rerank", fake_http)
    result = await reranker.rerank("q", ["a", "b"])
    assert reranker.last_mode == "http"
    assert result[0] == (0, 0.9)

    async def failing_http(query, documents, *, top_n=None):
        from src.bridge import LLMRequestError

        raise LLMRequestError("boom")

    monkeypatch.setattr(reranker, "_http_rerank", failing_http)
    result = await reranker.rerank("busy_timeout writer", ["busy_timeout writer", "unrelated"])
    assert reranker.last_mode == "lexical"
    assert result[0][0] == 0
    assert reranker.meter.summary()["fallbacks"]
    await reranker.aclose()


@pytest.mark.asyncio
async def test_reranker_empty_documents() -> None:
    config = EndpointConfig(
        llm_base_url="", llm_api_key="", llm_model="",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="", rerank_api_key="", rerank_model="",
    )
    reranker = InstrumentedRerankerClient(config)
    assert await reranker.rerank("q", []) == []
    assert reranker.last_mode == "empty"
    await reranker.aclose()


def test_passage_prompt_block_includes_heading() -> None:
    from src.bridge import Passage

    passage = Passage("doc#p1", "doc", "标题", ("标题", "小节"), "正文")
    block = passage.as_prompt_block(2)
    assert block.startswith("[2] 文档: doc")
    assert "小节" in block and "正文" in block


def test_fake_llm_records_calls() -> None:
    import asyncio

    llm = FakeLLM(reply="ok")
    asyncio.get_event_loop_policy()  # 仅为确保事件循环策略可用
    assert asyncio.run(llm.chat_text([{"role": "user", "content": "hi"}])) == "ok"
    assert len(llm.calls) == 1
    assert llm.meter.summary()["chat_calls"] == 1


def test_fake_reranker_descending_scores() -> None:
    import asyncio

    fake = FakeReranker()
    result = asyncio.run(fake.rerank("q", ["a", "b", "c"]))
    assert result[0][1] > result[-1][1]
