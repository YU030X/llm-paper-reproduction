"""极轻量在线连通性验证：1 次真实 LLM 调用 + 1 次 Rerank + 1 次 Embedding。

默认跳过（不消耗额度），需要显式开启：
    $env:RUN_LIVE_API="1"; .\\.venv\\Scripts\\python.exe -m pytest tests/test_live_connectivity.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.bridge import (
    CallMeter,
    InstrumentedEmbeddingClient,
    InstrumentedLLMClient,
    InstrumentedRerankerClient,
    load_endpoint_config,
)

RUN_LIVE = os.environ.get("RUN_LIVE_API", "").strip() in {"1", "true", "yes"}

pytestmark = pytest.mark.skipif(not RUN_LIVE, reason="设置 RUN_LIVE_API=1 才会执行真实 API 调用")


@pytest.mark.asyncio
async def test_llm_endpoint_reachable_once() -> None:
    config = load_endpoint_config()
    meter = CallMeter()
    client = InstrumentedLLMClient(config, meter=meter, max_retries=0)
    try:
        response = await client.chat(
            [{"role": "user", "content": "只回复 JSON：{\"ok\": true}"}],
            temperature=0.0,
            max_tokens=32,
        )
    finally:
        await client.aclose()
    assert response.text
    assert response.prompt_tokens > 0
    assert response.completion_tokens > 0
    summary = meter.summary()
    assert summary["chat_calls"] == 1
    print(f"[live] LLM model={response.model} "
          f"tokens={response.total_tokens} latency={response.latency_ms:.0f}ms")


@pytest.mark.asyncio
async def test_embedding_endpoint_reachable_once() -> None:
    config = load_endpoint_config()
    if not config.embedding_configured:
        pytest.skip("未配置 Embedding 端点")
    meter = CallMeter()
    client = InstrumentedEmbeddingClient(config, meter=meter)
    try:
        vectors = await client.embed(["SQLite WAL 检查点"])
    finally:
        await client.aclose()
    assert len(vectors) == 1
    assert len(vectors[0]) > 100
    norm = sum(v * v for v in vectors[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6  # 归一化后用于余弦检索
    print(f"[live] Embedding model={config.embedding_model} dim={len(vectors[0])}")


@pytest.mark.asyncio
async def test_rerank_endpoint_reachable_once() -> None:
    config = load_endpoint_config()
    if not config.rerank_configured:
        pytest.skip("未配置 Rerank 端点")
    meter = CallMeter()
    client = InstrumentedRerankerClient(config, meter=meter)
    try:
        scores = await client.rerank(
            "sqlite WAL checkpoint",
            ["WAL 允许读写并行，检查点回收日志", "Vue 组件的 props 默认值"],
        )
    finally:
        await client.aclose()
    assert client.last_mode == "http"
    assert len(scores) == 2
    assert scores[0][1] > scores[1][1]
    print(f"[live] Rerank model={config.rerank_model} top_score={scores[0][1]:.4f}")


def test_env_file_is_readable() -> None:
    config = load_endpoint_config()
    described = config.describe()
    assert described["llm"]["api_key_set"]
    assert Path(str(described["env_file"])).is_file()
