"""共享测试夹具：Mock LLM / Reranker / Embedder 与临时本地知识库。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bridge import (  # noqa: E402
    CallMeter,
    EndpointConfig,
    LocalKnowledgeBase,
    Passage,
)


class FakeLLM:
    """按 prompt 内容返回预设答案的假模型，并模拟 usage 埋点。"""

    def __init__(
        self,
        *,
        reply: str = "答案 [1]",
        judge_replies: dict[str, str] | None = None,
        meter: CallMeter | None = None,
    ) -> None:
        self.reply = reply
        self.judge_replies = judge_replies or {}
        self.calls: list[list[dict[str, str]]] = []
        self.meter = meter or CallMeter()

    async def aclose(self) -> None:
        return None

    def _pick(self, prompt: str) -> str:
        for marker, reply in self.judge_replies.items():
            if marker in prompt:
                return reply
        return self.reply

    async def chat(self, messages, *, temperature: float = 0.0, max_tokens: int = 512, **_: object):
        from src.bridge import LLMResponse

        self.calls.append(list(messages))
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        text = self._pick(prompt)
        self.meter.add(_record(prompt, text))
        return LLMResponse(
            text=text, model="fake", prompt_tokens=len(prompt), completion_tokens=len(text),
            total_tokens=len(prompt) + len(text), latency_ms=1.0, raw={},
        )

    async def chat_text(self, messages, **kwargs: object) -> str:
        response = await self.chat(messages, **kwargs)  # type: ignore[arg-type]
        return response.text

    async def chat_json(self, messages, *, retries: int = 1, **kwargs: object):
        from src.bridge import extract_json_object

        for _ in range(retries + 1):
            text = await self.chat_text(messages, **kwargs)
            parsed = extract_json_object(text)
            if parsed is not None:
                return parsed
        return None


def _record(prompt: str, completion: str):
    from src.bridge import CallRecord

    return CallRecord(
        "chat", "fake", 1.0, prompt_tokens=len(prompt),
        completion_tokens=len(completion), total_tokens=len(prompt) + len(completion),
    )


class FakeReranker:
    """按预设分数返回重排结果；`scores` 为 None 时按文档顺序递减。"""

    def __init__(self, *, scores: list[float] | None = None, fail: bool = False) -> None:
        self.scores = scores
        self.fail = fail
        self.calls = 0
        self.meter = CallMeter()
        self.last_mode = "http"

    async def aclose(self) -> None:
        return None

    async def rerank(self, query: str, documents, *, top_n: int | None = None):
        from src.bridge import LLMRequestError

        self.calls += 1
        if self.fail:
            raise LLMRequestError("重排接口返回 HTTP 500")
        if self.scores is not None:
            values = list(self.scores)[: len(documents)]
            values += [0.0] * (len(documents) - len(values))
        else:
            values = [max(0.0, 1.0 - 0.1 * index) for index in range(len(documents))]
        return sorted(
            ((index, values[index]) for index in range(len(documents))),
            key=lambda item: item[1], reverse=True,
        )


class FakeEmbedder:
    """确定性词袋向量，用于离线索引构建与检索测试。"""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.config = EndpointConfig(
            llm_base_url="http://fake", llm_api_key="", llm_model="fake",
            embedding_base_url="http://fake", embedding_api_key="", embedding_model="fake-embed",
            rerank_base_url="", rerank_api_key="", rerank_model="",
        )
        self.meter = CallMeter()

    async def aclose(self) -> None:
        return None

    def _vector(self, text: str) -> list[float]:
        from src.bridge import tokenize_text

        vector = [0.0] * self.dim
        for token in tokenize_text(text):
            vector[hash(token) % self.dim] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    async def embed(self, texts):
        return [self._vector(text) for text in texts]


CORPUS = {
    "sqlite-guide": """# SQLite concurrency

## Write transactions

WAL 允许读事务和写事务并行，但同一时刻仍只有一个 writer。给每个连接设置 busy_timeout。

## Checkpoint lag

A long-lived snapshot can prevent WAL checkpoint progress.

## Full-text ranking

bm25() assigns lower numbers to better matches. Use bm25(notes_fts, 3.0, 1.0).

## Segment A

BEGIN IMMEDIATE 在事务开头取得写权限。

## Segment B

PRAGMA wal_checkpoint(PASSIVE) 用于观察检查点进度。

## Segment C

触发器负责增量维护全文索引。

## Segment D

rebuild 用于回填历史数据。

## Segment E

journal_mode 作用于数据库文件。

## Segment F

分页需要显式的 tie breaker 保证稳定顺序。

## Segment G

reader 持有的快照会阻止日志复用。

## Segment H

MATCH 用于选择候选行。
""",
    "fastapi-sse": """# FastAPI SSE

## Blocking work

A blocking filesystem call can stall every coroutine. Wrap it with asyncio.to_thread.

## Wire format

EventSource reads text/event-stream. Every message ends with an empty line.

## Proxy buffering

Turn off proxy_buffering and set the idle timeout above the heartbeat interval.

## Cleanup

Check request.is_disconnected() and aclose the subscription in finally.

## Heartbeat

An SSE comment such as : ping keeps the stream active.

## Compose health

Use condition: service_healthy to order startup.

## Log rotation

Configure max-size and max-file on the json-file driver.
""",
    "vue-typescript": """# Vue TypeScript

## Component contracts

Use defineProps for inputs and defineEmits for events. withDefaults sets defaults.

## Type narrowing

A discriminated union with a literal status field enables narrowing.

## Stable keys

Use note.id as the v-for key instead of the array index.

## Type checking

Run vue-tsc --noEmit in CI separately from the Vite build.

## Revert

Use git revert for a change already merged into a shared branch.

## Bisect

An exit code of 125 tells git bisect to skip the current commit.

## Shallow clone

Set fetch-depth: 0 to fetch full history on a CI runner.
""",
}


@pytest.fixture()
def corpus_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    directory.mkdir()
    for doc_id, text in CORPUS.items():
        (directory / f"{doc_id}.md").write_text(text, encoding="utf-8")
    return directory


@pytest.fixture()
async def kb(corpus_dir: Path, tmp_path: Path) -> LocalKnowledgeBase:
    instance = LocalKnowledgeBase(tmp_path / "kb_index")
    await instance.build(corpus_dir, None)
    return instance


@pytest.fixture()
def sample_fact() -> dict:
    return {
        "id": "fact-001",
        "category": "fact",
        "query": "WAL 模式下同一时刻有几个 writer？",
        "expected_doc": "sqlite-guide",
        "expected_docs": ["sqlite-guide"],
        "expected_snippets": ["只有一个 writer"],
        "answer_gold": "只有一个 writer",
        "expect_refusal": False,
        "needs_retrieval": True,
    }


@pytest.fixture()
def sample_unanswerable() -> dict:
    return {
        "id": "unans-001",
        "category": "unanswerable",
        "query": "Kafka 的 compact topic tombstone 保留策略怎么写？",
        "expected_doc": None,
        "expected_docs": [],
        "expected_snippets": [],
        "answer_gold": "",
        "expect_refusal": True,
        "needs_retrieval": True,
    }


@pytest.fixture()
def passages() -> list[Passage]:
    return [
        Passage("sqlite-guide#p1", "sqlite-guide", "SQLite concurrency",
                ("SQLite concurrency", "Write transactions"),
                "WAL 允许读事务和写事务并行，但同一时刻仍只有一个 writer。", 1),
        Passage("vue-typescript#p1", "vue-typescript", "Vue TypeScript",
                ("Vue TypeScript", "Component contracts"),
                "Use defineProps for inputs and defineEmits for events.", 1),
    ]


def dump_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False)
