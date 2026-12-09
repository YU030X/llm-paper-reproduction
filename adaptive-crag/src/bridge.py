"""低耦合桥接层：端点配置、全指标埋点客户端与本地知识库索引。

设计边界：
- 端点配置从本仓库 `.env` 或系统环境变量内存读取，密钥绝不打印、绝不入库；
- 索引落在本仓库 `data/kb_index/`，与任何外部基线库完全隔离；
- 所有 LLM / Embedding / Rerank 调用都经过 `CallMeter`，补齐 `usage` 埋点。
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Lock

import httpx
import numpy as np

from .tokenizer import build_match_query, tokenize_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
KB_INDEX_DIR = PROJECT_ROOT / "data" / "kb_index"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*")
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")

# 允许从进程环境变量注入的端点字段（.env 缺失时的回退路径）
_ENV_KEYS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "RERANK_BASE_URL",
    "RERANK_API_KEY",
    "RERANK_MODEL",
    "RETRIEVAL_TOP_K",
    "RERANK_MIN_SCORE",
)


# --------------------------------------------------------------------------- #
# 端点配置（只读，永不打印密钥）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EndpointConfig:
    """端点配置快照（`.env` 或环境变量），密钥字段只在内存中使用。"""

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embedding_base_url: str
    embedding_api_key: str
    embedding_model: str
    rerank_base_url: str
    rerank_api_key: str
    rerank_model: str
    rerank_min_score: float = 0.35
    retrieval_top_k: int = 6
    source_env: Path | None = None

    @property
    def embedding_configured(self) -> bool:
        return bool(self.embedding_base_url and self.embedding_model)

    @property
    def rerank_configured(self) -> bool:
        return bool(self.rerank_base_url and self.rerank_model)

    def describe(self) -> dict[str, object]:
        """可安全写进日志/结果文件的描述（无任何密钥字符）。"""

        return {
            "env_file": str(self.source_env) if self.source_env else None,
            "llm": {"base_url": self.llm_base_url, "model": self.llm_model,
                    "api_key_set": bool(self.llm_api_key)},
            "embedding": {"base_url": self.embedding_base_url,
                          "model": self.embedding_model,
                          "api_key_set": bool(self.embedding_api_key),
                          "configured": self.embedding_configured},
            "rerank": {"base_url": self.rerank_base_url, "model": self.rerank_model,
                       "api_key_set": bool(self.rerank_api_key),
                       "configured": self.rerank_configured},
            "rerank_min_score": self.rerank_min_score,
            "retrieval_top_k": self.retrieval_top_k,
        }


def _env_value(raw: dict[str, str | None], key: str, default: str = "") -> str:
    value = raw.get(key)
    return value.strip() if isinstance(value, str) else default


def load_endpoint_config(env_path: Path | None = None) -> EndpointConfig:
    """从 `.env`（或系统环境变量）加载端点配置。

    未显式指定 `env_path` 时依次尝试 `<repo>/.env` 与进程环境变量；Embedding / Rerank
    缺省继承 LLM 的基址与密钥，便于只配一个兼容端点就打通全链路。
    """

    from dotenv import dotenv_values

    path = Path(env_path) if env_path is not None else DEFAULT_ENV_FILE
    if not path.is_file():
        env_raw = {key: os.environ[key] for key in _ENV_KEYS if os.environ.get(key)}
        if not env_raw:
            raise FileNotFoundError(f"未找到端点配置文件: {path}")
        raw: dict[str, str | None] = env_raw
        path = None  # type: ignore[assignment]
    else:
        raw = dotenv_values(path)
    llm_base = _env_value(raw, "LLM_BASE_URL").rstrip("/")
    llm_key = _env_value(raw, "LLM_API_KEY")
    emb_base = (_env_value(raw, "EMBEDDING_BASE_URL") or llm_base).rstrip("/")
    emb_key = _env_value(raw, "EMBEDDING_API_KEY") or llm_key
    rerank_base = (_env_value(raw, "RERANK_BASE_URL") or llm_base).rstrip("/")
    rerank_key = _env_value(raw, "RERANK_API_KEY") or llm_key
    return EndpointConfig(
        llm_base_url=llm_base,
        llm_api_key=llm_key,
        llm_model=_env_value(raw, "LLM_MODEL"),
        embedding_base_url=emb_base,
        embedding_api_key=emb_key,
        embedding_model=_env_value(raw, "EMBEDDING_MODEL"),
        rerank_base_url=rerank_base,
        rerank_api_key=rerank_key,
        rerank_model=_env_value(raw, "RERANK_MODEL"),
        rerank_min_score=float(_env_value(raw, "RERANK_MIN_SCORE", "0.35") or 0.35),
        retrieval_top_k=int(_env_value(raw, "RETRIEVAL_TOP_K", "6") or 6),
        source_env=path,
    )


# --------------------------------------------------------------------------- #
# 埋点：调用计量
# --------------------------------------------------------------------------- #
def estimate_tokens(text: str) -> int:
    """离线 token 估算：中文按字、拉丁按词，仅供缺少 usage 时兜底。"""

    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    words = len(_WORD_RE.findall(text))
    return int(round(cjk + 1.3 * words))


@dataclass
class CallRecord:
    kind: str  # chat | embed | rerank
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    ok: bool = True
    usage_source: str = "api"  # api | estimated
    fallback: str | None = None
    note: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "ok": self.ok,
            "usage_source": self.usage_source,
            "fallback": self.fallback,
            "note": self.note,
        }


class CallMeter:
    """按调用记录 Token / 延迟，供六维指标中的「系统开销」维度直接消费。"""

    def __init__(self) -> None:
        self._lock = Lock()
        self._records: list[CallRecord] = []

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def add(self, record: CallRecord) -> CallRecord:
        with self._lock:
            self._records.append(record)
        return record

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)

    def count(self, kind: str) -> int:
        return sum(1 for r in self.records if r.kind == kind)

    def summary(self) -> dict[str, object]:
        records = self.records
        return {
            "calls": len(records),
            "chat_calls": sum(1 for r in records if r.kind == "chat"),
            "embed_calls": sum(1 for r in records if r.kind == "embed"),
            "rerank_calls": sum(1 for r in records if r.kind == "rerank"),
            "prompt_tokens": sum(r.prompt_tokens for r in records),
            "completion_tokens": sum(r.completion_tokens for r in records),
            "total_tokens": sum(r.total_tokens for r in records),
            "latency_ms": round(sum(r.latency_ms for r in records), 2),
            "failed_calls": sum(1 for r in records if not r.ok),
            "fallbacks": sorted({r.fallback for r in records if r.fallback}),
        }


# --------------------------------------------------------------------------- #
# 对话客户端
# --------------------------------------------------------------------------- #
class LLMRequestError(RuntimeError):
    """上游接口失败。"""


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    raw: dict[str, object] = field(default_factory=dict)


def extract_json_object(text: str) -> dict[str, object] | None:
    """从模型输出中抽取首个括号平衡的 JSON 对象（容忍前后解释文字）。"""

    if not text:
        return None
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = stripped.find("{")
    if start >= 0:
        depth = 0
        for index in range(start, len(stripped)):
            char = stripped[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(stripped[start : index + 1])
                    break
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class InstrumentedLLMClient:
    """OpenAI 兼容 `/chat/completions` 客户端，精确捕获 usage 与延迟。"""

    def __init__(
        self,
        config: EndpointConfig,
        *,
        meter: CallMeter | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.meter = meter or CallMeter()
        self.max_retries = max_retries
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout, write=30.0, pool=15.0)
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.llm_api_key}"
        return headers

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        model: str | None = None,
        note: str | None = None,
    ) -> LLMResponse:
        target_model = (model or self.config.llm_model).strip()
        payload = {
            "model": target_model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        url = f"{self.config.llm_base_url}/chat/completions"
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = await self._client.post(url, headers=self._headers(), json=payload)
            except httpx.HTTPError as exc:
                last_error = LLMRequestError(f"对话请求失败: {exc}")
                latency = (time.perf_counter() - started) * 1000
                self.meter.add(CallRecord("chat", target_model, latency, ok=False,
                                          note=f"attempt={attempt}"))
                await asyncio.sleep(min(2.0 * (attempt + 1), 5.0))
                continue
            latency = (time.perf_counter() - started) * 1000
            if response.status_code >= 400:
                last_error = LLMRequestError(
                    f"对话接口返回 HTTP {response.status_code}: {response.text[:200]}"
                )
                self.meter.add(CallRecord("chat", target_model, latency, ok=False,
                                          note=f"attempt={attempt}"))
                if response.status_code in {408, 409, 429, 500, 502, 503, 504}:
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise last_error
            try:
                data = response.json()
                choices = data.get("choices") or []
                content = choices[0].get("message", {}).get("content")
                if not isinstance(content, str):
                    raise ValueError("响应缺少 choices[0].message.content")
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                last_error = LLMRequestError(f"对话响应格式无效: {exc}")
                self.meter.add(CallRecord("chat", target_model, latency, ok=False,
                                          note=f"attempt={attempt}"))
                continue
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            usage_source = "api"
            if not prompt_tokens and not completion_tokens:
                usage_source = "estimated"
                prompt_tokens = estimate_tokens(prompt_text)
                completion_tokens = estimate_tokens(content)
            total = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
            self.meter.add(CallRecord(
                "chat", target_model, latency, prompt_tokens, completion_tokens, total,
                usage_source=usage_source, note=note,
            ))
            return LLMResponse(
                text=content,
                model=str(data.get("model") or target_model),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total,
                latency_ms=latency,
                raw=data,
            )
        raise last_error or LLMRequestError("对话请求失败")

    async def chat_text(self, messages: Sequence[dict[str, str]], **kwargs: object) -> str:
        response = await self.chat(messages, **kwargs)  # type: ignore[arg-type]
        return response.text

    async def chat_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        retries: int = 2,
        **kwargs: object,
    ) -> dict[str, object] | None:
        """要求模型只输出 JSON；解析失败按 retries 重试，最终返回 None 交给上层兜底。"""

        for _ in range(retries + 1):
            text = await self.chat_text(messages, **kwargs)  # type: ignore[arg-type]
            parsed = extract_json_object(text)
            if parsed is not None:
                return parsed
        return None


# --------------------------------------------------------------------------- #
# Embedding / Rerank 客户端
# --------------------------------------------------------------------------- #
def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(v) / norm for v in vector]


class InstrumentedEmbeddingClient:
    """在线 Embedding（OpenAI 兼容 `/embeddings`），带批次用量与延迟埋点。"""

    def __init__(
        self,
        config: EndpointConfig,
        *,
        meter: CallMeter | None = None,
        batch_size: int = 32,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.config = config
        self.meter = meter or CallMeter()
        self.batch_size = batch_size
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout, write=30.0, pool=15.0)
        )
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = {}
        if cache_path and cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    self._cache = {k: v for k, v in payload.items() if isinstance(v, list)}
            except (json.JSONDecodeError, OSError):
                self._cache = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    def save_cache(self) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.config.embedding_api_key}"
        return headers

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.config.embedding_configured:
            raise LLMRequestError("未配置 Embedding 端点或模型名")

        vectors: dict[int, list[float]] = {}
        pending: list[tuple[int, str]] = []
        for index, text in enumerate(texts):
            cached = self._cache.get(text)
            if cached:
                vectors[index] = cached
            else:
                pending.append((index, text))

        url = f"{self.config.embedding_base_url}/embeddings"
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            payload = {"model": self.config.embedding_model, "input": [t for _, t in batch]}
            started = time.perf_counter()
            try:
                response = await self._client.post(url, headers=self._headers(), json=payload)
            except httpx.HTTPError as exc:
                self.meter.add(CallRecord("embed", self.config.embedding_model,
                                          (time.perf_counter() - started) * 1000, ok=False))
                raise LLMRequestError(f"Embedding 请求失败: {exc}") from exc
            latency = (time.perf_counter() - started) * 1000
            if response.status_code >= 400:
                self.meter.add(CallRecord("embed", self.config.embedding_model, latency, ok=False))
                raise LLMRequestError(
                    f"Embedding 接口返回 HTTP {response.status_code}: {response.text[:200]}"
                )
            try:
                data = response.json()
                items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
                if len(items) != len(batch):
                    raise ValueError("向量数量与输入不一致")
                raw_vectors = [[float(x) for x in item["embedding"]] for item in items]
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                self.meter.add(CallRecord("embed", self.config.embedding_model, latency, ok=False))
                raise LLMRequestError(f"Embedding 响应格式无效: {exc}") from exc
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            usage_source = "api"
            if not prompt_tokens:
                usage_source = "estimated"
                prompt_tokens = sum(estimate_tokens(t) for _, t in batch)
            self.meter.add(CallRecord(
                "embed", self.config.embedding_model, latency,
                prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens,
                usage_source=usage_source, note=f"n={len(batch)}",
            ))
            for (index, text), vector in zip(batch, raw_vectors, strict=True):
                normalized = l2_normalize(vector)
                vectors[index] = normalized
                self._cache[text] = normalized

        missing = [i for i in range(len(texts)) if i not in vectors]
        if missing:
            raise LLMRequestError(f"Embedding 缺失 {len(missing)} 条向量")
        return [vectors[i] for i in range(len(texts))]


class InstrumentedRerankerClient:
    """Rerank 三级回退：HTTP cross-encoder → LLM-Reranker → BM25+Cosine 明确回退。

    每次调用都记录实际使用的模式，回退原因写入日志与 `CallRecord.fallback`，绝不静默降级。
    """

    def __init__(
        self,
        config: EndpointConfig,
        *,
        meter: CallMeter | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
        allow_llm_fallback: bool = False,
        llm: InstrumentedLLMClient | None = None,
        embedder: InstrumentedEmbeddingClient | None = None,
    ) -> None:
        self.config = config
        self.meter = meter or CallMeter()
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout, write=30.0, pool=15.0)
        )
        self.allow_llm_fallback = allow_llm_fallback
        self._llm = llm
        self._embedder = embedder
        self.last_mode: str = "unused"

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.rerank_api_key:
            headers["Authorization"] = f"Bearer {self.config.rerank_api_key}"
        return headers

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents:
            self.last_mode = "empty"
            return []
        if self.config.rerank_configured:
            try:
                scores = await self._http_rerank(query, documents, top_n=top_n)
                self.last_mode = "http"
                return scores
            except LLMRequestError as exc:
                reason = f"http_rerank_failed:{type(exc).__name__}"
                self.meter.add(CallRecord("rerank", self.config.rerank_model, 0.0, ok=False,
                                          fallback=reason, note=str(exc)[:160]))
        if self.allow_llm_fallback and self._llm is not None:
            try:
                scores = await self._llm_rerank(query, documents)
                self.last_mode = "llm"
                return scores
            except LLMRequestError as exc:
                self.meter.add(CallRecord("rerank", "llm-reranker", 0.0, ok=False,
                                          fallback="llm_rerank_failed",
                                          note=str(exc)[:160]))
        scores = await self.lexical_rerank(query, documents)
        self.last_mode = "lexical"
        return scores

    async def _http_rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None
    ) -> list[tuple[int, float]]:
        payload: dict[str, object] = {
            "model": self.config.rerank_model,
            "query": query,
            "documents": list(documents),
        }
        if top_n is not None:
            payload["top_n"] = top_n
        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self.config.rerank_base_url}/rerank", headers=self._headers(), json=payload
            )
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"重排请求失败: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            raise LLMRequestError(
                f"重排接口返回 HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            data = response.json()
            items = data.get("results") if data.get("results") is not None else data.get("data")
            if not isinstance(items, list):
                raise ValueError("缺少 results 列表")
            scores = [
                (int(item["index"]), float(item.get("relevance_score", item.get("score"))))
                for item in items
            ]
            if any(not 0 <= idx < len(documents) for idx, _ in scores):
                raise ValueError("下标越界")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise LLMRequestError(f"重排响应格式无效: {exc}") from exc
        usage = (data.get("meta") or {}).get("tokens") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0) or estimate_tokens(
            query + "\n".join(documents)
        )
        self.meter.add(CallRecord(
            "rerank", self.config.rerank_model, latency,
            prompt_tokens=prompt_tokens, total_tokens=prompt_tokens,
            usage_source="api" if usage else "estimated", note=f"n={len(documents)}",
        ))
        return sorted(scores, key=lambda item: item[1], reverse=True)

    async def _llm_rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]]:
        assert self._llm is not None
        listing = "\n".join(
            f"[{index}] {doc[:500]}" for index, doc in enumerate(documents)
        )
        messages = [
            {"role": "system",
             "content": "你是检索重排器。只输出 JSON：{\"scores\":[{\"index\":0,\"score\":0.0}]}，"
                        "score 取值 0~1，越高越相关。"},
            {"role": "user", "content": f"问题：{query}\n\n候选文档：\n{listing}"},
        ]
        parsed = await self._llm.chat_json(messages, retries=1, max_tokens=1024)
        if not parsed:
            raise LLMRequestError("LLM-Reranker 未返回可解析 JSON")
        raw_scores = parsed.get("scores")
        if not isinstance(raw_scores, list):
            raise LLMRequestError("LLM-Reranker 缺少 scores 字段")
        by_index: dict[int, float] = {}
        for item in raw_scores:
            if isinstance(item, dict) and "index" in item:
                try:
                    by_index[int(item["index"])] = max(0.0, min(1.0, float(item["score"])))
                except (TypeError, ValueError):
                    continue
        if not by_index:
            raise LLMRequestError("LLM-Reranker 分数为空")
        return sorted(
            ((idx, by_index.get(idx, 0.0)) for idx in range(len(documents))),
            key=lambda item: item[1], reverse=True,
        )

    async def lexical_rerank(
        self, query: str, documents: Sequence[str]
    ) -> list[tuple[int, float]]:
        """BM25 词元覆盖 + 余弦相似度（无 Embedding 时退化为纯词元覆盖）。"""

        tokens = tokenize_text(query)
        query_terms = set(tokens)
        doc_token_sets = [set(tokenize_text(doc)) for doc in documents]
        df: dict[str, int] = {}
        for token_set in doc_token_sets:
            for term in token_set & query_terms:
                df[term] = df.get(term, 0) + 1
        total = max(1, len(documents))
        idf = {term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        coverage = []
        for token_set in doc_token_sets:
            score = sum(idf.get(term, 0.0) for term in query_terms & token_set)
            denominator = sum(idf.values()) or 1.0
            coverage.append(score / denominator)
        cosine = [0.0] * len(documents)
        if self._embedder is not None and self.config.embedding_configured:
            try:
                vectors = await self._embedder.embed([query, *documents])
                query_vector = np.asarray(vectors[0], dtype=np.float32)
                for index, vector in enumerate(vectors[1:]):
                    cosine[index] = float(np.dot(query_vector, np.asarray(vector, dtype=np.float32)))
            except LLMRequestError:
                cosine = [0.0] * len(documents)
        combined = [
            0.6 * max(0.0, coverage[i]) + 0.4 * max(0.0, cosine[i]) for i in range(len(documents))
        ]
        return sorted(enumerate(combined), key=lambda item: item[1], reverse=True)


# --------------------------------------------------------------------------- #
# 分词 / 句子切分（口径统一由 src.tokenizer 提供，建索引与查询共用）
# --------------------------------------------------------------------------- #
def split_sentences(text: str) -> list[str]:
    """中英句级切分，保留代码块行与表格行作为独立单元。"""

    sentences: list[str] = []
    for block in re.split(r"```.*?```", text, flags=re.S):
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("|") or stripped.startswith("#"):
                sentences.append(stripped)
                continue
            for match in _SENTENCE_RE.finditer(stripped):
                piece = match.group(0).strip()
                if piece:
                    sentences.append(piece)
    return sentences


# --------------------------------------------------------------------------- #
# 本地知识库（只读语料 → 本仓库独立索引）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Passage:
    """检索单元（passage）：文档切片的最小字段集。"""

    passage_id: str
    doc_id: str
    doc_title: str
    heading_path: tuple[str, ...]
    text: str
    ordinal: int = 0

    def as_prompt_block(self, index: int) -> str:
        heading = " › ".join(self.heading_path) if self.heading_path else self.doc_title
        return f"[{index}] 文档: {self.doc_id}｜{heading}\n{self.text}"


@dataclass(frozen=True)
class SearchResult:
    passages: list[Passage]
    mode: str = "hybrid"
    bm25_hits: int = 0
    dense_hits: int = 0
    latency_ms: float = 0.0
    note: str | None = None


def _markdown_passages(doc_id: str, doc_title: str, text: str, *, max_chars: int = 640) -> list[Passage]:
    """按 H2/H3 标题切段，超长段落按句子边界二次切分。"""

    passages: list[Passage] = []
    heading_path: list[str] = [doc_title]
    buffer: list[str] = []
    ordinal = 0

    def flush() -> None:
        nonlocal buffer, ordinal
        body = "\n".join(buffer).strip()
        buffer = []
        if not body:
            return
        if len(body) <= max_chars:
            chunks = [body]
        else:
            chunks, current = [], ""
            for sentence in split_sentences(body):
                if current and len(current) + len(sentence) + 1 > max_chars:
                    chunks.append(current)
                    current = sentence
                else:
                    current = f"{current} {sentence}".strip()
            if current:
                chunks.append(current)
        for chunk in chunks:
            ordinal += 1
            passages.append(Passage(
                passage_id=f"{doc_id}#p{ordinal}",
                doc_id=doc_id,
                doc_title=doc_title,
                heading_path=tuple(heading_path),
                text=chunk,
                ordinal=ordinal,
            ))

    for line in text.splitlines():
        heading = re.match(r"^(#{1,4})\s+(.*)$", line.strip())
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            flush()
            if level == 1:
                heading_path = [title]
            else:
                heading_path = heading_path[: max(1, level - 1)] + [title]
            continue
        buffer.append(line)
    flush()
    return passages


class LocalKnowledgeBase:
    """8 篇核心文档的本地索引：SQLite FTS5(BM25) + Dense Embedding 混合检索。

    索引落在 `data/kb_index/`（`kb.sqlite` + `embeddings.npz` + `manifest.json`）。
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        path TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        passage_count INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS passages (
        passage_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        doc_title TEXT NOT NULL,
        heading_path TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        tokens TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
        passage_id UNINDEXED,
        tokens,
        tokenize="unicode61 tokenchars '._-'"
    );
    CREATE INDEX IF NOT EXISTS idx_passages_doc ON passages(doc_id);
    """

    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = Path(index_dir) if index_dir else KB_INDEX_DIR
        self.db_path = self.index_dir / "kb.sqlite"
        self.embedding_path = self.index_dir / "embeddings.npz"
        self.manifest_path = self.index_dir / "manifest.json"
        self._passages: list[Passage] = []
        self._vectors: np.ndarray | None = None
        self._passage_index: dict[str, int] = {}
        self._loaded = False

    # ---- 构建 ---------------------------------------------------------- #
    @staticmethod
    def read_corpus(corpus_dir: Path) -> dict[str, str]:
        files = sorted(Path(corpus_dir).glob("*.md"))
        if not files:
            raise FileNotFoundError(f"语料目录为空: {corpus_dir}")
        return {path.stem: path.read_text(encoding="utf-8") for path in files}

    async def build(
        self,
        corpus_dir: Path,
        embedder: InstrumentedEmbeddingClient | None = None,
        *,
        force: bool = False,
    ) -> dict[str, object]:
        """构建或复用索引，返回 manifest 描述。"""

        corpus = self.read_corpus(corpus_dir)
        corpus_hash = sha256(
            "".join(f"{doc_id}:{sha256(text.encode()).hexdigest()}" for doc_id, text in corpus.items()).encode()
        ).hexdigest()
        existing = self.read_manifest()
        if (
            not force
            and existing
            and existing.get("corpus_sha256") == corpus_hash
            and self.db_path.is_file()
        ):
            self.load()
            return existing

        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript(self.SCHEMA)
            passage_rows: list[Passage] = []
            for doc_id, text in corpus.items():
                title_match = re.search(r"^#\s+(.+)$", text, re.M)
                doc_title = title_match.group(1).strip() if title_match else doc_id
                passages = _markdown_passages(doc_id, doc_title, text)
                passage_rows.extend(passages)
                conn.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                    (doc_id, doc_title, f"{doc_id}.md",
                     sha256(text.encode()).hexdigest(), len(passages)),
                )
            for passage in passage_rows:
                tokens = " ".join(tokenize_text(f"{passage.doc_title} {passage.text}"))
                conn.execute(
                    "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (passage.passage_id, passage.doc_id, passage.doc_title,
                     json.dumps(list(passage.heading_path), ensure_ascii=False),
                     passage.ordinal, passage.text, tokens),
                )
                conn.execute(
                    "INSERT INTO passages_fts (passage_id, tokens) VALUES (?, ?)",
                    (passage.passage_id, tokens),
                )
            conn.commit()

        embedding_model, dim = "", 0
        if embedder is not None and embedder.config.embedding_configured:
            vectors = await embedder.embed([f"{p.doc_title}\n{p.text}" for p in passage_rows])
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.index_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.embedding_path,
                passage_ids=np.asarray([p.passage_id for p in passage_rows]),
                matrix=(matrix / norms).astype(np.float32),
            )
            embedding_model = embedder.config.embedding_model
            dim = int(matrix.shape[1])

        manifest = {
            "corpus_dir": str(corpus_dir),
            "corpus_sha256": corpus_hash,
            "documents": {doc_id: sha256(text.encode()).hexdigest() for doc_id, text in corpus.items()},
            "passages": len(passage_rows),
            "embedding_model": embedding_model,
            "embedding_dim": dim,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._loaded = False
        self.load()
        return manifest

    def read_manifest(self) -> dict[str, object] | None:
        if not self.manifest_path.is_file():
            return None
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return payload if isinstance(payload, dict) else None

    # ---- 加载 ---------------------------------------------------------- #
    def load(self) -> LocalKnowledgeBase:
        if self._loaded:
            return self
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"未找到本地索引: {self.db_path}（先运行 experiments/build_kb_index.py）"
            )
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT passage_id, doc_id, doc_title, heading_path, ordinal, text "
                "FROM passages ORDER BY doc_id, ordinal"
            ).fetchall()
        self._passages = [
            Passage(
                passage_id=row["passage_id"],
                doc_id=row["doc_id"],
                doc_title=row["doc_title"],
                heading_path=tuple(json.loads(row["heading_path"])),
                text=row["text"],
                ordinal=int(row["ordinal"]),
            )
            for row in rows
        ]
        self._passage_index = {p.passage_id: i for i, p in enumerate(self._passages)}
        if self.embedding_path.is_file():
            with np.load(self.embedding_path) as payload:
                matrix = np.asarray(payload["matrix"], dtype=np.float32)
                ids = [str(x) for x in payload["passage_ids"]]
            if len(ids) == len(self._passages):
                self._vectors = matrix
        self._loaded = True
        return self

    # ---- 属性 ---------------------------------------------------------- #
    @property
    def passages(self) -> list[Passage]:
        self.load()
        return self._passages

    @property
    def doc_ids(self) -> list[str]:
        return sorted({p.doc_id for p in self.passages})

    def has_dense(self) -> bool:
        return self._vectors is not None

    def passages_of(self, doc_id: str) -> list[Passage]:
        return [p for p in self.passages if p.doc_id == doc_id]

    def get(self, passage_id: str) -> Passage | None:
        index = self._passage_index.get(passage_id)
        return self._passages[index] if index is not None else None

    # ---- 检索 ---------------------------------------------------------- #
    def _bm25(self, query: str, doc_ids: Sequence[str] | None, limit: int) -> list[tuple[str, float]]:
        match = build_match_query(query)
        if not match:
            return []
        sql = (
            "SELECT passages_fts.passage_id AS passage_id, -bm25(passages_fts) AS score "
            "FROM passages_fts JOIN passages AS p ON p.passage_id = passages_fts.passage_id "
            "WHERE passages_fts MATCH ?"
        )
        params: list[object] = [match]
        if doc_ids:
            sql += " AND p.doc_id IN (" + ", ".join("?" for _ in doc_ids) + ")"
            params.extend(doc_ids)
        sql += " ORDER BY bm25(passages_fts) ASC LIMIT ?"
        params.append(limit)
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [(str(row[0]), float(row[1])) for row in rows]

    async def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        doc_ids: Sequence[str] | None = None,
        embedder: InstrumentedEmbeddingClient | None = None,
        mode: str = "auto",
        rrf_k: float = 60.0,
    ) -> SearchResult:
        self.load()
        started = time.perf_counter()
        if not query.strip():
            return SearchResult([], mode="empty")

        pool: list[tuple[str, float]] = []
        if mode in {"auto", "hybrid", "keyword"}:
            pool = self._bm25(query, doc_ids, max(top_k * 4, 20))
        bm25_rank = {pid: rank for rank, (pid, _) in enumerate(pool, start=1)}

        dense_rank: dict[str, int] = {}
        note = None
        if mode in {"auto", "hybrid", "vector"} and self.has_dense() and embedder is not None:
            try:
                vector = (await embedder.embed([query]))[0]
            except LLMRequestError as exc:
                note = f"dense_degraded:{type(exc).__name__}"
            else:
                scores = self._vectors @ np.asarray(vector, dtype=np.float32)  # type: ignore[operator]
                order = np.argsort(-scores)
                allowed = set(doc_ids) if doc_ids else None
                taken = 0
                for index in order:
                    passage = self._passages[int(index)]
                    if allowed is not None and passage.doc_id not in allowed:
                        continue
                    dense_rank[passage.passage_id] = len(dense_rank) + 1
                    taken += 1
                    if taken >= max(top_k * 4, 20):
                        break

        if not bm25_rank and not dense_rank:
            return SearchResult([], mode=mode, latency_ms=(time.perf_counter() - started) * 1000,
                                note=note or "no_hit")

        fused: dict[str, float] = {}
        for pid, rank in bm25_rank.items():
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        for pid, rank in dense_rank.items():
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        passages = [self._passages[self._passage_index[pid]] for pid, _ in ordered if pid in self._passage_index]
        return SearchResult(
            passages=passages,
            mode="hybrid" if dense_rank else "keyword",
            bm25_hits=len(bm25_rank),
            dense_hits=len(dense_rank),
            latency_ms=(time.perf_counter() - started) * 1000,
            note=note,
        )


async def build_kb_index(
    *,
    corpus_dir: Path | None = None,
    index_dir: Path | None = None,
    embedder: InstrumentedEmbeddingClient | None = None,
    force: bool = False,
    config: EndpointConfig | None = None,
) -> dict[str, object]:
    """构建本地知识库索引（默认读取 `data/corpus/*.md`）。"""

    targets = Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS_DIR
    kb = LocalKnowledgeBase(index_dir)
    active_embedder = embedder
    if active_embedder is None:
        try:
            cfg = config or load_endpoint_config()
            active_embedder = InstrumentedEmbeddingClient(cfg)
        except FileNotFoundError:
            active_embedder = None
    try:
        return await kb.build(targets, active_embedder, force=force)
    finally:
        if active_embedder is not None and embedder is None:
            await active_embedder.aclose()


def iter_corpus_docs(corpus_dir: Path | None = None) -> Iterable[tuple[str, str]]:
    corpus = LocalKnowledgeBase.read_corpus(Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS_DIR)
    return corpus.items()
