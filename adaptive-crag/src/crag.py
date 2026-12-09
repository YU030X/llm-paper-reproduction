"""CRAG 核心机制：检索质量评估、三态门控、Decompose-then-Recompose 与纠错动作。

与原论文的差异：
- 原论文用微调 T5-large 输出单条置信度；本实现用 Reranker 分数做工程替代；
- 三态阈值 `tau_high` / `tau_low` 在 `dev_20.jsonl` 上校准，用独立门控实现，
  从而把「重排」与「门控」解耦（对应 A2 消融）；
- `Incorrect` 的外部兜底走离线快照/禁用，绝不在实验里直接抓取公网（可复现性要求）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import median, pstdev
from typing import Literal, Sequence

from .bridge import Passage, split_sentences


class CRAGState(StrEnum):
    CORRECT = "Correct"
    AMBIGUOUS = "Ambiguous"
    INCORRECT = "Incorrect"


@dataclass(frozen=True)
class ScoreStats:
    top: float | None
    median: float
    std: float
    z_score: float
    count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "top": None if self.top is None else round(self.top, 4),
            "median": round(self.median, 4),
            "std": round(self.std, 4),
            "z_score": round(self.z_score, 3),
            "count": self.count,
        }


@dataclass
class GateDecision:
    state: CRAGState
    stats: ScoreStats
    threshold_high: float
    threshold_low: float
    reason: str = ""
    kept: list[tuple[Passage, float]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "stats": self.stats.as_dict(),
            "tau_high": self.threshold_high,
            "tau_low": self.threshold_low,
            "reason": self.reason,
            "kept": [{"passage_id": p.passage_id, "score": round(s, 4)} for p, s in self.kept],
        }


def score_stats(scores: Sequence[float]) -> ScoreStats:
    if not scores:
        return ScoreStats(top=None, median=0.0, std=0.0, z_score=0.0, count=0)
    values = sorted(float(s) for s in scores)
    top = values[-1]
    med = median(values)
    std = pstdev(values) if len(values) >= 2 else 0.0
    z = (top - med) / std if std > 1e-6 else 0.0
    return ScoreStats(top=top, median=med, std=std, z_score=z, count=len(values))


class RetrievalEvaluator:
    """基于 Reranker 分数的检索质量评估器 + 三态门控（与重排解耦）。"""

    def __init__(
        self,
        reranker,
        *,
        tau_high: float = 0.5,
        tau_low: float = 0.2,
        use_zscore: bool = True,
        z_min: float = 1.8,
    ) -> None:
        if tau_high <= tau_low:
            raise ValueError("tau_high 必须大于 tau_low")
        self.reranker = reranker
        self.tau_high = float(tau_high)
        self.tau_low = float(tau_low)
        self.use_zscore = use_zscore
        self.z_min = float(z_min)
        self.last_mode: str = "unused"

    # ------------------------------------------------------------------ #
    async def score(self, query: str, passages: Sequence[Passage]) -> list[tuple[Passage, float]]:
        """只做打分，不做门控（A2 消融复用这条路径）。"""

        if not passages:
            self.last_mode = "empty"
            return []
        documents = [p.as_prompt_block(0) for p in passages]
        ranked = await self.reranker.rerank(query, documents)
        self.last_mode = getattr(self.reranker, "last_mode", "http")
        by_index = {idx: score for idx, score in ranked}
        scored = [(passages[idx], float(by_index.get(idx, 0.0))) for idx in range(len(passages))]
        return sorted(scored, key=lambda item: item[1], reverse=True)

    def classify(self, scores: Sequence[float]) -> GateDecision:
        stats = score_stats(scores)
        if stats.top is None:
            return GateDecision(CRAGState.INCORRECT, stats, self.tau_high, self.tau_low,
                                "无检索结果")
        if stats.top >= self.tau_high:
            state, reason = CRAGState.CORRECT, f"top={stats.top:.3f} ≥ tau_high"
        elif stats.top >= self.tau_low:
            state, reason = CRAGState.AMBIGUOUS, f"tau_low ≤ top={stats.top:.3f} < tau_high"
        else:
            state, reason = CRAGState.INCORRECT, f"top={stats.top:.3f} < tau_low"
        # 次要判据：接近下界的正确态但排名区分度不足 → 降级为 Ambiguous
        if (
            state is CRAGState.CORRECT
            and self.use_zscore
            and stats.count >= 3
            and stats.z_score < self.z_min
            and stats.top < self.tau_high * 1.25
        ):
            state = CRAGState.AMBIGUOUS
            reason += f"；z={stats.z_score:.2f} < {self.z_min}（区分度不足）"
        return GateDecision(state, stats, self.tau_high, self.tau_low, reason)

    async def evaluate(
        self, query: str, passages: Sequence[Passage], *, keep_ratio: float = 0.5
    ) -> GateDecision:
        scored = await self.score(query, passages)
        decision = self.classify([score for _, score in scored])
        # Correct：既然整组检索被判可用，就保留全部过证据下限（tau_low）的切片。
        # 若再加「只留相对高分」的硬截断，多跳/多文档题会在生成前就被删掉关键证据，
        # 把 CRAG 的 Correct 退化成极端激进过滤（实测误拒率翻倍）。
        if decision.state is CRAGState.CORRECT:
            decision.kept = [item for item in scored if item[1] >= self.tau_low] or scored[:1]
        elif decision.state is CRAGState.AMBIGUOUS:
            keep_n = max(1, int(math.ceil(len(scored) * keep_ratio)))
            decision.kept = scored[:keep_n]
        else:
            decision.kept = []
        return decision


# --------------------------------------------------------------------------- #
# Decompose-then-Recompose
# --------------------------------------------------------------------------- #
@dataclass
class RefineResult:
    text: str
    kept: list[str]
    dropped: list[str]
    kept_passages: list[Passage]
    note: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "kept_sentences": len(self.kept),
            "dropped_sentences": len(self.dropped),
            "kept_passage_ids": [p.passage_id for p in self.kept_passages],
            "dropped_spans": self.dropped[:20],
            "note": self.note,
        }


_STOP_TERMS = frozenset({"the", "and", "for", "with", "that", "this", "from", "use", "used"})


class KnowledgeRefiner:
    """句子/命题级切分 → 与 query 的相关性过滤 → 按原顺序重组。

    打分取  而非加权平均：证据里的表格行与代码行常与问题
    词元零重叠但语义相关，稠密信号能救回来，而加权平均会把它们一起删掉。
    过滤门槛用「与最佳句的相对比例 + 绝对下限」，避免不同 Embedding 模型的余弦基线
    差异直接废掉阈值。
    """

    def __init__(
        self,
        embedder=None,
        *,
        threshold: float = 0.30,
        relative: float = 0.60,
        min_sentences: int = 1,
        max_chars: int = 3000,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.relative = relative
        self.min_sentences = min_sentences
        self.max_chars = max_chars

    @staticmethod
    def _lexical_score(query_terms: set[str], sentence: str) -> float:
        from .bridge import tokenize_text

        terms = set(tokenize_text(sentence))
        if not terms:
            return 0.0
        overlap = len(query_terms & terms) / max(1, len(query_terms))
        return overlap

    async def refine(
        self,
        query: str,
        passages: Sequence[Passage],
        *,
        threshold: float | None = None,
    ) -> RefineResult:
        from .bridge import tokenize_text

        limit = self.threshold if threshold is None else threshold
        query_terms = {t for t in tokenize_text(query) if t not in _STOP_TERMS} or set(tokenize_text(query))
        sentences: list[tuple[Passage, str]] = []
        for passage in passages:
            for sentence in split_sentences(passage.text):
                if len(sentence) < 4:
                    continue
                sentences.append((passage, sentence))
        if not sentences:
            return RefineResult("", [], [], list(passages), note="no_sentence")

        lexical = [self._lexical_score(query_terms, sentence) for _, sentence in sentences]
        dense: list[float] = [0.0] * len(sentences)
        note = None
        if self.embedder is not None and getattr(self.embedder.config, "embedding_configured", False):
            try:
                vectors = await self.embedder.embed([query, *[s for _, s in sentences]])
            except Exception as exc:  # noqa: BLE001 - 向量不可用时明确回退
                note = f"dense_degraded:{type(exc).__name__}"
            else:
                head = vectors[0]
                for index, vector in enumerate(vectors[1:]):
                    dense[index] = max(0.0, sum(a * b for a, b in zip(head, vector, strict=True)))
        scores = [max(lexical[i], dense[i]) for i in range(len(sentences))]
        best = max(scores) if scores else 0.0
        bar = max(self.threshold * best, min(limit, self.relative * best))

        keep_indices = [i for i, s in enumerate(scores) if s >= bar]
        if len(keep_indices) < self.min_sentences:
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            keep_indices = sorted(order[: self.min_sentences])
        kept_set = set(keep_indices)

        kept: list[str] = []
        dropped: list[str] = []
        kept_passages: list[Passage] = []
        seen = set()
        used_chars = 0
        for index, (passage, sentence) in enumerate(sentences):
            if index in kept_set:
                if used_chars + len(sentence) > self.max_chars:
                    dropped.append(sentence)
                    continue
                kept.append(sentence)
                used_chars += len(sentence)
                if passage.passage_id not in seen:
                    seen.add(passage.passage_id)
                    kept_passages.append(passage)
            else:
                dropped.append(sentence)

        blocks = []
        for passage in kept_passages:
            body = "\n".join(
                sentence for index, (p, sentence) in enumerate(sentences)
                if p.passage_id == passage.passage_id and index in kept_set
            )
            heading = " › ".join(passage.heading_path) or passage.doc_title
            blocks.append(f"[{passage.doc_id}｜{heading}]\n{body}")
        return RefineResult("\n\n".join(blocks), kept, dropped, kept_passages, note=note)


# --------------------------------------------------------------------------- #
# 纠错动作
# --------------------------------------------------------------------------- #
@dataclass
class CorrectiveOutcome:
    state: CRAGState
    passages: list[Passage]
    refined_text: str
    retrieval_calls: int
    action: str
    note: str | None = None
    second_pass_query: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "action": self.action,
            "retrieval_calls": self.retrieval_calls,
            "passage_ids": [p.passage_id for p in self.passages],
            "second_pass_query": self.second_pass_query,
            "note": self.note,
        }


def rewrite_query(question: str, *, max_terms: int = 12) -> str:
    """零成本二次改写：去疑问词、抽技术标识与实词，构造更利于召回的关键词式 query。"""

    from .bridge import tokenize_text

    drop = {"什么", "怎么", "如何", "为什么", "哪些", "请问", "一下", "可以", "是否",
            "怎样", "多少", "哪个", "那", "这", "吗", "呢"}
    terms = [t for t in tokenize_text(question) if t not in drop and len(t) > 1]
    unique = list(dict.fromkeys(terms))[:max_terms]
    return " ".join(unique) if unique else question


class CorrectivePolicy:
    """三态动作编排：Correct 直接用；Ambiguous 提炼+二次检索；Incorrect 丢弃并宽检索/拒答。"""

    def __init__(
        self,
        *,
        refiner: KnowledgeRefiner | None = None,
        max_retrieval_calls: int = 2,
        allow_external: bool = False,
        external_search=None,
    ) -> None:
        self.refiner = refiner
        self.max_retrieval_calls = max(1, max_retrieval_calls)
        self.allow_external = allow_external
        self.external_search = external_search

    async def act(
        self,
        decision: GateDecision,
        *,
        query: str,
        search,  # (query, top_k) -> SearchResult
        top_k: int,
        use_refine: bool = True,
        use_second_pass: bool = True,
    ) -> CorrectiveOutcome:
        state = decision.state
        retrieval_calls = 1

        if state is CRAGState.CORRECT:
            passages = [p for p, _ in decision.kept] or [p for p, _ in decision.kept]
            text, note = await self._maybe_refine(query, passages, use_refine)
            return CorrectiveOutcome(state, passages, text, retrieval_calls, "direct_use", note)

        if state is CRAGState.AMBIGUOUS:
            head = [p for p, _ in decision.kept]
            passages, refined, note = head, "", None
            if use_second_pass and retrieval_calls < self.max_retrieval_calls:
                second_query = rewrite_query(query)
                second = await search(second_query, top_k)
                retrieval_calls += 1
                existing = {p.passage_id for p in passages}
                merged = passages + [p for p in second.passages if p.passage_id not in existing]
                passages = merged[: max(top_k, len(passages))]
                note = f"second_pass_query={second_query!r}"
            text, refine_note = await self._maybe_refine(query, passages, use_refine)
            return CorrectiveOutcome(
                state, passages, text, retrieval_calls, "refine_plus_second_pass",
                note or refine_note, second_pass_query=rewrite_query(query),
            )

        # Incorrect：丢弃低质量结果 → 二次宽检索 / 外部兜底 / 拒答
        passages = []
        note = "丢弃全部低质量检索结果"
        if use_second_pass and retrieval_calls < self.max_retrieval_calls:
            second_query = rewrite_query(query)
            second = await search(second_query, top_k * 2)
            retrieval_calls += 1
            passages = list(second.passages)[:top_k]
            note = f"wide_second_pass_query={second_query!r} hits={len(passages)}"
        if not passages and self.allow_external and self.external_search is not None:
            external = await self.external_search(query, top_k)
            passages = list(getattr(external, "passages", external))[:top_k]
            note = "external_snapshot"
        text, refine_note = await self._maybe_refine(query, passages, use_refine and bool(passages))
        action = "wide_retrieval" if passages else "refuse"
        return CorrectiveOutcome(state, passages, text, retrieval_calls, action,
                                 note or refine_note, second_pass_query=rewrite_query(query))

    async def _maybe_refine(
        self, query: str, passages: Sequence[Passage], enabled: bool
    ) -> tuple[str, str | None]:
        if not passages:
            return "", "no_passage"
        if not enabled or self.refiner is None:
            blocks = "\n\n".join(p.as_prompt_block(i) for i, p in enumerate(passages, 1))
            return blocks, "raw_context"
        result = await self.refiner.refine(query, passages)
        return result.text, result.note


__all__ = [
    "CRAGState",
    "CorrectiveOutcome",
    "CorrectivePolicy",
    "GateDecision",
    "KnowledgeRefiner",
    "RefineResult",
    "RetrievalEvaluator",
    "ScoreStats",
    "rewrite_query",
    "score_stats",
]
