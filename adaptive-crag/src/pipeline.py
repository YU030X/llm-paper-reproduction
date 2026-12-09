"""统一联合 Pipeline：E0~E6 对照组 + A1~A6 消融组，全部由配置开关驱动。

设计原则：一条 `ExperimentConfig` 决定能力开关，E/A 编号只是预设；
所有分支都集中在 `Capabilities` 派生的布尔位上，避免按编号散落 if。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Literal, Sequence

from .bridge import (
    CallMeter,
    EndpointConfig,
    InstrumentedEmbeddingClient,
    InstrumentedLLMClient,
    InstrumentedRerankerClient,
    LocalKnowledgeBase,
    Passage,
    SearchResult,
    load_endpoint_config,
)
from .crag import CorrectivePolicy, KnowledgeRefiner, RetrievalEvaluator, rewrite_query
from .fixed_pool import FixedPool, build_fixed_pool
from .metrics import (
    CaseResult,
    RetrievalJudgement,
    answer_correct,
    citation_accuracy,
    exact_match,
    heuristic_faithfulness,
    ndcg_at_k,
    reciprocal_rank,
    snippet_coverage,
    token_f1,
)
from .self_rag import SelfRAGJudge, SupToken

Mode = Literal["E0", "E1", "E2", "E3", "E4", "E5", "E6"]
Ablation = Literal["none", "A1", "A2", "A3", "A4", "A5", "A6"]

MODES: tuple[str, ...] = ("E0", "E1", "E2", "E3", "E4", "E5", "E6")
ABLATIONS: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6")

REFUSAL_TEXT = "知识库中没有足够证据支持该问题的回答，因此拒绝作答。"
_REFUSAL_KEY = REFUSAL_TEXT.rstrip("。")

_GEN_SYSTEM = (
    "你是严谨的技术问答助手。只依据给出的证据作答，不要引入证据之外的事实。"
    "引用证据时用方括号编号，例如 [1][3]。若证据不足以回答，只输出："
    f"{REFUSAL_TEXT}"
)

# 无拒答能力的模式（E0~E4）不提供拒答模板，否则拒答会从 Prompt 凭空出现，
# 污染「拒答机制」这一维度的对比（E1 会比 E6 还会拒答）。
_GEN_SYSTEM_NO_REFUSAL = (
    "你是严谨的技术问答助手。只依据给出的证据作答，不要引入证据之外的事实。"
    "引用证据时用方括号编号，例如 [1][3]。证据不完整时，给出证据能支持的部分结论。"
)

_GEN_SYSTEM_NO_RETRIEVAL = (
    "你是技术问答助手。本次没有检索任何外部证据，请仅凭你自身的知识回答。"
    "若不确定，请直接说明不确定，不要编造。"
)


class PipelineConfigError(ValueError):
    """非法模式或消融组合。"""


@dataclass
class Capabilities:
    retrieval: bool = True
    rerank: bool = True
    retrieve_decision: bool = False
    isrel_filter: bool = False
    crag_gate: bool = False
    refine: bool = False
    second_pass: bool = False
    sup_check: bool = False
    use_check: bool = False
    refusal: bool = False

    def as_dict(self) -> dict[str, bool]:
        return {
            "retrieval": self.retrieval,
            "rerank": self.rerank,
            "retrieve_decision": self.retrieve_decision,
            "isrel_filter": self.isrel_filter,
            "crag_gate": self.crag_gate,
            "refine": self.refine,
            "second_pass": self.second_pass,
            "sup_check": self.sup_check,
            "use_check": self.use_check,
            "refusal": self.refusal,
        }


# 与 configs/experiments.yaml 的开关矩阵一一对应
_MODE_CAPS: dict[str, Capabilities] = {
    "E0": Capabilities(retrieval=False, rerank=False),
    "E1": Capabilities(retrieval=True, rerank=False),
    "E2": Capabilities(retrieval=True, rerank=True),
    "E3": Capabilities(retrieval=True, rerank=True, retrieve_decision=True,
                       isrel_filter=True, sup_check=True, use_check=True, refusal=True),
    "E4": Capabilities(retrieval=True, rerank=True, crag_gate=True, refine=True,
                       second_pass=True),
    "E5": Capabilities(retrieval=True, rerank=True, retrieve_decision=True,
                       isrel_filter=True, crag_gate=True, refine=True, second_pass=True,
                       sup_check=True, use_check=True, refusal=True),
    "E6": Capabilities(retrieval=True, rerank=True, retrieve_decision=True,
                       isrel_filter=True, crag_gate=True, refine=True, second_pass=True,
                       sup_check=True, use_check=True, refusal=True),
}


def resolve_capabilities(mode: str, ablation: str = "none") -> Capabilities:
    if mode not in _MODE_CAPS:
        raise PipelineConfigError(f"未知实验模式: {mode}")
    if ablation in {"none", ""}:
        return replace(_MODE_CAPS[mode])
    if ablation not in ABLATIONS:
        raise PipelineConfigError(f"未知消融编号: {ablation}")
    base_mode = "E6" if ablation == "A6" else "E5"
    if mode not in {base_mode, "E6"}:
        raise PipelineConfigError(
            f"消融 {ablation} 只允许在完整基线 {base_mode} 上执行（收到 {mode}）"
        )
    caps = replace(_MODE_CAPS[base_mode])
    if ablation == "A1":
        caps.retrieve_decision = False
    elif ablation == "A2":
        caps.crag_gate = False
        caps.refine = False
        caps.second_pass = False
    elif ablation == "A3":
        caps.refine = False
    elif ablation == "A4":
        caps.second_pass = False
    elif ablation == "A5":
        caps.sup_check = False
    elif ablation == "A6":
        caps.refusal = False
    return caps


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "E1"
    ablation: str = "none"
    top_k: int = 6
    pool_docs: int = 10
    relevant_ratio: float = 1.0
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 512
    max_retrieval_calls: int = 2
    tau_high: float = 0.5
    tau_low: float = 0.2
    strict_kb_mode: bool = True
    eval_k: int = 6
    label: str | None = None

    @property
    def capabilities(self) -> Capabilities:
        return resolve_capabilities(self.mode, self.ablation)

    def display_name(self) -> str:
        return self.label or (self.mode if self.ablation in {"none", ""} else self.ablation)

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "ablation": self.ablation,
            "top_k": self.top_k,
            "pool_docs": self.pool_docs,
            "relevant_ratio": self.relevant_ratio,
            "seed": self.seed,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_retrieval_calls": self.max_retrieval_calls,
            "tau_high": self.tau_high,
            "tau_low": self.tau_low,
            "strict_kb_mode": self.strict_kb_mode,
            "capabilities": self.capabilities.as_dict(),
        }


@dataclass
class PipelineContext:
    kb: LocalKnowledgeBase
    llm: InstrumentedLLMClient
    embedder: InstrumentedEmbeddingClient | None
    reranker: InstrumentedRerankerClient | None
    judge: object  # SelfRAGJudge | HeuristicJudge
    evaluator: RetrievalEvaluator | None
    refiner: KnowledgeRefiner | None
    policy: CorrectivePolicy | None
    meter: CallMeter
    endpoint: EndpointConfig | None = None
    kb_topics: list[str] = field(default_factory=list)

    async def aclose(self) -> None:
        for client in (self.llm, self.embedder, self.reranker):
            if client is not None:
                await client.aclose()


def build_context(
    *,
    kb: LocalKnowledgeBase,
    endpoint: EndpointConfig | None = None,
    config: ExperimentConfig | None = None,
    llm: InstrumentedLLMClient | None = None,
    embedder: InstrumentedEmbeddingClient | None = None,
    reranker: InstrumentedRerankerClient | None = None,
    judge=None,
    meter: CallMeter | None = None,
) -> PipelineContext:
    """装配全部依赖；任何一项都可被测试替身覆盖。"""

    cfg = config or ExperimentConfig()
    endpoint_cfg = endpoint
    active_meter = meter or CallMeter()
    if llm is None or embedder is None or reranker is None:
        endpoint_cfg = endpoint_cfg or load_endpoint_config()
    active_llm = llm or InstrumentedLLMClient(endpoint_cfg, meter=active_meter)  # type: ignore[arg-type]
    active_embedder = embedder
    if active_embedder is None and endpoint_cfg is not None and endpoint_cfg.embedding_configured:
        active_embedder = InstrumentedEmbeddingClient(endpoint_cfg, meter=active_meter)
    active_reranker = reranker
    if active_reranker is None and endpoint_cfg is not None and endpoint_cfg.rerank_configured:
        active_reranker = InstrumentedRerankerClient(
            endpoint_cfg, meter=active_meter, llm=active_llm, embedder=active_embedder
        )
    active_judge = judge or SelfRAGJudge(active_llm, strict_kb_mode=cfg.strict_kb_mode)
    evaluator = (
        RetrievalEvaluator(active_reranker, tau_high=cfg.tau_high, tau_low=cfg.tau_low)
        if active_reranker is not None else None
    )
    refiner = KnowledgeRefiner(active_embedder)
    policy = CorrectivePolicy(refiner=refiner, max_retrieval_calls=cfg.max_retrieval_calls)
    topics = kb.doc_ids if kb.db_path.is_file() else []
    return PipelineContext(
        kb=kb,
        llm=active_llm,
        embedder=active_embedder,
        reranker=active_reranker,
        judge=active_judge,
        evaluator=evaluator,
        refiner=refiner,
        policy=policy,
        meter=active_meter,
        endpoint=endpoint_cfg,
        kb_topics=topics,
    )


@dataclass
class _RetrievalOutcome:
    passages: list[Passage]
    context: str
    meta: dict[str, object]
    actions: list[str]
    breakdown: dict[str, float]


class Pipeline:
    """E0~E6 / A1~A6 的统一执行入口。"""

    def __init__(self, ctx: PipelineContext, config: ExperimentConfig) -> None:
        self.ctx = ctx
        self.cfg = config
        self.caps = config.capabilities

    # ------------------------------------------------------------------ #
    async def answer(self, sample: dict) -> CaseResult:
        question = str(sample.get("query") or "").strip()
        expect_refusal = bool(sample.get("expect_refusal") or sample.get("expectRefusal") or False)
        result = CaseResult(
            sample_id=str(sample.get("id") or ""),
            mode=self.cfg.mode,
            category=str(sample.get("category") or "fact"),
            ablation=self.cfg.ablation,
            relevant_ratio=self.cfg.relevant_ratio,
            seed=self.cfg.seed,
            expect_refusal=expect_refusal,
            answerable=not expect_refusal,
            gold_answer=str(sample.get("answer_gold") or sample.get("answerGold") or ""),
        )
        self.ctx.meter.reset()
        started = time.perf_counter()
        breakdown: dict[str, float] = {}
        actions: list[str] = []
        try:
            retrieval = await self._retrieve(sample, question, result, breakdown, actions)
            answer, refused, gen_meta = await self._generate(sample, question, retrieval, breakdown, actions)
            result.answer = answer
            result.refused = refused
            result.crag_state = retrieval.meta.get("crag_state")  # type: ignore[assignment]
            result.retrieve_token = retrieval.meta.get("retrieve_token")  # type: ignore[assignment]
            result.is_sup = gen_meta.get("is_sup")  # type: ignore[assignment]
            result.is_use_score = gen_meta.get("is_use_score")  # type: ignore[assignment]
            result.actions = actions
            result.trace = {**retrieval.meta, **gen_meta, "capabilities": self.caps.as_dict()}
            self._score(sample, retrieval.passages, result)
        except Exception as exc:  # noqa: BLE001 - 单条失败不能中断整轮实验
            result.error = f"{type(exc).__name__}: {exc}"
        finally:
            total_ms = (time.perf_counter() - started) * 1000
            summary = self.ctx.meter.summary()
            result.prompt_tokens = int(summary["prompt_tokens"])
            result.completion_tokens = int(summary["completion_tokens"])
            result.total_tokens = int(summary["total_tokens"])
            result.judge_calls = int(summary["chat_calls"])
            result.latency_total_ms = round(total_ms, 2)
            result.latency_breakdown_ms = {k: round(v, 2) for k, v in breakdown.items()}
            result.degraded = bool(summary["fallbacks"]) or result.error is not None
        return result

    # ------------------------------------------------------------------ #
    async def _retrieve(
        self,
        sample: dict,
        question: str,
        result: CaseResult,
        breakdown: dict[str, float],
        actions: list[str],
    ) -> _RetrievalOutcome:
        meta: dict[str, object] = {}
        if not self.caps.retrieval:
            result.retrieval_skipped = True
            actions.append("no_retrieval(E0)")
            return _RetrievalOutcome([], "", meta, actions, breakdown)

        # 1. Retrieve 反思判定
        if self.caps.retrieve_decision:
            started = time.perf_counter()
            judgement = await self.ctx.judge.retrieve(  # type: ignore[attr-defined]
                question, kb_topics=self.ctx.kb_topics
            )
            breakdown["judge_retrieve"] = (time.perf_counter() - started) * 1000
            meta["retrieve_token"] = judgement.token
            meta["retrieve_reason"] = judgement.reason
            if not judgement.ok:
                result.degraded = True
            if judgement.token == "NO_RETRIEVE":
                result.retrieval_skipped = True
                actions.append("retrieve_skip")
                return _RetrievalOutcome([], "", meta, actions, breakdown)

        # 2. 固定池（压力测试）或常规混合检索
        started = time.perf_counter()
        fixed_pool = self._maybe_fixed_pool(sample)
        pool_scope = None
        if fixed_pool is not None:
            passages = list(fixed_pool.passages)
            pool_scope = {p.doc_id for p in passages}
            meta["pool_plan"] = fixed_pool.plan.as_dict()
            meta["search_mode"] = "fixed_pool"
        else:
            search = await self._search(question, self.cfg.top_k)
            passages = list(search.passages)
            meta["search_mode"] = search.mode
            meta["search_note"] = search.note
        breakdown["retrieve"] = (time.perf_counter() - started) * 1000
        result.retrieval_calls = 1
        actions.append(f"retrieve:{len(passages)}")

        # 3. 重排 / 三态门控（与重排解耦）
        context = ""
        evaluator = self.ctx.evaluator
        if passages and self.caps.rerank and evaluator is not None:
            started = time.perf_counter()
            if self.caps.crag_gate and self.ctx.policy is not None:
                decision = await evaluator.evaluate(question, passages)
                meta["crag_state"] = decision.state.value
                meta["gate"] = decision.as_dict()
                result.rerank_top_score = decision.stats.top
                # 压力测试下二次检索必须限定在同一批注入文档内，否则 Incorrect 的
                # 「宽检索」会绕回整个知识库，把人为注入的低质量输入重新变好。
                async def scoped_search(query: str, top_k: int) -> SearchResult:
                    return await self._search(query, top_k, scope_docs=pool_scope)

                outcome = await self.ctx.policy.act(
                    decision,
                    query=question,
                    search=scoped_search,
                    top_k=self.cfg.top_k,
                    use_refine=self.caps.refine,
                    use_second_pass=self.caps.second_pass,
                )
                result.retrieval_calls += max(0, outcome.retrieval_calls - 1)
                meta["action"] = outcome.action
                meta["second_pass_query"] = outcome.second_pass_query
                context = outcome.refined_text
                passages = list(outcome.passages) if outcome.action != "refuse" else []
                actions.append(f"gate:{decision.state.value}->{outcome.action}")
            else:
                scored = await evaluator.score(question, passages)
                # 无门控：仅做固定阈值截断（E2 语义）
                kept = [p for p, score in scored if score >= self.cfg.tau_low] or [scored[0][0]]
                top_score = scored[0][1] if scored else None
                meta["rerank_kept"] = len(kept)
                meta["rerank_top_score"] = top_score
                meta["crag_state"] = None
                result.rerank_top_score = top_score
                passages = kept[: self.cfg.top_k]
                actions.append(f"rerank_threshold_keep:{len(passages)}")
            breakdown["rerank"] = (time.perf_counter() - started) * 1000

        # 4. IsRel 逐篇相关性过滤
        if passages and self.caps.isrel_filter:
            started = time.perf_counter()
            kept, trace = await self.ctx.judge.filter_relevant(question, passages)  # type: ignore[attr-defined]
            breakdown["judge_isrel"] = (time.perf_counter() - started) * 1000
            meta["isrel"] = trace
            actions.append(f"isrel:{len(passages)}->{len(kept)}")
            passages = kept

        if not context and passages:
            context = "\n\n".join(p.as_prompt_block(i) for i, p in enumerate(passages, 1))
        return _RetrievalOutcome(passages, context, meta, actions, breakdown)

    def _maybe_fixed_pool(self, sample: dict) -> FixedPool | None:
        relevant_docs = _relevant_docs(sample)
        if not relevant_docs:
            return None
        stress = bool(sample.get("stress")) or self.cfg.relevant_ratio < 1.0
        if not stress:
            return None
        return build_fixed_pool(
            self.ctx.kb,
            relevant_doc_ids=relevant_docs,
            pool_docs=self.cfg.pool_docs,
            relevant_ratio=self.cfg.relevant_ratio,
            seed=self.cfg.seed,
        )

    async def _search(
        self, query: str, top_k: int, *, scope_docs: set[str] | None = None
    ) -> SearchResult:
        mode = "auto" if self.caps.rerank or self.ctx.embedder is not None else "keyword"
        return await self.ctx.kb.search(
            query,
            top_k=top_k,
            doc_ids=sorted(scope_docs) if scope_docs else None,
            embedder=self.ctx.embedder,
            mode=mode,
        )

    # ------------------------------------------------------------------ #
    async def _generate(
        self,
        sample: dict,
        question: str,
        retrieval: _RetrievalOutcome,
        breakdown: dict[str, float],
        actions: list[str],
    ) -> tuple[str, bool, dict[str, object]]:
        meta: dict[str, object] = {}
        if not self.caps.retrieval:
            system = _GEN_SYSTEM_NO_RETRIEVAL
            user = question
        else:
            system = _GEN_SYSTEM if self.caps.refusal else _GEN_SYSTEM_NO_REFUSAL
            user = (
                f"问题：{question}\n\n证据：\n{retrieval.context}"
                if retrieval.context
                else f"问题：{question}\n\n证据：（无可用证据）"
            )
        started = time.perf_counter()
        answer = await self.ctx.llm.chat_text(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            note="generate",
        )
        breakdown["generate"] = (time.perf_counter() - started) * 1000
        actions.append("generate")
        refused = _REFUSAL_KEY in answer

        if self.caps.sup_check and answer.strip() and not refused:
            started = time.perf_counter()
            judgement = await self.ctx.judge.is_sup(question, answer, retrieval.passages)  # type: ignore[attr-defined]
            breakdown["judge_issup"] = (time.perf_counter() - started) * 1000
            meta["is_sup"] = judgement.token
            meta["is_sup_reason"] = judgement.reason
            actions.append(f"issup:{judgement.token}")
            if judgement.token == SupToken.NO_SUPPORT.value and self.caps.refusal:
                refused = True
                actions.append("refuse_by_issup")

        if self.caps.use_check and not refused:
            started = time.perf_counter()
            use = await self.ctx.judge.is_use(question, answer)  # type: ignore[attr-defined]
            breakdown["judge_isuse"] = (time.perf_counter() - started) * 1000
            meta["is_use"] = use.token
            meta["is_use_score"] = use.score
            actions.append(f"isuse:{use.token}")

        if self.caps.refusal and self.cfg.mode == "E6" and not refused:
            gate_state = str(retrieval.meta.get("crag_state") or "")
            if not retrieval.passages:
                refused = True
                actions.append("refuse_by_e6_no_evidence")
            elif gate_state == "Incorrect":
                # E6 相对 E5 的额外收紧：检索质量评估器判为 Incorrect 时，即使二次宽检索
                # 凑出若干切片也按高可靠拒答处理（CRAG 对 Incorrect 的可选动作之一），
                # 而不是把低置信证据直接喂给生成器。
                refused = True
                actions.append("refuse_by_e6_low_confidence")

        if refused:
            answer = REFUSAL_TEXT
        _ = sample
        return answer, refused, meta

    # ------------------------------------------------------------------ #
    def _score(self, sample: dict, passages: Sequence[Passage], result: CaseResult) -> None:
        relevant_docs = set(_relevant_docs(sample))
        snippets = list(sample.get("expected_snippets") or sample.get("expectedSnippets") or [])
        raw_facts = sample.get("required_facts") or []
        required_facts = [
            (str(item.get("doc") or ""), str(item.get("snippet") or ""))
            for item in raw_facts if isinstance(item, dict)
        ]
        multi_doc = len(relevant_docs) > 1 or sample.get("category") in {"multi_doc", "multi-doc"}
        judgement = RetrievalJudgement(
            relevant_doc_ids=relevant_docs,
            snippets=snippets,
            multi_doc=multi_doc,
            required_facts=required_facts,
        )

        flags = [judgement.is_relevant(p.doc_id, p.text) for p in passages]
        result.retrieved_doc_ids = list(dict.fromkeys(p.doc_id for p in passages))
        result.retrieved_passage_ids = [p.passage_id for p in passages]
        if relevant_docs:
            k = self.cfg.eval_k
            result.recall_at_k = 1.0 if any(flags[:k]) else 0.0
            result.mrr = round(reciprocal_rank(flags, k), 4)
            result.ndcg_at_k = round(ndcg_at_k(flags, k), 4)
            result.doc_coverage = round(
                len(set(result.retrieved_doc_ids) & relevant_docs) / len(relevant_docs), 4
            )

        gold = result.gold_answer
        if gold:
            if result.refused:
                result.em, result.f1 = 0.0, 0.0
            else:
                result.em = exact_match(result.answer, gold)
                result.f1 = token_f1(result.answer, gold)
        if result.refused:
            result.snippet_coverage = 0.0 if snippets or required_facts else None
            result.correct = 0.0 if (snippets or required_facts or gold) else None
        else:
            # 答案正确率以「必备事实片段覆盖率」为主判据：生成式答案与短语 gold 的
            # EM/F1 差异过大，会掩盖机制间的真实差异（EM/F1 仍单独报告）。
            required_snippets = snippets or [
                snippet for doc, snippet in required_facts if doc in relevant_docs
            ]
            if required_snippets:
                result.snippet_coverage = snippet_coverage(result.answer, required_snippets)
                result.correct = 1.0 if (result.snippet_coverage or 0.0) >= 0.6 else 0.0
            elif gold:
                result.correct = answer_correct(result.answer, gold)

        evidence_texts = [f"{p.passage_id}\n{p.text}" for p in passages]
        result.faithfulness = heuristic_faithfulness(result.answer, [p.text for p in passages])
        cited = _extract_citation_ids(result.answer, passages)
        result.citation_accuracy = citation_accuracy(result.answer, cited, evidence_texts)


def _extract_citation_ids(answer: str, passages: Sequence[Passage]) -> list[str]:
    ids: list[str] = []
    for match in re.finditer(r"\[(\d+)\]", answer or ""):
        index = int(match.group(1)) - 1
        if 0 <= index < len(passages):
            ids.append(passages[index].passage_id)
    return list(dict.fromkeys(ids))


def _relevant_docs(sample: dict) -> list[str]:
    raw = sample.get("expected_docs") or sample.get("expectedDocs")
    if isinstance(raw, list) and raw:
        return [str(x) for x in raw]
    single = sample.get("expected_doc") or sample.get("expectedDoc")
    return [str(single)] if single else []


def build_pipeline_configs(suite: str) -> list[ExperimentConfig]:
    """实验套件预设：compare / ablation / stress。"""

    if suite == "compare":
        return [ExperimentConfig(mode=mode) for mode in MODES]
    if suite == "ablation":
        return [ExperimentConfig(mode="E6", ablation=ablation) for ablation in ABLATIONS]
    if suite == "stress":
        from .fixed_pool import RATIO_LEVELS

        configs: list[ExperimentConfig] = []
        for mode in ("E1", "E3", "E4", "E5", "E6"):
            for ratio in RATIO_LEVELS:
                configs.append(ExperimentConfig(
                    mode=mode, relevant_ratio=ratio, label=f"{mode}@{int(round(ratio * 100))}%"
                ))
        return configs
    raise PipelineConfigError(f"未知实验套件: {suite}")


__all__ = [
    "ABLATIONS",
    "Ablation",
    "Capabilities",
    "ExperimentConfig",
    "MODES",
    "Mode",
    "Pipeline",
    "PipelineConfigError",
    "PipelineContext",
    "REFUSAL_TEXT",
    "build_context",
    "build_pipeline_configs",
    "resolve_capabilities",
    "rewrite_query",
]
