"""Pipeline 路由测试：E0~E6 与 A1~A6 的能力开关、执行分支与压力池注入。"""

from __future__ import annotations

import asyncio

import pytest

from src.bridge import CallMeter, InstrumentedRerankerClient
from src.pipeline import (
    ABLATIONS,
    MODES,
    REFUSAL_TEXT,
    ExperimentConfig,
    Pipeline,
    PipelineConfigError,
    PipelineContext,
    build_context,
    build_pipeline_configs,
    resolve_capabilities,
)
from src.self_rag import HeuristicJudge

from .conftest import FakeEmbedder, FakeLLM, FakeReranker


def _ctx(kb, *, judge=None, reranker=None, embedder=None, llm=None) -> PipelineContext:
    meter = CallMeter()
    fake_llm = llm or FakeLLM(reply="WAL 允许读写并行，但同一时刻只有一个 writer [1]。", meter=meter)
    return PipelineContext(
        kb=kb,
        llm=fake_llm,
        embedder=embedder,
        reranker=reranker or FakeReranker(),
        judge=judge or HeuristicJudge(),
        evaluator=__import__("src.crag", fromlist=["RetrievalEvaluator"]).RetrievalEvaluator(
            reranker or FakeReranker(), tau_high=0.5, tau_low=0.1, use_zscore=False
        ),
        refiner=__import__("src.crag", fromlist=["KnowledgeRefiner"]).KnowledgeRefiner(threshold=0.2),
        policy=__import__("src.crag", fromlist=["CorrectivePolicy"]).CorrectivePolicy(
            refiner=None, max_retrieval_calls=2
        ),
        meter=meter,
    )


# ---------------- 能力开关矩阵 ---------------- #
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_resolves(mode: str) -> None:
    caps = resolve_capabilities(mode)
    assert isinstance(caps.as_dict(), dict)


def test_mode_capability_matrix() -> None:
    assert not resolve_capabilities("E0").retrieval
    assert resolve_capabilities("E1").retrieval and not resolve_capabilities("E1").rerank
    assert resolve_capabilities("E2").rerank and not resolve_capabilities("E2").crag_gate
    e3 = resolve_capabilities("E3")
    assert e3.retrieve_decision and e3.isrel_filter and e3.sup_check and e3.use_check
    assert not e3.crag_gate
    e4 = resolve_capabilities("E4")
    assert e4.crag_gate and e4.refine and e4.second_pass and not e4.retrieve_decision
    e5 = resolve_capabilities("E5")
    assert e5.crag_gate and e5.retrieve_decision and e5.sup_check
    assert resolve_capabilities("E6").refusal


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_every_ablation_resolves(ablation: str) -> None:
    caps = resolve_capabilities("E6", ablation)
    assert caps.as_dict()


def test_ablation_a1_removes_retrieve_decision() -> None:
    assert not resolve_capabilities("E5", "A1").retrieve_decision
    assert resolve_capabilities("E5", "A1").crag_gate  # 其余能力保留


def test_ablation_a2_removes_gate_keeps_rerank() -> None:
    caps = resolve_capabilities("E5", "A2")
    assert not caps.crag_gate and not caps.refine and not caps.second_pass
    assert caps.rerank  # 重排保留，这是 A2 的关键语义
    assert caps.retrieve_decision and caps.isrel_filter


def test_ablation_a3_only_removes_refine() -> None:
    caps = resolve_capabilities("E5", "A3")
    assert not caps.refine and caps.crag_gate and caps.second_pass


def test_ablation_a4_only_removes_second_pass() -> None:
    caps = resolve_capabilities("E5", "A4")
    assert not caps.second_pass and caps.crag_gate and caps.refine


def test_ablation_a5_removes_sup_check() -> None:
    assert not resolve_capabilities("E5", "A5").sup_check


def test_ablation_a6_removes_refusal() -> None:
    assert not resolve_capabilities("E6", "A6").refusal


def test_ablation_requires_full_baseline() -> None:
    with pytest.raises(PipelineConfigError):
        resolve_capabilities("E1", "A1")
    with pytest.raises(PipelineConfigError):
        resolve_capabilities("E2", "A3")


def test_unknown_mode_and_ablation_raise() -> None:
    with pytest.raises(PipelineConfigError):
        resolve_capabilities("E9")
    with pytest.raises(PipelineConfigError):
        resolve_capabilities("E5", "A9")


def test_experiment_config_serialization() -> None:
    cfg = ExperimentConfig(mode="E5", ablation="A2")
    payload = cfg.as_dict()
    assert payload["mode"] == "E5"
    assert payload["capabilities"]["crag_gate"] is False
    assert cfg.display_name() == "A2"


# ---------------- 套件预设 ---------------- #
def test_suite_presets() -> None:
    assert [c.mode for c in build_pipeline_configs("compare")] == list(MODES)
    ablations = build_pipeline_configs("ablation")
    assert [c.ablation for c in ablations] == list(ABLATIONS)
    stress = build_pipeline_configs("stress")
    assert len(stress) == 5 * 6  # 5 个模式 × 6 档比例
    assert {c.relevant_ratio for c in stress} == {1.0, 0.8, 0.6, 0.4, 0.2, 0.0}
    with pytest.raises(PipelineConfigError):
        build_pipeline_configs("unknown")


# ---------------- 执行分支 ---------------- #
@pytest.mark.asyncio
async def test_e0_skips_retrieval(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E0")).answer(sample_fact)
    assert result.retrieval_skipped
    assert result.retrieval_calls == 0
    assert "no_retrieval(E0)" in result.actions
    # E0 没有检索，召回指标应记为 0 而不是 None（None 表示「未标注相关性」）
    assert result.recall_at_k == 0.0


@pytest.mark.asyncio
async def test_e1_uses_plain_retrieval(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E1")).answer(sample_fact)
    assert not result.retrieval_skipped
    assert result.retrieval_calls == 1
    assert result.crag_state is None
    assert "generate" in result.actions


@pytest.mark.asyncio
async def test_e2_reranks_without_gate(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E2")).answer(sample_fact)
    assert result.crag_state is None
    assert any(action.startswith("rerank_threshold_keep") for action in result.actions)


@pytest.mark.asyncio
async def test_e4_enters_crag_gate(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E4")).answer(sample_fact)
    assert result.crag_state in {"Correct", "Ambiguous", "Incorrect"}
    assert any(action.startswith("gate:") for action in result.actions)


@pytest.mark.asyncio
async def test_e3_skips_retrieval_when_judge_says_no(kb, sample_fact) -> None:
    class NoRetrieveJudge(HeuristicJudge):
        async def retrieve(self, question: str, **_: object):
            from src.self_rag import Judgement, RetrieveToken

            return Judgement(RetrieveToken.NO_RETRIEVE.value, "测试：无需检索")

    ctx = _ctx(kb, judge=NoRetrieveJudge())
    result = await Pipeline(ctx, ExperimentConfig(mode="E3")).answer(sample_fact)
    assert result.retrieval_skipped
    assert result.retrieve_token == "NO_RETRIEVE"


@pytest.mark.asyncio
async def test_e3_runs_isrel_and_sup(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E3")).answer(sample_fact)
    assert any(action.startswith("isrel:") for action in result.actions)
    assert result.is_sup is not None


@pytest.mark.asyncio
async def test_e6_refuses_when_no_evidence(kb, sample_unanswerable) -> None:
    class NoRetrieveNoEvidence(HeuristicJudge):
        async def retrieve(self, question: str, **_: object):
            from src.self_rag import Judgement, RetrieveToken

            return Judgement(RetrieveToken.RETRIEVE.value, "强制检索")

        async def filter_relevant(self, question, passages):
            return [], []

    ctx = _ctx(kb, judge=NoRetrieveNoEvidence())
    result = await Pipeline(ctx, ExperimentConfig(mode="E6")).answer(sample_unanswerable)
    assert result.refused or "refuse_by_e6_no_evidence" in result.actions


@pytest.mark.asyncio
async def test_a5_never_calls_sup_check(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E5", ablation="A5")).answer(sample_fact)
    assert result.is_sup is None
    assert not any(action.startswith("issup:") for action in result.actions)


@pytest.mark.asyncio
async def test_a1_always_retrieves(kb, sample_fact) -> None:
    class NoRetrieveJudge(HeuristicJudge):
        async def retrieve(self, question: str, **_: object):
            from src.self_rag import Judgement, RetrieveToken

            return Judgement(RetrieveToken.NO_RETRIEVE.value, "本应跳过")

    ctx = _ctx(kb, judge=NoRetrieveJudge())
    result = await Pipeline(ctx, ExperimentConfig(mode="E5", ablation="A1")).answer(sample_fact)
    assert not result.retrieval_skipped
    assert result.retrieve_token is None


@pytest.mark.asyncio
async def test_a2_uses_rerank_without_gate(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E5", ablation="A2")).answer(sample_fact)
    assert result.crag_state is None
    assert any(action.startswith("rerank_threshold_keep") for action in result.actions)


@pytest.mark.asyncio
async def test_stress_pool_injects_ten_passages(kb) -> None:
    sample = {
        "id": "fact-001",
        "category": "fact",
        "query": "WAL writer",
        "expected_docs": ["sqlite-guide"],
        "expected_snippets": ["只有一个 writer"],
        "answer_gold": "",
        "expect_refusal": False,
        "stress": True,
    }
    ctx = _ctx(kb)
    cfg = ExperimentConfig(mode="E1", relevant_ratio=0.4, pool_docs=10)
    result = await Pipeline(ctx, cfg).answer(sample)
    assert result.trace["search_mode"] == "fixed_pool"
    assert result.trace["pool_plan"]["relevant_slots"] == 4
    assert len(result.retrieved_passage_ids) <= 10


@pytest.mark.asyncio
async def test_case_result_records_tokens_and_latency(kb, sample_fact) -> None:
    ctx = _ctx(kb)
    result = await Pipeline(ctx, ExperimentConfig(mode="E1")).answer(sample_fact)
    assert result.total_tokens > 0
    assert result.latency_total_ms >= 0
    assert "generate" in result.latency_breakdown_ms


@pytest.mark.asyncio
async def test_pipeline_survives_llm_error(kb, sample_fact) -> None:
    class BrokenLLM(FakeLLM):
        async def chat(self, messages, **kwargs):  # type: ignore[override]
            raise RuntimeError("上游 500")

    ctx = _ctx(kb, llm=BrokenLLM())
    result = await Pipeline(ctx, ExperimentConfig(mode="E1")).answer(sample_fact)
    assert result.error is not None
    assert "上游 500" in result.error


@pytest.mark.asyncio
async def test_refusal_text_constant_is_used(kb, sample_unanswerable) -> None:
    class RefusingLLM(FakeLLM):
        async def chat(self, messages, **kwargs):  # type: ignore[override]
            from src.bridge import LLMResponse

            text = REFUSAL_TEXT
            self.meter.add(__import__("src.bridge", fromlist=["CallRecord"]).CallRecord(
                "chat", "fake", 1.0, prompt_tokens=1, completion_tokens=1, total_tokens=2))
            return LLMResponse(text=text, model="fake", prompt_tokens=1, completion_tokens=1,
                               total_tokens=2, latency_ms=1.0, raw={})

    ctx = _ctx(kb, llm=RefusingLLM())
    result = await Pipeline(ctx, ExperimentConfig(mode="E6")).answer(sample_unanswerable)
    assert result.refused


@pytest.mark.asyncio
async def test_score_uses_required_facts_for_multi_doc(kb) -> None:
    sample = {
        "id": "multi-001",
        "category": "multi_doc",
        "query": "WAL 与 event loop",
        "expected_docs": ["sqlite-guide", "fastapi-sse"],
        "expected_snippets": [],
        "required_facts": [
            {"doc": "sqlite-guide", "snippet": "只有一个 writer"},
            {"doc": "fastapi-sse", "snippet": "asyncio.to_thread"},
        ],
        "answer_gold": "",
        "expect_refusal": False,
    }
    ctx = _ctx(kb, llm=FakeLLM(reply="同一时刻只有一个 writer；阻塞调用要 asyncio.to_thread [1][2]"))
    result = await Pipeline(ctx, ExperimentConfig(mode="E1", top_k=4)).answer(sample)
    assert result.doc_coverage is not None
    assert 0 <= result.doc_coverage <= 1


def test_build_context_with_fakes(kb) -> None:
    ctx = build_context(
        kb=kb,
        llm=FakeLLM(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        judge=HeuristicJudge(),
        config=ExperimentConfig(mode="E5"),
    )
    assert ctx.evaluator is not None
    assert ctx.policy is not None
    assert ctx.kb_topics
    asyncio.run(ctx.aclose())


def test_reranker_client_falls_back_for_a2_path() -> None:
    """A2 需要「只重排不门控」，因此重排客户端必须能在无门控时独立工作。"""

    from src.bridge import EndpointConfig

    config = EndpointConfig(
        llm_base_url="", llm_api_key="", llm_model="",
        embedding_base_url="", embedding_api_key="", embedding_model="",
        rerank_base_url="", rerank_api_key="", rerank_model="",
    )
    client = InstrumentedRerankerClient(config)
    result = asyncio.run(client.rerank("WAL writer", ["WAL writer", "unrelated text"]))
    assert client.last_mode == "lexical"
    assert result[0][0] == 0


@pytest.mark.asyncio
async def test_stress_second_pass_stays_inside_injected_pool(kb) -> None:
    """压力测试下 Incorrect 的二次宽检索必须限定在注入文档内。

    否则「人为把相关证据降到 0%」会被整个知识库的宽检索悄悄补齐，
    压力曲线会失真（实测未修复前 E4@0% 的正确率反而高于 E1@0%）。
    """

    sample = {
        "id": "fact-001",
        "category": "fact",
        "query": "WAL writer",
        "expected_docs": ["sqlite-guide"],
        "expected_snippets": ["只有一个 writer"],
        "answer_gold": "",
        "expect_refusal": False,
        "stress": True,
    }
    ctx = _ctx(kb, reranker=FakeReranker(scores=[0.01] * 12))
    cfg = ExperimentConfig(mode="E4", relevant_ratio=0.0, pool_docs=10, tau_low=0.1,
                           tau_high=0.5)
    result = await Pipeline(ctx, cfg).answer(sample)
    assert result.trace["crag_state"] == "Incorrect"
    injected = set(result.trace["pool_plan"]["passage_ids"])
    for passage_id in result.retrieved_passage_ids:
        assert passage_id in injected, (
            f"{passage_id} 来自注入池之外，二次检索逃逸出了人为设定的文档范围"
        )
