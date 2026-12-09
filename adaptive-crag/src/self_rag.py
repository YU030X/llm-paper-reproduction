"""Self-RAG 轻量机制：用结构化 JSON Prompt 模拟 4 类 Reflection Tokens。

与原论文的差异（必须在报告中显式声明）：
- 没有 reflection token 词表扩充，没有 Critic 权重，判定是「文本分类式 Prompt 模拟」；
- 生成与判定由同一模型完成，存在自我评价偏差（`IsSup` / `IsUse` 尤其明显）；
- 所有判定都用 `temperature=0` + 严格 JSON + 解析失败重试 + 保守兜底。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, Sequence

from .bridge import InstrumentedLLMClient, InstrumentedRerankerClient, Passage, extract_json_object


class RetrieveToken(StrEnum):
    RETRIEVE = "RETRIEVE"
    NO_RETRIEVE = "NO_RETRIEVE"


class RelToken(StrEnum):
    RELEVANT = "RELEVANT"
    IRRELEVANT = "IRRELEVANT"


class SupToken(StrEnum):
    FULLY_SUPPORTED = "FULLY_SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    NO_SUPPORT = "NO_SUPPORT"


class UseToken(StrEnum):
    USEFUL = "USEFUL"
    NOT_USEFUL = "NOT_USEFUL"


@dataclass(frozen=True)
class Judgement:
    """一次判定的结果与可追溯信息。"""

    token: str
    reason: str = ""
    ok: bool = True  # False 表示模型输出不可解析、已使用保守兜底
    raw: str | None = None
    score: float | None = None  # IsUse 的 1~5 归一化分数


class ChatModel(Protocol):
    async def chat(self, messages: Sequence[dict[str, str]], **kwargs: object): ...
    async def chat_json(self, messages: Sequence[dict[str, str]], **kwargs: object): ...


_SYSTEM = (
    "你是一个严格的检索增强生成反思器。只输出 JSON，不要输出任何解释性文字、"
    "不要使用 Markdown 代码块。字段取值必须严格落在给定枚举内。"
)

_RETRIEVE_PROMPT = """判断回答下面的问题是否需要检索外部知识库。

知识库覆盖的主题：{topics}
知识库模式：{kb_mode}

问题：{question}

判定规则：
- 若问题涉及知识库主题的具体事实、操作细节、版本行为、命令或代码，必须检索 → RETRIEVE；
- 若问题只涉及常识、数学计算、语言改写、或是与知识库完全无关的领域（知识库也无从回答），可以凭自身知识作答 → NO_RETRIEVE；
- 知识库限定模式（strict）下，涉及知识库主题的问题一律 RETRIEVE，禁止凭记忆作答。

只输出 JSON：{{"decision": "RETRIEVE" | "NO_RETRIEVE", "reason": "一句话理由"}}"""

_ISREL_PROMPT = """判断检索到的文档片段是否与问题相关（只判断「是否可能有用于回答」，不判断是否足够）。

问题：{question}

文档：{doc_id}｜{heading}
片段内容：
{text}

只输出 JSON：{{"decision": "RELEVANT" | "IRRELEVANT", "reason": "一句话理由"}}"""

_ISSUP_PROMPT = """判断候选答案是否被给出的证据充分支持。注意区分「文档相关」与「答案被支持」。

问题：{question}

证据：
{evidence}

候选答案：
{answer}

判定规则：
- FULLY_SUPPORTED：答案的每个事实性断言都能在证据中找到直接依据；
- PARTIALLY_SUPPORTED：主要结论有依据，但存在证据未覆盖的细节或添加了外部推断；
- NO_SUPPORT：答案的关键事实在证据中找不到依据，或与证据矛盾。

只输出 JSON：{{"decision": "FULLY_SUPPORTED" | "PARTIALLY_SUPPORTED" | "NO_SUPPORT", "unsupported_claims": ["..."], "reason": "一句话理由"}}"""

_ISUSE_PROMPT = """评估答案对用户问题的实用性（是否真正回答了问题，而非仅仅是事实正确）。

问题：{question}

答案：{answer}

评分标准：5=直接完整回答；4=基本回答但有细节缺失；3=部分回答；2=答非所问或过度模糊；1=无效回答。

只输出 JSON：{{"score": 1-5 的整数, "useful": "USEFUL" | "NOT_USEFUL", "reason": "一句话理由"}}"""


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


class SelfRAGJudge:
    """四类 Reflection Token 的判定器。"""

    def __init__(
        self,
        llm: ChatModel,
        *,
        strict_kb_mode: bool = True,
        concurrency: int = 4,
        retries: int = 1,
        use_reranker_prior: InstrumentedRerankerClient | None = None,
    ) -> None:
        self.llm = llm
        self.strict_kb_mode = strict_kb_mode
        self.retries = retries
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self.reranker = use_reranker_prior

    # ------------------------------------------------------------------ #
    async def _judge(self, prompt: str, *, max_tokens: int = 256) -> dict[str, object] | None:
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": prompt},
        ]
        async with self._semaphore:
            return await self.llm.chat_json(  # type: ignore[attr-defined]
                messages, retries=self.retries, temperature=0.0, max_tokens=max_tokens
            )

    @staticmethod
    def _enum(value: object, allowed: Sequence[str], default: str) -> tuple[str, bool]:
        if isinstance(value, str):
            normalized = value.strip().upper().replace(" ", "_").replace("-", "_")
            if normalized in allowed:
                return normalized, True
        return default, False

    # ---- Retrieve ------------------------------------------------------ #
    async def retrieve(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]] = (),
        kb_topics: Sequence[str] = (),
    ) -> Judgement:
        """True 表示需要检索。`strict_kb_mode` 下缺失判定时保守选择检索。"""

        topics = "、".join(kb_topics) if kb_topics else "（未提供，按通用技术知识库处理）"
        prompt = _RETRIEVE_PROMPT.format(
            topics=topics,
            kb_mode="strict（知识库限定，禁止凭记忆回答知识库主题问题）"
            if self.strict_kb_mode else "open（允许凭自身知识回答）",
            question=_clip(question, 800),
        )
        if history:
            turns = "\n".join(f"{m.get('role')}: {_clip(m.get('content', ''), 200)}" for m in history[-2:])
            prompt = f"最近对话：\n{turns}\n\n{prompt}"
        parsed = await self._judge(prompt, max_tokens=192)
        default = RetrieveToken.RETRIEVE.value if self.strict_kb_mode else RetrieveToken.NO_RETRIEVE.value
        if parsed is None:
            return Judgement(default, "模型判定不可解析，按保守策略兜底", ok=False)
        token, valid = self._enum(
            parsed.get("decision"),
            [RetrieveToken.RETRIEVE.value, RetrieveToken.NO_RETRIEVE.value],
            default,
        )
        if not valid and not self.strict_kb_mode:
            token = default
        return Judgement(token, str(parsed.get("reason") or ""), ok=valid)

    # ---- IsRel --------------------------------------------------------- #
    async def is_rel(self, question: str, passage: Passage) -> Judgement:
        prompt = _ISREL_PROMPT.format(
            question=_clip(question, 600),
            doc_id=passage.doc_id,
            heading=" › ".join(passage.heading_path) or passage.doc_title,
            text=_clip(passage.text, 900),
        )
        parsed = await self._judge(prompt)
        if parsed is None:
            return Judgement(RelToken.RELEVANT.value, "判定不可解析，保留文档", ok=False)
        token, valid = self._enum(
            parsed.get("decision"),
            [RelToken.RELEVANT.value, RelToken.IRRELEVANT.value],
            RelToken.RELEVANT.value,
        )
        return Judgement(token, str(parsed.get("reason") or ""), ok=valid)

    async def filter_relevant(
        self, question: str, passages: Sequence[Passage]
    ) -> tuple[list[Passage], list[dict[str, object]]]:
        """逐篇评估相关性；全部被判无关时保留分数最高的一篇（避免空证据直接崩）。"""

        if not passages:
            return [], []
        judgements = await asyncio.gather(
            *(self.is_rel(question, passage) for passage in passages)
        )
        trace = [
            {
                "passage_id": passage.passage_id,
                "doc_id": passage.doc_id,
                "decision": judgement.token,
                "ok": judgement.ok,
                "reason": judgement.reason,
            }
            for passage, judgement in zip(passages, judgements, strict=True)
        ]
        kept = [
            passage for passage, judgement in zip(passages, judgements, strict=True)
            if judgement.token == RelToken.RELEVANT.value
        ]
        if not kept:
            kept = [passages[0]]
            trace.append({"fallback": "all_irrelevant_keep_top1"})
        return kept, trace

    # ---- IsSup --------------------------------------------------------- #
    async def is_sup(
        self,
        question: str,
        answer: str,
        evidence: Sequence[Passage],
        *,
        max_evidence: int = 6,
    ) -> Judgement:
        if not evidence:
            return Judgement(SupToken.NO_SUPPORT.value, "无证据可核查", ok=True)
        blocks = "\n\n".join(
            passage.as_prompt_block(index) for index, passage in enumerate(evidence[:max_evidence], 1)
        )
        prompt = _ISSUP_PROMPT.format(
            question=_clip(question, 600),
            evidence=_clip(blocks, 4000),
            answer=_clip(answer, 1500),
        )
        parsed = await self._judge(prompt, max_tokens=384)
        if parsed is None:
            return Judgement(SupToken.PARTIALLY_SUPPORTED.value, "判定不可解析，按部分支持兜底", ok=False)
        token, valid = self._enum(
            parsed.get("decision"),
            [SupToken.FULLY_SUPPORTED.value, SupToken.PARTIALLY_SUPPORTED.value,
             SupToken.NO_SUPPORT.value],
            SupToken.PARTIALLY_SUPPORTED.value,
        )
        reason = str(parsed.get("reason") or "")
        unsupported = parsed.get("unsupported_claims")
        if isinstance(unsupported, list) and unsupported:
            reason = reason or "未支持断言: " + "; ".join(str(x) for x in unsupported[:3])
        return Judgement(token, reason, ok=valid)

    # ---- IsUse --------------------------------------------------------- #
    async def is_use(self, question: str, answer: str) -> Judgement:
        prompt = _ISUSE_PROMPT.format(question=_clip(question, 600), answer=_clip(answer, 1500))
        parsed = await self._judge(prompt, max_tokens=256)
        if parsed is None:
            return Judgement(UseToken.USEFUL.value, "判定不可解析，按中等可用兜底", ok=False, score=0.5)
        try:
            raw_score = float(parsed.get("score", 3))
        except (TypeError, ValueError):
            raw_score = 3.0
        raw_score = max(1.0, min(5.0, raw_score))
        token, valid = self._enum(
            parsed.get("useful"),
            [UseToken.USEFUL.value, UseToken.NOT_USEFUL.value],
            UseToken.USEFUL.value if raw_score >= 3.0 else UseToken.NOT_USEFUL.value,
        )
        return Judgement(
            token,
            str(parsed.get("reason") or ""),
            ok=valid,
            score=(raw_score - 1.0) / 4.0,
        )


class HeuristicJudge:
    """零网络替身，用于单元测试与离线回归；语义能力远弱于 LLM 判定。"""

    def __init__(self, *, strict_kb_mode: bool = True, always_relevant: bool = True) -> None:
        self.strict_kb_mode = strict_kb_mode
        self.always_relevant = always_relevant

    async def retrieve(self, question: str, **_: object) -> Judgement:
        needs = bool(question.strip())
        return Judgement(
            RetrieveToken.RETRIEVE.value if needs else RetrieveToken.NO_RETRIEVE.value,
            "heuristic",
        )

    async def is_rel(self, question: str, passage: Passage) -> Judgement:
        shared = set(question.split()) & set(passage.text.split())
        relevant = self.always_relevant or bool(shared)
        return Judgement(RelToken.RELEVANT.value if relevant else RelToken.IRRELEVANT.value,
                         "heuristic")

    async def filter_relevant(
        self, question: str, passages: Sequence[Passage]
    ) -> tuple[list[Passage], list[dict[str, object]]]:
        return list(passages), [{"passage_id": p.passage_id, "decision": "RELEVANT"} for p in passages]

    async def is_sup(
        self, question: str, answer: str, evidence: Sequence[Passage], **_: object
    ) -> Judgement:
        if not evidence:
            return Judgement(SupToken.NO_SUPPORT.value, "heuristic")
        return Judgement(SupToken.FULLY_SUPPORTED.value, "heuristic")

    async def is_use(self, question: str, answer: str) -> Judgement:
        return Judgement(UseToken.USEFUL.value, "heuristic", score=0.75)


__all__ = [
    "HeuristicJudge",
    "Judgement",
    "RelToken",
    "RetrieveToken",
    "SelfRAGJudge",
    "SupToken",
    "UseToken",
    "extract_json_object",
]
