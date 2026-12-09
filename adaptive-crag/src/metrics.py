"""六维评估指标：检索质量 / 生成准确性 / 证据可靠性 / 拒答能力 / 系统开销 / 系统鲁棒性。"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from statistics import median
from typing import Iterable, Sequence

import numpy as np

from .bridge import estimate_tokens, tokenize_text

_PUNCT_RE = re.compile(r"[\s\u3000!-/:-@\[-`{-~，。、；：？！…—～“”‘’（）《》【】·]+")
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)

# 技术词的中英同义归一：数据集要点与生成答案常见语言不一致，直接用子串匹配会
# 系统性误判（如要点写 triggers、答案写“触发器”）。这张表只收高频、无歧义的技术词。
TECH_TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "triggers": ("trigger", "触发器"),
    "trigger": ("triggers", "触发器"),
    "触发器": ("trigger", "triggers"),
    "writer": ("写者", "写者"),
    "写者": ("writer", "writers"),
    "writers": ("writer", "写者"),
    "reader": ("读者", "读方"),
    "读者": ("reader", "readers"),
    "snapshot": ("快照",),
    "快照": ("snapshot",),
    "checkpoint": ("检查点",),
    "检查点": ("checkpoint",),
    "inode": ("inodes", "索引节点"),
    "inodes": ("inode", "索引节点"),
}


def _expand_terms(terms: set[str]) -> set[str]:
    """把技术词展开成中英别名集，用于跨语言要点匹配。"""

    expanded = set(terms)
    for term in terms:
        expanded.update(TECH_TERM_ALIASES.get(term, ()))
    return expanded


def normalize_answer(text: str) -> str:
    """EM/F1 归一化：全半角、大小写、标点与冠词（中英通用）。"""

    lowered = unicodedata.normalize("NFKC", text or "").lower()
    lowered = _ARTICLES.sub(" ", lowered)
    return _PUNCT_RE.sub("", lowered)


def exact_match(prediction: str, gold: str) -> float | None:
    if not gold:
        return None
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0


def token_f1(prediction: str, gold: str) -> float | None:
    """SQuAD 式 Token F1（中英混合按共享词元计数）。"""

    if not gold:
        return None
    pred_tokens = [t for t in tokenize_text(prediction) if t not in {"", " "}]
    gold_tokens = [t for t in tokenize_text(gold) if t not in {"", " "}]
    if not pred_tokens or not gold_tokens:
        return 0.0
    from collections import Counter

    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_correct(prediction: str, gold: str, *, f1_threshold: float = 0.5) -> float | None:
    """答案正确率（短答案型）：归一化后包含 gold 或 F1 达标即算正确。"""

    if not gold:
        return None
    norm_pred, norm_gold = normalize_answer(prediction), normalize_answer(gold)
    if norm_gold and norm_gold in norm_pred:
        return 1.0
    f1 = token_f1(prediction, gold)
    return 1.0 if f1 is not None and f1 >= f1_threshold else 0.0


def snippet_coverage(
    prediction: str,
    snippets: Sequence[str],
    *,
    token_threshold: float = 0.5,
) -> float | None:
    """答案对「必备事实要点」的覆盖率。

    判定单条要点命中采用两档：
    1. 归一化后的子串匹配（要点原句被答案引用）；
    2. 要点词元在答案中的召回率 ≥ `token_threshold`（答案改写了语序但保留了事实）。

    只用子串匹配会把「允许读写并行」与「读写可以并行」当成不匹配，系统性低估
    生成式 RAG 的准确率。
    """

    cleaned = [s for s in snippets if s.strip()]
    if not cleaned:
        return None
    body = normalize_answer(prediction)
    body_terms = _expand_terms(set(tokenize_text(prediction)))
    hits = 0
    for snippet in cleaned:
        if normalize_answer(snippet) in body:
            hits += 1
            continue
        snippet_terms = {
            term for term in tokenize_text(snippet) if len(term) > 1 and normalize_answer(term)
        }
        if not snippet_terms:
            continue
        recall = len(snippet_terms & body_terms) / len(snippet_terms)
        if recall >= token_threshold:
            hits += 1
    return round(hits / len(cleaned), 4)


# --------------------------------------------------------------------------- #
# 检索质量
# --------------------------------------------------------------------------- #
@dataclass
class RetrievalJudgement:
    """一条检索结果的逐条相关性标注。"""

    relevant_doc_ids: set[str] = field(default_factory=set)
    snippets: list[str] = field(default_factory=list)
    multi_doc: bool = False
    required_facts: list[tuple[str, str]] = field(default_factory=list)

    def is_relevant(self, doc_id: str, text: str) -> bool:
        if doc_id not in self.relevant_doc_ids:
            return False
        body = text.casefold()
        if self.required_facts:
            # 多文档推理题：切片只对自己那份文档的必备事实负责
            local = [snippet for doc, snippet in self.required_facts if doc == doc_id]
            return any(snippet.casefold() in body for snippet in local) if local else True
        if not self.snippets:
            return True
        hints = sum(1 for snippet in self.snippets if snippet.casefold() in body)
        if self.multi_doc:
            return hints >= 1
        return hints == len(self.snippets)


def recall_at_k(flags: Sequence[bool], k: int) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: Sequence[bool], k: int | None = None) -> float:
    window = flags[:k] if k else flags
    for rank, hit in enumerate(window, start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: Sequence[bool], k: int, *, total_relevant: int | None = None) -> float:
    """二值增益 nDCG@K：相关性来自逐条标注，理想 DCG 以实际相关条数为准。"""

    window = list(flags[:k])
    gain = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(window, start=1) if hit)
    relevant = total_relevant if total_relevant is not None else sum(window)
    relevant = max(relevant, 1 if gain > 0 else 0)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, relevant + 1))
    return gain / ideal if ideal > 0 else 0.0


# --------------------------------------------------------------------------- #
# 证据可靠性（离线启发式，可与 LLM Faithfulness 交叉验证）
# --------------------------------------------------------------------------- #
def citation_accuracy(answer: str, citations: Sequence[str], evidence_texts: Sequence[str]) -> float | None:
    """答案引用到的证据是否真的与原句有词元支撑（0~1）。"""

    if not citations:
        return None
    answer_terms = set(tokenize_text(answer))
    total, supported = 0, 0
    for passage_id in citations:
        index = next((i for i, text in enumerate(evidence_texts) if text.startswith(passage_id)), None)
        body = evidence_texts[index] if index is not None else ""
        body_terms = set(tokenize_text(body))
        total += 1
        if body_terms and len(answer_terms & body_terms) / max(1, len(answer_terms)) >= 0.1:
            supported += 1
    return supported / total if total else None


def heuristic_faithfulness(answer: str, evidence: Sequence[str]) -> float | None:
    """答案事实性断言的词元覆盖率（离线兜底，报告中注明为启发式近似）。"""

    if not answer or not evidence:
        return None
    answer_terms = [t for t in tokenize_text(answer) if len(t) > 1]
    if not answer_terms:
        return None
    evidence_terms = set()
    for text in evidence:
        evidence_terms |= set(tokenize_text(text))
    covered = sum(1 for term in answer_terms if term in evidence_terms)
    return round(covered / len(answer_terms), 4)


# --------------------------------------------------------------------------- #
# 拒答能力
# --------------------------------------------------------------------------- #
def refusal_metrics(records: Iterable["CaseResult"]) -> dict[str, float | None]:
    """拒答 Precision/Recall + 可回答问题误拒率。"""

    true_pos = false_pos = false_neg = 0
    answerable_total = answerable_refused = 0
    for record in records:
        should_refuse = record.expect_refusal
        refused = record.refused
        if should_refuse and refused:
            true_pos += 1
        elif should_refuse and not refused:
            false_neg += 1
        elif not should_refuse and refused:
            false_pos += 1
        if not should_refuse and record.answerable:
            answerable_total += 1
            answerable_refused += int(refused)
    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else None
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else None
    return {
        "refusal_precision": precision,
        "refusal_recall": recall,
        "answerable_false_refusal": (
            answerable_refused / answerable_total if answerable_total else None
        ),
    }


# --------------------------------------------------------------------------- #
# 系统鲁棒性
# --------------------------------------------------------------------------- #
def degradation_slope(ratios: Sequence[float], values: Sequence[float]) -> float | None:
    """metric ~ relevant_ratio 的最小二乘斜率（负值 = 随干扰增加而退化）。"""

    xs = np.asarray([r for r, v in zip(ratios, values) if v is not None and not math.isnan(v)],
                    dtype=np.float64)
    ys = np.asarray([v for r, v in zip(ratios, values) if v is not None and not math.isnan(v)],
                    dtype=np.float64)
    if xs.size < 2:
        return None
    if np.allclose(xs, xs[0]):
        return None
    slope = float(np.polyfit(xs, ys, 1)[0])
    return round(slope, 4)


def curve_auc(ratios: Sequence[float], values: Sequence[float]) -> float | None:
    """梯形积分（按 ratio 升序），值越大代表在低相关度区间保持得越好。"""

    pairs = sorted(
        (float(r), float(v)) for r, v in zip(ratios, values)
        if v is not None and not math.isnan(v)
    )
    if len(pairs) < 2:
        return None
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:], strict=False):
        total += (x1 - x0) * (y0 + y1) / 2
    return round(total, 4)


# --------------------------------------------------------------------------- #
# 单条用例结果
# --------------------------------------------------------------------------- #
@dataclass
class CaseResult:
    # 标识
    sample_id: str
    mode: str
    category: str
    ablation: str = "none"
    relevant_ratio: float = 1.0
    seed: int = 0
    # 检索质量
    retrieved_doc_ids: list[str] = field(default_factory=list)
    retrieved_passage_ids: list[str] = field(default_factory=list)
    recall_at_k: float | None = None
    mrr: float | None = None
    ndcg_at_k: float | None = None
    doc_coverage: float | None = None
    # 生成准确性
    answer: str = ""
    gold_answer: str = ""
    em: float | None = None
    f1: float | None = None
    correct: float | None = None
    snippet_coverage: float | None = None
    # 证据可靠性
    faithfulness: float | None = None
    citation_accuracy: float | None = None
    is_sup: str | None = None
    # 拒答能力
    refused: bool = False
    expect_refusal: bool = False
    answerable: bool = True
    retrieval_skipped: bool = False
    # 开销
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_total_ms: float = 0.0
    latency_breakdown_ms: dict[str, float] = field(default_factory=dict)
    retrieval_calls: int = 0
    judge_calls: int = 0
    # 机制轨迹
    crag_state: str | None = None
    rerank_top_score: float | None = None
    retrieve_token: str | None = None
    is_use_score: float | None = None
    actions: list[str] = field(default_factory=list)
    trace: dict[str, object] = field(default_factory=dict)
    degraded: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def _mean(values: Iterable[float | None]) -> float | None:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(sum(clean) / len(clean), 4) if clean else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


@dataclass
class AggregateMetrics:
    """六维指标汇总。"""

    n: int
    # 1 检索质量
    recall_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None
    doc_coverage: float | None
    retrieval_hit_rate: float | None
    # 2 生成准确性
    exact_match: float | None
    f1: float | None
    accuracy: float | None
    snippet_coverage: float | None
    answerable_accuracy: float | None
    # 3 证据可靠性
    faithfulness: float | None
    citation_accuracy: float | None
    is_sup_fully_supported: float | None
    # 4 拒答能力
    refusal_precision: float | None
    refusal_recall: float | None
    answerable_false_refusal: float | None
    refusal_accuracy: float | None
    # 5 系统开销
    avg_total_tokens: float | None
    avg_prompt_tokens: float | None
    avg_completion_tokens: float | None
    avg_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    avg_retrieval_calls: float | None
    avg_judge_calls: float | None
    avg_retrieval_skips: float | None
    # 6 鲁棒性（压力测试时填）
    degradation_slope: float | None = None
    curve_auc: float | None = None
    # 其它
    categories: dict[str, int] = field(default_factory=dict)
    crag_states: dict[str, int] = field(default_factory=dict)
    errors: int = 0
    degraded: int = 0


def aggregate(records: Sequence[CaseResult], *, k: int = 6) -> AggregateMetrics:
    if not records:
        return AggregateMetrics(
            n=0, recall_at_k=None, mrr=None, ndcg_at_k=None, doc_coverage=None,
            retrieval_hit_rate=None,
            exact_match=None, f1=None, accuracy=None, snippet_coverage=None,
            answerable_accuracy=None,
            faithfulness=None, citation_accuracy=None, is_sup_fully_supported=None,
            refusal_precision=None, refusal_recall=None, answerable_false_refusal=None,
            refusal_accuracy=None, avg_total_tokens=None, avg_prompt_tokens=None,
            avg_completion_tokens=None, avg_latency_ms=None, p50_latency_ms=None,
            p95_latency_ms=None, avg_retrieval_calls=None, avg_judge_calls=None,
            avg_retrieval_skips=None,
        )

    latencies = sorted(r.latency_total_ms for r in records)
    p95_index = min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))
    answerable = [r for r in records if r.answerable and not r.expect_refusal]
    retrieval_scored = [r for r in records if r.recall_at_k is not None]
    refusal = refusal_metrics(records)
    categories: dict[str, int] = {}
    for record in records:
        categories[record.category] = categories.get(record.category, 0) + 1
    states: dict[str, int] = {}
    for record in records:
        if record.crag_state:
            states[record.crag_state] = states.get(record.crag_state, 0) + 1

    return AggregateMetrics(
        n=len(records),
        recall_at_k=_mean(r.recall_at_k for r in retrieval_scored),
        mrr=_mean(r.mrr for r in retrieval_scored),
        ndcg_at_k=_mean(r.ndcg_at_k for r in retrieval_scored),
        doc_coverage=_mean(r.doc_coverage for r in retrieval_scored),
        retrieval_hit_rate=_ratio(sum(1 for r in retrieval_scored if r.recall_at_k), len(retrieval_scored)),
        exact_match=_mean(r.em for r in answerable),
        f1=_mean(r.f1 for r in answerable),
        accuracy=_mean(r.correct for r in answerable),
        snippet_coverage=_mean(r.snippet_coverage for r in answerable),
        answerable_accuracy=_mean(r.correct for r in answerable),
        faithfulness=_mean(r.faithfulness for r in records if not r.refused),
        citation_accuracy=_mean(r.citation_accuracy for r in records if r.citation_accuracy is not None),
        is_sup_fully_supported=_ratio(
            sum(1 for r in records if r.is_sup == "FULLY_SUPPORTED"),
            sum(1 for r in records if r.is_sup is not None),
        ),
        refusal_precision=refusal["refusal_precision"],
        refusal_recall=refusal["refusal_recall"],
        answerable_false_refusal=refusal["answerable_false_refusal"],
        refusal_accuracy=_ratio(
            sum(1 for r in records if r.refused == r.expect_refusal), len(records)
        ),
        avg_total_tokens=round(sum(r.total_tokens for r in records) / len(records), 2),
        avg_prompt_tokens=round(sum(r.prompt_tokens for r in records) / len(records), 2),
        avg_completion_tokens=round(sum(r.completion_tokens for r in records) / len(records), 2),
        avg_latency_ms=round(sum(latencies) / len(latencies), 2),
        p50_latency_ms=round(median(latencies), 2),
        p95_latency_ms=round(latencies[p95_index], 2),
        avg_retrieval_calls=round(sum(r.retrieval_calls for r in records) / len(records), 3),
        avg_judge_calls=round(sum(r.judge_calls for r in records) / len(records), 3),
        avg_retrieval_skips=round(sum(1 for r in records if r.retrieval_skipped) / len(records), 3),
        categories=dict(sorted(categories.items())),
        crag_states=dict(sorted(states.items())),
        errors=sum(1 for r in records if r.error),
        degraded=sum(1 for r in records if r.degraded),
    )


def metrics_row(metrics: AggregateMetrics, *, label: str) -> dict[str, object]:
    payload = asdict(metrics)
    payload = {"label": label, **payload}
    payload.pop("categories")
    payload.pop("crag_states")
    return payload


DISPLAY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("label", "方案"),
    ("n", "N"),
    ("recall_at_k", "Recall@K"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@K"),
    ("doc_coverage", "文档覆盖"),
    ("accuracy", "正确率"),
    ("snippet_coverage", "要点覆盖"),
    ("f1", "Token F1"),
    ("faithfulness", "Faithfulness"),
    ("citation_accuracy", "Citation Acc"),
    ("refusal_recall", "拒答 Recall"),
    ("answerable_false_refusal", "误拒率"),
    ("avg_total_tokens", "Token/条"),
    ("p50_latency_ms", "P50 ms"),
    ("avg_retrieval_calls", "检索次数"),
    ("degradation_slope", "退化斜率"),
    ("curve_auc", "退化 AUC"),
)


def format_markdown_table(rows: Sequence[dict[str, object]]) -> str:
    """把指标行渲染成 Markdown 表格。"""

    header = "| " + " | ".join(label for _, label in DISPLAY_COLUMNS) + " |"
    align = "| " + " | ".join("---:" if key != "label" else ":---" for key, _ in DISPLAY_COLUMNS) + " |"
    lines = [header, align]
    for row in rows:
        cells = []
        for key, _ in DISPLAY_COLUMNS:
            value = row.get(key)
            if value is None:
                cells.append("—")
            elif isinstance(value, float):
                cells.append(f"{value:.3f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def token_statistics(texts: Sequence[str]) -> dict[str, float]:
    """离线 Token 估算统计，用于成本预估与埋点缺失时的兜底核对。"""

    counts = [estimate_tokens(text) for text in texts]
    if not counts:
        return {"n": 0, "mean": 0.0, "max": 0.0, "total": 0.0}
    return {
        "n": len(counts),
        "mean": round(sum(counts) / len(counts), 2),
        "max": float(max(counts)),
        "total": float(sum(counts)),
    }


__all__ = [
    "AggregateMetrics",
    "CaseResult",
    "DISPLAY_COLUMNS",
    "RetrievalJudgement",
    "aggregate",
    "answer_correct",
    "citation_accuracy",
    "curve_auc",
    "degradation_slope",
    "exact_match",
    "format_markdown_table",
    "heuristic_faithfulness",
    "metrics_row",
    "ndcg_at_k",
    "normalize_answer",
    "recall_at_k",
    "reciprocal_rank",
    "refusal_metrics",
    "snippet_coverage",
    "token_f1",
    "token_statistics",
]
