# RAG hybrid retrieval and reranking

## Reciprocal rank fusion

Combine keyword and dense retrieval with reciprocal rank fusion (RRF). Add a contribution of `1 / (k + rank)` for each ranked list in which the chunk appears. This lets a passage supported by both lists move up without comparing raw BM25 and cosine scores.

```python
from collections import Counter

def fuse(rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return scores.most_common()
```

| Signal | Typical strength |
| --- | --- |
| BM25 | Exact identifiers |
| Dense similarity | Paraphrased queries |

## Reranking the candidate pool

粗排先构造 candidate pool，cross-encoder reranker 逐对读取 query 与 passage 后重排。给模型输入标题、章节路径和正文。重排只能改进已进入候选池的结果，因此精排上线前要先测候选召回，并记录池大小与延迟。

```python
pool = fused[:24]
inputs = ["\n".join((item.heading, item.text)) for item in pool]
scores = await reranker.rerank(query, inputs, top_n=6)
```

| Stage | Purpose |
| --- | --- |
| Retrieval | Populate the candidate pool |
| Rerank | Estimate joint query and passage relevance |

## Evidence threshold and abstention

An abstention policy checks the calibrated relevance score of the best candidate. If no candidate passes the evidence threshold, return a short insufficient-evidence response. Use labeled development queries to calibrate the threshold separately for each reranker model.

```python
if not ranked or ranked[0].score < min_evidence_score:
    return {"status": "insufficient_evidence"}
return {"status": "grounded", "evidence": ranked[:5]}
```

| Outcome | Action |
| --- | --- |
| Weak evidence | Abstain |
| Strong evidence | Answer with citations |

## Parent-child chunking

Parent-child chunking uses narrow child passages for matching and broader parent sections for context. Attach a `parent_id` to every indexed child. Once children are ranked, preserve their order while deduplicating parent IDs so multiple hits in a section do not fill the prompt with copies.

```python
def parent_contexts(ranked_children, parents):
    ordered_ids = dict.fromkeys(child.parent_id for child in ranked_children)
    return [parents[parent_id] for parent_id in ordered_ids]
```

| Role | Primary use |
| --- | --- |
| Child | Retrieval and ranking |
| Parent | Context for generation |
