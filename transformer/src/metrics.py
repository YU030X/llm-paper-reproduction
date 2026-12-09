"""Evaluation helpers: BLEU, gradient norms and peak VRAM."""

from __future__ import annotations

import math

import torch

try:  # sacrebleu is the reference implementation; keep a fallback for portability
    from sacrebleu.metrics import BLEU as _SacreBLEU
except ImportError:  # pragma: no cover - exercised only without sacrebleu installed
    _SacreBLEU = None


# --------------------------------------------------------------------------------------
# BLEU
# --------------------------------------------------------------------------------------
def corpus_bleu(
    hypotheses: list[list[str]],
    references: list[list[str]],
) -> float:
    """Corpus BLEU (0-100) from tokenized hypothesis/reference strings.

    Both arguments are lists of token lists, aligned by index. Multi30k provides a
    single reference per sentence. With ``sacrebleu`` installed this is exactly the
    standard `13a`-style corpus BLEU over 4-gram precisions with brevity penalty.
    """
    if not hypotheses:
        return 0.0
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be aligned")
    hyp = [" ".join(h) for h in hypotheses]
    # sacrebleu expects references grouped by reference stream: one inner list that
    # holds *all* reference sentences. Passing one list per sentence would silently
    # score only the first sentence of the corpus.
    ref = [[" ".join(r) for r in references]]
    if _SacreBLEU is not None:
        # force=True skips the "did you forget to detokenize?" heuristic: our corpora
        # are deliberately whitespace-tokenized, so no detokenization is desired.
        metric = _SacreBLEU(tokenize="none", smooth_method="exp", force=True)
        return float(metric.corpus_score(hyp, ref).score)
    return _fallback_corpus_bleu(hypotheses, references)


def sentence_bleu(hypothesis: list[str], reference: list[str], max_n: int = 4) -> float:
    """Single-sentence BLEU (0-100), mostly used in tests."""
    return corpus_bleu([hypothesis], [reference])


def _ngram_counts(tokens: list[str], n: int) -> dict[tuple, int]:
    counts: dict[tuple, int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def _fallback_corpus_bleu(hypotheses: list[list[str]], references: list[list[str]]) -> float:
    """Standard corpus BLEU with exponential smoothing of zero precisions."""
    max_n = 4
    num = [0.0] * max_n
    den = [0.0] * max_n
    hyp_len = ref_len = 0
    for hyp_tok, ref_tok in zip(hypotheses, references):
        hyp_len += len(hyp_tok)
        ref_len += len(ref_tok)
        for n in range(1, max_n + 1):
            hyp_counts = _ngram_counts(hyp_tok, n)
            ref_counts = _ngram_counts(ref_tok, n)
            den[n - 1] += max(sum(hyp_counts.values()), 0)
            num[n - 1] += sum(
                min(c, ref_counts.get(g, 0)) for g, c in hyp_counts.items()
            )
    if hyp_len == 0:
        return 0.0
    log_sum = 0.0
    for n in range(max_n):
        if den[n] == 0:
            return 0.0
        if num[n] == 0:
            log_sum += math.log(1e-9)
        else:
            log_sum += math.log(num[n] / den[n])
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return float(bp * math.exp(log_sum / max_n) * 100.0)


# --------------------------------------------------------------------------------------
# gradient statistics
# --------------------------------------------------------------------------------------
@torch.no_grad()
def grad_norm(model: torch.nn.Module, norm_type: float = 2.0) -> float:
    """Global L2 norm of all parameter gradients (call after ``backward``, before step)."""
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.norm(torch.stack([g.norm(norm_type) for g in grads]), norm_type))


# --------------------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------------------
def reset_peak_vram(device: torch.device | str | None = None) -> None:
    """Reset the CUDA peak-memory counter if a GPU is in use."""
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb(device: torch.device | str | None = None) -> float:
    """Peak allocated VRAM since the last reset, in MiB (0.0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    if device is not None and torch.device(device).type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def current_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 ** 2)
