"""Scaled dot-product attention and multi-head attention, written from scratch.

Mask convention used everywhere in this project: ``mask`` is a boolean tensor
broadcastable to ``(batch, n_heads, len_q, len_k)`` where **True means "blocked"**
(the position is masked out). Typical shapes:

* key padding mask: ``(batch, 1, 1, len_k)``
* causal mask:      ``(1, 1, len_q, len_k)``
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def dot_product_scores(
    q: torch.Tensor, k: torch.Tensor, use_scale: bool = True
) -> torch.Tensor:
    """Return ``q @ k^T`` optionally divided by ``sqrt(d_k)``.

    Exposed separately so the variance ablation (T1) can be tested directly on
    the score matrix instead of on the softmax output.
    """
    scores = torch.matmul(q, k.transpose(-2, -1))
    if use_scale:
        scores = scores / math.sqrt(q.size(-1))
    return scores


def apply_mask(scores: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Fill blocked positions with the dtype minimum (exp() -> 0, no NaNs)."""
    if mask is None:
        return scores
    if mask.dtype is not torch.bool:
        mask = mask.bool()
    # A fully masked row yields a uniform distribution instead of NaN thanks to
    # finfo.min (exp(finfo.min) == 0, but softmax of all-equal values is uniform).
    return scores.masked_fill(mask, torch.finfo(scores.dtype).min)


class ScaledDotProductAttention(nn.Module):
    """softmax(Q K^T / sqrt(d_k)) V.

    Args:
        dropout: dropout applied to the attention weights (paper: 0.1).
        use_scale: ablation switch for the 1/sqrt(d_k) factor (T1).
    """

    def __init__(self, dropout: float = 0.0, use_scale: bool = True) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.use_scale = use_scale

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """Shapes: query (B, H, Lq, d_k), key/value (B, H, Lk, d_k)."""
        scores = apply_mask(dot_product_scores(query, key, self.use_scale), mask)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, value)
        if return_attn:
            return out, attn
        return out


class MultiHeadAttention(nn.Module):
    """h parallel attention heads over d_model-dimensional projections.

    Args:
        d_model: model width, must be divisible by ``n_heads``.
        n_heads: number of heads (T5 sweeps over 1/2/4/8).
        dropout: dropout on attention weights and on the output projection.
        use_scale: forwarded to :class:`ScaledDotProductAttention`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_scale: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.attention = ScaledDotProductAttention(dropout=dropout, use_scale=use_scale)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, length, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """Shapes: query (B, Lq, d_model), key/value (B, Lk, d_model)."""
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))
        if return_attn:
            x, attn = self.attention(q, k, v, mask, return_attn=True)
        else:
            x, attn = self.attention(q, k, v, mask), None
        out = self.w_o(self.dropout(self._merge_heads(x)))
        if return_attn:
            return out, attn
        return out
