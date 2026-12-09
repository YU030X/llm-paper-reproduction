"""Attention tests: masking, permutation equivariance, scaling variance, head splits."""

from __future__ import annotations

import math

import pytest
import torch

from src.attention import (
    MultiHeadAttention,
    ScaledDotProductAttention,
    dot_product_scores,
)
from src.model import Transformer, TransformerConfig, make_causal_mask, make_tgt_mask


# --------------------------------------------------------------------------------------
# causal mask
# --------------------------------------------------------------------------------------
def test_causal_mask_shape_and_pattern():
    mask = make_causal_mask(4)
    assert mask.shape == (1, 1, 4, 4)
    assert mask.dtype is torch.bool
    # strictly upper triangular is blocked
    expected = torch.tensor(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ]
    )
    assert torch.equal(mask[0, 0], expected)


def test_causal_mask_blocks_future_positions():
    """Changing a future token must not change any earlier position's output."""
    torch.manual_seed(0)
    attn = ScaledDotProductAttention(dropout=0.0)
    L, d_k = 6, 8
    q = torch.randn(1, 1, L, d_k)
    k = torch.randn(1, 1, L, d_k)
    v = torch.randn(1, 1, L, d_k)
    mask = make_causal_mask(L)

    out_a = attn(q, k, v, mask)

    # perturb only the last two key/value positions
    k2, v2 = k.clone(), v.clone()
    k2[..., -2:, :] += 5.0
    v2[..., -2:, :] -= 3.0
    out_b = attn(q, k2, v2, mask)

    # positions 0..3 only attend to keys 0..3 -> must be bit-identical
    assert torch.allclose(out_a[..., :4, :], out_b[..., :4, :], atol=0.0)
    # the final positions do see the change, proving the perturbation was real
    assert not torch.allclose(out_a[..., -1, :], out_b[..., -1, :])


def test_decoder_ignores_future_target_tokens():
    """End-to-end: the decoder's logits at step t depend only on targets < t."""
    cfg = TransformerConfig(
        src_vocab_size=40, tgt_vocab_size=50, d_model=32, n_heads=4, n_layers=2,
        d_ff=64, dropout=0.0, max_len=32,
    )
    torch.manual_seed(7)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 40, (2, 9))
    tgt = torch.randint(4, 50, (2, 7))

    logits_a = model(src, tgt)

    tgt_b = tgt.clone()
    tgt_b[:, 4:] = torch.randint(4, 50, tgt_b[:, 4:].shape)  # rewrite the future
    logits_b = model(src, tgt_b)

    assert torch.allclose(logits_a[:, :4], logits_b[:, :4], atol=1e-6)
    assert not torch.allclose(logits_a[:, 4:], logits_b[:, 4:])


def test_target_mask_combines_padding_and_causality():
    tgt = torch.tensor([[1, 5, 6, 0, 0], [1, 7, 0, 0, 0]])
    mask = make_tgt_mask(tgt, pad_idx=0)
    assert mask.shape == (2, 1, 5, 5)
    # column 2 is padding for the first row? no: token at pos 2 is 6, so pad starts at 3
    assert bool(mask[0, 0, 0, 4]) is True   # causal
    assert bool(mask[1, 0, 0, 2]) is True   # padded key in row 1
    # self position of a real token is never masked
    assert bool(mask[0, 0, 2, 2]) is False


# --------------------------------------------------------------------------------------
# permutation equivariance without positional encoding
# --------------------------------------------------------------------------------------
def test_self_attention_is_permutation_equivariant_without_pe():
    """Multi-head self-attention alone is equivariant to input order (error < 1e-5)."""
    torch.manual_seed(0)
    mha = MultiHeadAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(2, 9, 32)
    perm = torch.randperm(9)

    out_plain = mha(x, x, x)
    out_perm = mha(x[:, perm], x[:, perm], x[:, perm])
    assert (out_plain[:, perm] - out_perm).abs().max().item() < 1e-5


def test_encoder_without_pos_encoding_is_permutation_equivariant():
    """With use_pos_encoding=False the whole encoder is order-blind (T2 behaviour)."""
    cfg = TransformerConfig(
        src_vocab_size=60, tgt_vocab_size=60, d_model=32, n_heads=4, n_layers=2,
        d_ff=64, dropout=0.0, max_len=32, use_pos_encoding=False,
    )
    torch.manual_seed(3)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 60, (1, 8))
    perm = torch.randperm(8)
    mask = (src == cfg.pad_idx).unsqueeze(1).unsqueeze(2)

    memory_a = model.encode(src, mask)
    memory_b = model.encode(src[:, perm], mask)
    assert (memory_a[:, perm] - memory_b).abs().max().item() < 1e-5


def test_encoder_with_pos_encoding_is_order_sensitive():
    """Sanity check on the converse: with PE the encoder output *does* change."""
    cfg = TransformerConfig(
        src_vocab_size=60, tgt_vocab_size=60, d_model=32, n_heads=4, n_layers=2,
        d_ff=64, dropout=0.0, max_len=32, use_pos_encoding=True,
    )
    torch.manual_seed(3)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 60, (1, 8))
    perm = torch.randperm(8)
    mask = (src == cfg.pad_idx).unsqueeze(1).unsqueeze(2)
    memory_a = model.encode(src, mask)
    memory_b = model.encode(src[:, perm], mask)
    assert (memory_a[:, perm] - memory_b).abs().max().item() > 1e-3


# --------------------------------------------------------------------------------------
# scaling factor variance
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("d_k", [64, 256, 1024])
def test_unscaled_dot_product_variance_grows_with_d_k(d_k):
    torch.manual_seed(0)
    n = 4000
    q = torch.randn(n, d_k)
    k = torch.randn(n, d_k)
    scores = dot_product_scores(q.unsqueeze(0), k.unsqueeze(0), use_scale=False)
    assert abs(scores.var().item() - d_k) / d_k < 0.15


@pytest.mark.parametrize("d_k", [64, 256, 1024])
def test_scaled_dot_product_variance_is_close_to_one(d_k):
    torch.manual_seed(0)
    n = 4000
    q = torch.randn(n, d_k)
    k = torch.randn(n, d_k)
    scores = dot_product_scores(q.unsqueeze(0), k.unsqueeze(0), use_scale=True)
    assert abs(scores.var().item() - 1.0) < 0.15


def test_use_scale_flag_divides_by_sqrt_dk():
    torch.manual_seed(0)
    q, k = torch.randn(2, 4, 5, 16), torch.randn(2, 4, 5, 16)
    raw = dot_product_scores(q, k, use_scale=False)
    scaled = dot_product_scores(q, k, use_scale=True)
    assert torch.allclose(raw / math.sqrt(16), scaled, atol=1e-6)


# --------------------------------------------------------------------------------------
# multi-head plumbing
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
def test_multi_head_shapes_and_gradients(n_heads):
    torch.manual_seed(0)
    mha = MultiHeadAttention(d_model=32, n_heads=n_heads, dropout=0.0)
    x = torch.randn(3, 7, 32, requires_grad=True)
    out, attn = mha(x, x, x, mask=None, return_attn=True)
    assert out.shape == (3, 7, 32)
    assert attn.shape == (3, n_heads, 7, 7)
    # attention rows must sum to 1
    assert torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1)), atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in mha.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(param.grad).all()


def test_head_count_preserves_parameter_count():
    """Splitting d_model differently must not change the number of parameters."""
    counts = [
        sum(p.numel() for p in MultiHeadAttention(64, h, dropout=0.0).parameters())
        for h in (1, 2, 4, 8)
    ]
    assert len(set(counts)) == 1


def test_multi_head_rejects_indivisible_d_model():
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=30, n_heads=4)


def test_attention_mask_broadcast_over_heads_and_queries():
    """A (B,1,1,Lk) padding mask must broadcast across heads and query positions."""
    torch.manual_seed(0)
    B, H, L = 2, 4, 5
    attn = ScaledDotProductAttention(dropout=0.0)
    q, k, v = torch.randn(B, H, L, 8), torch.randn(B, H, L, 8), torch.randn(B, H, L, 8)
    mask = torch.zeros(B, 1, 1, L, dtype=torch.bool)
    mask[0, 0, 0, 3:] = True  # first sample ignores keys 3,4

    out, weights = attn(q, k, v, mask, return_attn=True)
    assert weights.shape == (B, H, L, L)
    assert torch.all(weights[0, :, :, 3:] == 0.0)
    assert torch.all(weights[1] > 0.0)
    assert torch.isfinite(out).all()


def test_fully_masked_row_produces_no_nan():
    attn = ScaledDotProductAttention(dropout=0.0)
    q, k, v = torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4)
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    out = attn(q, k, v, mask)
    assert torch.isfinite(out).all()
