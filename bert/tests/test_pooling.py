"""Pooling correctness: [CLS] vs masked mean, and the head that consumes them."""

from __future__ import annotations

import pytest
import torch

from src.classifier import ClassificationHead, pool_hidden_states


def _hidden(batch=2, length=6, width=4) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, length, width)


# --------------------------------------------------------------------------------------
# [CLS]
# --------------------------------------------------------------------------------------
def test_cls_pooling_takes_position_zero():
    hidden = _hidden()
    pooled = pool_hidden_states(hidden, None, "cls")
    assert pooled.shape == (2, 4)
    assert torch.equal(pooled, hidden[:, 0])


def test_cls_pooling_ignores_attention_mask():
    hidden = _hidden()
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    assert torch.equal(
        pool_hidden_states(hidden, mask, "cls"), pool_hidden_states(hidden, None, "cls")
    )


# --------------------------------------------------------------------------------------
# mean
# --------------------------------------------------------------------------------------
def test_mean_pooling_without_mask_averages_everything():
    hidden = _hidden()
    pooled = pool_hidden_states(hidden, None, "mean")
    assert torch.allclose(pooled, hidden.mean(dim=1))


def test_mean_pooling_excludes_padding():
    """Padding tokens contribute zeros and their count must not enter the divisor."""
    hidden = _hidden()
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    pooled = pool_hidden_states(hidden, mask, "mean")

    assert torch.allclose(pooled[0], hidden[0].mean(dim=0))
    assert torch.allclose(pooled[1], hidden[1, :3].mean(dim=0))
    # the padding rows must not change the result even if they are huge
    polluted = hidden.clone()
    polluted[1, 3:] = 1e6
    assert torch.allclose(pool_hidden_states(polluted, mask, "mean"), pooled)


def test_mean_pooling_differs_from_naive_average_when_padded():
    """Guard against the classic bug: plain ``hidden.mean(1)`` on a padded batch."""
    hidden = _hidden()
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    masked = pool_hidden_states(hidden, mask, "mean")
    naive = hidden.mean(dim=1)
    assert not torch.allclose(masked[1], naive[1])
    assert torch.allclose(masked[0], naive[0])


def test_mean_pooling_single_token_equals_that_token():
    hidden = _hidden(length=3)
    mask = torch.tensor([[1, 0, 0], [0, 1, 0]])
    pooled = pool_hidden_states(hidden, mask, "mean")
    assert torch.allclose(pooled[0], hidden[0, 0])
    assert torch.allclose(pooled[1], hidden[1, 1])


def test_mean_pooling_is_permutation_invariant_and_length_scaled():
    hidden = _hidden(length=4)
    doubled = torch.cat([hidden, hidden], dim=1)
    mask = torch.ones(2, 8)
    assert torch.allclose(
        pool_hidden_states(doubled, mask, "mean"), pool_hidden_states(hidden, None, "mean")
    )


def test_mean_pooling_all_padding_is_finite():
    """A fully masked row must not divide by zero (clamp in the denominator)."""
    hidden = _hidden()
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]])
    pooled = pool_hidden_states(hidden, mask, "mean")
    assert torch.isfinite(pooled).all()


def test_invalid_pooling_name_raises():
    with pytest.raises(ValueError, match="pooling must be one of"):
        pool_hidden_states(_hidden(), None, "max")


# --------------------------------------------------------------------------------------
# head
# --------------------------------------------------------------------------------------
def test_head_output_shape_and_param_count():
    head = ClassificationHead(hidden_size=768, num_labels=2, dropout=0.0)
    assert head.dense is None
    assert sum(p.numel() for p in head.parameters()) == 768 * 2 + 2
    assert head(torch.randn(5, 768)).shape == (5, 2)


def test_head_is_linear_when_no_hidden_dim():
    head = ClassificationHead(hidden_size=8, num_labels=2, dropout=0.0)
    x = torch.randn(3, 8)
    expected = x @ head.out_proj.weight.T + head.out_proj.bias
    assert torch.allclose(head(x), expected, atol=1e-6)


def test_head_with_hidden_dim_uses_tanh_bottleneck():
    head = ClassificationHead(hidden_size=16, num_labels=3, dropout=0.0, hidden_dim=8)
    assert head.out_proj.out_features == 3
    x = torch.randn(4, 16)
    expected = torch.tanh(head.dense(x)) @ head.out_proj.weight.T + head.out_proj.bias
    assert torch.allclose(head(x), expected, atol=1e-6)


def test_head_dropout_active_in_train_and_off_in_eval():
    head = ClassificationHead(hidden_size=64, num_labels=2, dropout=0.5)
    x = torch.ones(64, 64)
    head.train()
    out_train_a = head(x)
    out_train_b = head(x)
    assert not torch.allclose(out_train_a, out_train_b)
    head.eval()
    assert torch.allclose(head(x), head(x))
