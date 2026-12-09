"""Freeze policies (B2 / B3 / B4): exact ``requires_grad`` sets and parameter counts."""

from __future__ import annotations

import pytest
import torch

from src.classifier import (
    BertClassifier,
    freeze_all_backbone,
    unfreeze_all,
    unfreeze_last_k_layers,
)
from src.metrics import count_parameters, trainable_parameter_names


def _numel(module) -> int:
    return sum(p.numel() for p in module.parameters())


def _reset(model) -> None:
    """Unfreeze everything so each test starts from the same state."""
    unfreeze_all(model)


# --------------------------------------------------------------------------------------
# structure of the model itself
# --------------------------------------------------------------------------------------
def test_no_pooler_parameters(tiny_model):
    """The HF pooler is dropped; ``total = backbone + head`` must hold exactly."""
    names = [n for n, _ in tiny_model.named_parameters()]
    assert not any("pooler" in n for n in names)
    total = _numel(tiny_model)
    assert total == _numel(tiny_model.backbone) + _numel(tiny_model.head)


def test_default_model_is_fully_trainable(tiny_model):
    _reset(tiny_model)
    counts = count_parameters(tiny_model)
    assert counts["trainable_params"] == counts["total_params"]
    assert counts["frozen_params"] == 0


# --------------------------------------------------------------------------------------
# B2 — head only
# --------------------------------------------------------------------------------------
def test_b2_freeze_all_backbone(tiny_model):
    _reset(tiny_model)
    freeze_all_backbone(tiny_model)

    names = trainable_parameter_names(tiny_model)
    assert names == ["head.out_proj.bias", "head.out_proj.weight"]
    assert all(not p.requires_grad for p in tiny_model.backbone.parameters())

    counts = count_parameters(tiny_model)
    assert counts["trainable_params"] == _numel(tiny_model.head)
    assert counts["frozen_params"] == _numel(tiny_model.backbone)
    assert counts["trainable_params"] + counts["frozen_params"] == counts["total_params"]


def test_b2_bert_base_parameter_count(hf_model):
    """End-to-end check against the real checkpoint: head = 769*2 + 2 = 1540 -> 1538."""
    model = BertClassifier()
    freeze_all_backbone(model)
    counts = count_parameters(model)
    assert counts["trainable_params"] == 768 * 2 + 2  # 1538
    assert counts["total_params"] == 108_893_186
    assert counts["trainable_ratio"] < 1e-4


# --------------------------------------------------------------------------------------
# B3 — last k layers
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_b3_matches_expected_trainable_set(tiny_model, k):
    _reset(tiny_model)
    n_layers = tiny_model.num_layers()
    unfreeze_last_k_layers(tiny_model, k=k)

    expected = _numel(tiny_model.head)
    for idx in range(n_layers - k, n_layers):
        expected += _numel(tiny_model.layers[idx])

    counts = count_parameters(tiny_model)
    assert counts["trainable_params"] == expected
    # every frozen block must be exactly the earlier layers + embeddings
    assert not any(p.requires_grad for p in tiny_model.backbone.embeddings.parameters())
    for idx in range(n_layers - k):
        assert all(not p.requires_grad for p in tiny_model.layers[idx].parameters())
    for idx in range(n_layers - k, n_layers):
        assert all(p.requires_grad for p in tiny_model.layers[idx].parameters())


def test_b3_parameter_names_are_exactly_last_two_layers_plus_head(tiny_model):
    _reset(tiny_model)
    unfreeze_last_k_layers(tiny_model, k=2)
    names = trainable_parameter_names(tiny_model)
    allowed_prefixes = (
        "backbone.encoder.layer.1.",
        "backbone.encoder.layer.2.",
        "head.",
    )
    assert all(n.startswith(allowed_prefixes) for n in names), [
        n for n in names if not n.startswith(allowed_prefixes)
    ]
    # nothing from layer 0 or the embeddings
    assert not any("encoder.layer.0" in n or "embeddings" in n for n in names)


def test_b3_k_zero_is_head_only(tiny_model):
    _reset(tiny_model)
    unfreeze_last_k_layers(tiny_model, k=0)
    assert trainable_parameter_names(tiny_model) == ["head.out_proj.bias", "head.out_proj.weight"]
    assert count_parameters(tiny_model)["trainable_params"] == _numel(tiny_model.head)


def test_b3_k_equal_num_layers_is_full_model(tiny_model):
    _reset(tiny_model)
    unfreeze_last_k_layers(tiny_model, k=tiny_model.num_layers())
    counts = count_parameters(tiny_model)
    # embeddings stay frozen by design, so this is layers+head, not everything
    assert counts["trainable_params"] == counts["total_params"] - _numel(
        tiny_model.backbone.embeddings
    )


def test_b3_bert_base_parameter_count():
    """12 layers x 7,087,872 + head 1,538 = 14,177,282 trainable parameters."""
    model = BertClassifier()
    unfreeze_last_k_layers(model, k=2)
    counts = count_parameters(model)
    per_layer = _numel(model.layers[0])
    assert per_layer == 7_087_872
    assert counts["trainable_params"] == 2 * per_layer + (768 * 2 + 2)
    assert counts["trainable_params"] == 14_177_282


def test_unfreeze_last_k_rejects_negative_k(tiny_model):
    with pytest.raises(ValueError, match="k must be >= 0"):
        unfreeze_last_k_layers(tiny_model, k=-1)


# --------------------------------------------------------------------------------------
# B4 — everything, and gradients only reach the intended parameters
# --------------------------------------------------------------------------------------
def test_b4_unfreeze_all(tiny_model):
    _reset(tiny_model)
    freeze_all_backbone(tiny_model)
    unfreeze_all(tiny_model)
    counts = count_parameters(tiny_model)
    assert counts["trainable_params"] == counts["total_params"]
    assert all(p.requires_grad for p in tiny_model.parameters())


def test_frozen_parameters_receive_no_grad(tiny_model):
    """Backward must produce grads on the head only under the B2 policy."""
    _reset(tiny_model)
    freeze_all_backbone(tiny_model)
    input_ids = torch.randint(0, tiny_model.backbone.embeddings.vocab_size, (2, 5))
    attention_mask = torch.ones_like(input_ids)
    logits = tiny_model(input_ids, attention_mask)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()

    assert all(p.grad is None for p in tiny_model.backbone.parameters())
    assert tiny_model.head.out_proj.weight.grad is not None
    assert tiny_model.head.out_proj.weight.grad.abs().sum() > 0


def test_last_k_layers_receive_grad_but_earlier_layers_do_not(tiny_model):
    _reset(tiny_model)
    unfreeze_last_k_layers(tiny_model, k=1)
    n_layers = tiny_model.num_layers()
    input_ids = torch.randint(0, tiny_model.backbone.embeddings.vocab_size, (2, 5))
    logits = tiny_model(input_ids, torch.ones_like(input_ids))
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 0])).backward()

    assert all(p.grad is None for p in tiny_model.layers[0].parameters())
    last_layer_grads = [p.grad for p in tiny_model.layers[n_layers - 1].parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in last_layer_grads)
