"""Placement presets and the matched-parameter-budget table (offline, tiny BERT)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import count_parameters, freeze_parameters, inject_lora  # noqa: E402
from src.model import PLACEMENTS, resolve_targets  # noqa: E402

transformers = pytest.importorskip("transformers")


def tiny_bert(hidden=32, layers=2, heads=4):
    cfg = transformers.BertConfig(
        vocab_size=128,
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        intermediate_size=hidden * 4,
        max_position_embeddings=64,
        num_labels=2,
    )
    return transformers.BertForSequenceClassification(cfg)


def injected_count(placement: str, layers=2) -> int:
    model = tiny_bert(layers=layers)
    return len(inject_lora(model, resolve_targets(placement), r=4, alpha=8.0))


@pytest.mark.parametrize(
    "placement,layer_multiplier",
    [
        ("q", 1),
        ("k", 1),
        ("v", 1),
        ("o", 1),
        ("qk", 2),
        ("qv", 2),
        ("qkv", 3),
        ("qkvo", 4),
        ("mlp", 2),
        ("all", 6),
    ],
)
def test_placement_hits_expected_module_count(placement, layer_multiplier):
    assert injected_count(placement) == layer_multiplier * 2  # 2 encoder layers


def test_mlp_excludes_attention_output_dense():
    model = tiny_bert()
    names = inject_lora(model, resolve_targets("mlp"), r=4, alpha=8.0)
    assert not any("attention.output.dense" in n for n in names)
    assert sum("intermediate.dense" in n for n in names) == 2
    assert sum(n.endswith("layer.0.output.dense") for n in names) == 1


def test_unknown_placement_raises():
    with pytest.raises(ValueError, match="unknown placement"):
        resolve_targets("nope")


def test_resolve_targets_accepts_explicit_list():
    assert resolve_targets(["attention.self.query"]) == ["attention.self.query"]


def test_lora_params_scale_with_rank():
    def lora_count(r):
        model = tiny_bert(hidden=32, layers=2)
        inject_lora(model, resolve_targets("qv"), r=r, alpha=2 * r)
        freeze_parameters(model)
        return count_parameters(model)["lora"]

    # per wrapped layer: A is r*32, B is 32*r -> 64r; 4 wrapped layers in qv/2-layers
    assert lora_count(2) == 4 * 64 * 2
    assert lora_count(8) == 4 * 64 * 8


def test_placement_budget_can_be_matched_by_rank():
    """The fairness check behind the placement ablation: match parameter budgets."""

    def lora_params(placement, r, hidden=32, layers=2):
        model = tiny_bert(hidden=hidden, layers=layers)
        inject_lora(model, resolve_targets(placement), r=r, alpha=2 * r)
        freeze_parameters(model)
        return count_parameters(model)["lora"]

    # qv r=8 and qkvo r=4 buy the same budget: twice the layers at half the rank
    assert lora_params("qv", 8) == lora_params("qkvo", 4)
    # MLP layers are 4x wider (intermediate = 4 * hidden), so a smaller rank buys the
    # same budget; the exact value is measured, not assumed.
    mlp_budget = lora_params("mlp", 4)
    assert mlp_budget == 4 * (4 * 32 + 4 * 128)  # 4 modules x (A: r*32, B: 128*r)
    assert lora_params("all", 4) == lora_params("qkvo", 4) + mlp_budget


def test_forward_runs_with_lora_and_returns_logits():
    import torch as T

    model = tiny_bert()
    inject_lora(model, resolve_targets("all"), r=4, alpha=8.0)
    freeze_parameters(model)
    out = model(
        input_ids=T.randint(0, 128, (2, 8)),
        attention_mask=T.ones(2, 8, dtype=T.long),
    )
    assert out.logits.shape == (2, 2)
    assert isinstance(model.bert.encoder.layer[0].attention.self.query, nn.Module)
