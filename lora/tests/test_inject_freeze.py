"""inject_lora / freeze_parameters / save_adapter / merge_all_lora behaviour.

These run on a tiny local stack (no network) so the suite stays fast and offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import (  # noqa: E402
    LoRALinear,
    adapter_size_kb,
    count_parameters,
    freeze_parameters,
    get_lora_modules,
    inject_lora,
    load_adapter,
    merge_all_lora,
    save_adapter,
    unmerge_all_lora,
)


class FakeBertish(nn.Module):
    """Mimics BERT's module naming closely enough for the suffix matching logic."""

    def __init__(self, hidden=32, layers=2):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList()
        for _ in range(layers):
            layer = nn.Module()
            attn_self = nn.Module()
            attn_self.query = nn.Linear(hidden, hidden)
            attn_self.key = nn.Linear(hidden, hidden)
            attn_self.value = nn.Linear(hidden, hidden)
            attn_out = nn.Module()
            attn_out.dense = nn.Linear(hidden, hidden)
            attn = nn.Module()
            attn.self = attn_self
            attn.output = attn_out
            inter = nn.Module()
            inter.dense = nn.Linear(hidden, hidden * 2)
            out = nn.Module()
            out.dense = nn.Linear(hidden * 2, hidden)
            layer.attention = attn
            layer.intermediate = inter
            layer.output = out
            self.encoder.layer.append(layer)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, x):
        for layer in self.encoder.layer:
            q = layer.attention.self.query(x)
            k = layer.attention.self.key(x)
            v = layer.attention.self.value(x)
            x = x + layer.attention.output.dense(q * k + v)
            x = x + layer.output.dense(torch.relu(layer.intermediate.dense(x)))
        return self.classifier(x)


ATTN_SUFFIXES = ["attention.self.query", "attention.self.key",
                 "attention.self.value", "attention.output.dense"]
MLP_SUFFIXES = ["intermediate.dense", r"re:encoder\.layer\.\d+\.output\.dense$"]


def test_inject_replaces_matching_linears_only():
    model = FakeBertish()
    injected = inject_lora(model, ["attention.self.query", "attention.self.value"], r=4, alpha=8.0)
    assert len(injected) == 4  # 2 layers x (query, value)
    assert all(isinstance(model.get_submodule(n), LoRALinear) for n in injected)
    # untouched modules stay plain
    assert isinstance(model.encoder.layer[0].attention.self.key, nn.Linear)
    assert not isinstance(model.encoder.layer[0].attention.self.key, LoRALinear)


def test_inject_is_idempotent_on_already_wrapped_layers():
    model = FakeBertish()
    first = inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    second = inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    assert len(first) == 2 and len(second) == 0
    assert isinstance(model.encoder.layer[0].attention.self.query, LoRALinear)


def test_inject_preserves_original_weights_exactly():
    model = FakeBertish()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    wrapped = model.encoder.layer[0].attention.self.query
    assert torch.equal(
        wrapped.base.weight, before["encoder.layer.0.attention.self.query.weight"]
    )
    assert torch.equal(
        wrapped.base.bias, before["encoder.layer.0.attention.self.query.bias"]
    )


def test_mlp_regex_does_not_swallow_attention_output_dense():
    model = FakeBertish()
    injected = inject_lora(model, MLP_SUFFIXES, r=4, alpha=8.0)
    names = set(injected)
    assert "encoder.layer.0.attention.output.dense" not in names
    assert "encoder.layer.0.output.dense" in names
    assert len(names) == 4  # 2 layers x (intermediate, output)


def test_inject_all_covers_every_linear_per_layer():
    model = FakeBertish()
    injected = inject_lora(model, ATTN_SUFFIXES + MLP_SUFFIXES, r=4, alpha=8.0)
    # per layer: Q, K, V, attention-output-dense, intermediate-dense, output-dense = 6
    assert len(injected) == 12
    assert len(set(injected)) == len(injected)


def test_inject_returns_empty_for_no_targets():
    model = FakeBertish()
    assert inject_lora(model, [], r=4, alpha=8.0) == []
    assert list(get_lora_modules(model)) == []


# --------------------------------------------------------------------------------------
# freezing
# --------------------------------------------------------------------------------------
def test_freeze_keeps_only_lora_and_head_trainable():
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    trainable = freeze_parameters(model, train_bias="none")

    for name, param in model.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        is_head = name.startswith("classifier")
        assert param.requires_grad == (is_lora or is_head), name

    assert any("classifier" in n for n in trainable)
    assert not any("attention.self.query.base.weight" in n for n in trainable)


def test_freeze_without_head_prefix_freezes_head():
    """The footgun: forgetting the classifier leaves the randomly-initialised head frozen."""
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    freeze_parameters(model, train_bias="none", keep_trainable_prefixes=())
    assert model.classifier.weight.requires_grad is False


def test_train_bias_all_keeps_every_bias_trainable():
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    freeze_parameters(model, train_bias="all")
    biases = [(n, p) for n, p in model.named_parameters() if n.endswith("bias")]
    assert biases
    assert all(p.requires_grad for _, p in biases)


def test_train_bias_lora_only_keeps_wrapped_biases():
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    freeze_parameters(model, train_bias="lora")
    assert model.encoder.layer[0].attention.self.query.base.bias.requires_grad is True
    assert model.encoder.layer[0].attention.self.key.bias.requires_grad is False


def test_freeze_rejects_unknown_bias_mode():
    with pytest.raises(ValueError):
        freeze_parameters(FakeBertish(), train_bias="some")


# --------------------------------------------------------------------------------------
# parameter counting
# --------------------------------------------------------------------------------------
def test_count_parameters_split():
    model = FakeBertish(hidden=32, layers=2)
    inject_lora(model, ["attention.self.query", "attention.self.value"], r=4, alpha=8.0)
    freeze_parameters(model, train_bias="none")
    stats = count_parameters(model)

    assert stats["total"] == sum(p.numel() for p in model.parameters())
    assert stats["lora"] == 4 * (4 * 32 + 32 * 4)  # 4 wrapped layers, r=4, 32x32 -> 256 each
    assert stats["trainable"] == stats["lora"] + model.classifier.weight.numel() + 2
    assert 0 < stats["lora_ratio"] < 0.1


# --------------------------------------------------------------------------------------
# save / load adapter round trip
# --------------------------------------------------------------------------------------
def test_save_load_adapter_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = FakeBertish()
    inject_lora(model, ["attention.self.query", "attention.self.value"], r=4, alpha=8.0,
                init_mode="both_random")
    x = torch.randn(3, 32)
    reference = model(x).detach().clone()

    path = save_adapter(model, tmp_path / "adapter.pt")
    assert path.exists()
    assert adapter_size_kb(path) < 500

    # scramble the model's adapter weights, then restore from disk
    with torch.no_grad():
        for _, mod in get_lora_modules(model):
            mod.lora_A.normal_(0, 1.0)
            mod.lora_B.normal_(0, 1.0)
    assert not torch.allclose(model(x), reference)

    info = load_adapter(model, path)
    assert len(info["loaded"]) == 8  # 4 wrapped layers x (A, B)
    assert torch.allclose(model(x), reference, atol=1e-6)


def test_save_adapter_ignores_base_weights(tmp_path):
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    path = save_adapter(model, tmp_path / "a.pt")
    ckpt = torch.load(path, weights_only=False)
    assert all("lora_" in k for k in ckpt["state"])
    assert ckpt["meta"]["r"] == 4 and ckpt["meta"]["num_injected"] == 2
    assert len(ckpt["state"]) == 4


def test_save_adapter_raises_without_lora(tmp_path):
    with pytest.raises(ValueError):
        save_adapter(FakeBertish(), tmp_path / "x.pt")


def test_load_adapter_detects_shape_mismatch(tmp_path):
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    path = save_adapter(model, tmp_path / "a.pt")

    other = FakeBertish()
    inject_lora(other, ["attention.self.query"], r=8, alpha=16.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_adapter(other, path)


def test_load_adapter_raises_on_unknown_target_modules(tmp_path):
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0)
    path = save_adapter(model, tmp_path / "a.pt")

    plain = FakeBertish()  # nothing injected -> every key unknown
    with pytest.raises(KeyError):
        load_adapter(plain, path)


# --------------------------------------------------------------------------------------
# merge helpers at model level
# --------------------------------------------------------------------------------------
def test_merge_all_and_unmerge_all_are_lossless():
    torch.manual_seed(0)
    model = FakeBertish()
    inject_lora(model, ATTN_SUFFIXES, r=4, alpha=8.0, init_mode="both_random")
    x = torch.randn(4, 32)
    before = model(x).detach().clone()

    assert merge_all_lora(model) == 8
    merged_out = model(x).detach()
    assert (merged_out - before).abs().max().item() < 1e-5

    # merging again must not change anything
    assert merge_all_lora(model) == 0
    assert (model(x).detach() - before).abs().max().item() < 1e-5

    assert unmerge_all_lora(model) == 8
    assert (model(x).detach() - before).abs().max().item() < 1e-5
    assert unmerge_all_lora(model) == 0


def test_merged_flag_blocks_lora_branch():
    model = FakeBertish()
    inject_lora(model, ["attention.self.query"], r=4, alpha=8.0, init_mode="both_random")
    mod = model.encoder.layer[0].attention.self.query
    merge_all_lora(model)
    x = torch.randn(2, 32)
    assert torch.allclose(mod(x), mod.base(x))
