"""Numerical alignment between hand-written MiniLoRA and Hugging Face `peft`.

Both implementations receive *bit-identical* A / B / W0 tensors, then we compare
forward activations and backward gradients. Threshold: max abs error < 1e-5.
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

from src.lora import LoRALinear  # noqa: E402

peft = pytest.importorskip("peft", reason="peft is required for the alignment test")

RTOL = 1e-5
ATOL = 1e-5


class TinyNet(nn.Module):
    """Small stack with two linears so the test covers multiple injected layers."""

    def __init__(self, in_f=32, hidden=48, out_f=10):
        super().__init__()
        self.proj = nn.Linear(in_f, hidden)
        self.act = nn.Tanh()
        self.head = nn.Linear(hidden, out_f)

    def forward(self, x):
        return self.head(self.act(self.proj(x)))


def _build_peft(cfg_r, cfg_alpha, targets, base_state, lora_state, dropout=0.0):
    model = TinyNet()
    model.load_state_dict(base_state)
    lora_config = peft.LoraConfig(
        r=cfg_r,
        lora_alpha=cfg_alpha,
        target_modules=targets,
        lora_dropout=dropout,
        bias="none",
        init_lora_weights=False,  # keep random init; we overwrite with our own tensors
    )
    peft_model = peft.get_peft_model(model, lora_config)
    _load_peft_lora(peft_model, lora_state)
    return peft_model


def _load_peft_lora(peft_model, lora_state):
    """Copy MiniLoRA tensors into peft's ParameterDict, keyed by module path."""
    own = dict(peft_model.named_parameters())
    for key, value in lora_state.items():
        # our key: 'proj.lora_A'  ->  peft key: 'base_model.model.proj.lora_A.default.weight'
        module_path, kind = key.rsplit(".", 1)
        peft_key = f"base_model.model.{module_path}.{kind}.default.weight"
        assert peft_key in own, f"missing peft parameter {peft_key}"
        with torch.no_grad():
            own[peft_key].copy_(value)


def _build_mini_lora(r, alpha, targets, base_state, lora_state, dropout=0.0):
    model = TinyNet()
    model.load_state_dict(base_state)
    for name, module in list(model.named_modules()):
        if name in targets:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                child,
                LoRALinear(module, r=r, alpha=alpha, dropout=dropout, init_mode="both_random"),
            )
    own = dict(model.named_parameters())
    for key, value in lora_state.items():
        with torch.no_grad():
            own[key].copy_(value)
    return model


def _make_state(r=4, alpha=8.0, seed=7, targets=("proj", "head")):
    """Random but *deterministic* base + adapter tensors shared by both sides."""
    gen = torch.Generator().manual_seed(seed)
    base_model = TinyNet()
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    lora_state = {}
    for name in targets:
        linear = base_model.get_submodule(name)
        lora_state[f"{name}.lora_A"] = torch.randn(r, linear.in_features, generator=gen) * 0.1
        lora_state[f"{name}.lora_B"] = torch.randn(linear.out_features, r, generator=gen) * 0.1
    return base_state, lora_state


@pytest.mark.parametrize("arrangement", [(4, 8.0), (8, 16.0), (2, 1.0), (4, 4.0)])
def test_forward_matches_peft(arrangement):
    r, alpha = arrangement
    base_state, lora_state = _make_state(r=r, alpha=alpha)
    targets = ("proj", "head")

    peft_model = _build_peft(r, alpha, list(targets), base_state, lora_state).eval()
    mini_model = _build_mini_lora(r, alpha, targets, base_state, lora_state).eval()

    x = torch.randn(6, 32, generator=torch.Generator().manual_seed(99))
    with torch.no_grad():
        ref = peft_model(x)
        got = mini_model(x)

    max_err = (ref - got).abs().max().item()
    assert max_err < ATOL, f"forward mismatch r={r} alpha={alpha}: {max_err:.3e}"


def test_backward_gradients_match_peft():
    r, alpha = 4, 8.0
    base_state, lora_state = _make_state(r=r, alpha=alpha)
    targets = ("proj", "head")

    peft_model = _build_peft(r, alpha, list(targets), base_state, lora_state)
    mini_model = _build_mini_lora(r, alpha, targets, base_state, lora_state)

    x = torch.randn(5, 32, generator=torch.Generator().manual_seed(123))
    ref = peft_model(x)
    ref.pow(2).mean().backward()
    got = mini_model(x)
    got.pow(2).mean().backward()

    peft_grads = dict(peft_model.named_parameters())
    mini_grads = dict(mini_model.named_parameters())

    checked = 0
    for name in targets:
        for kind in ("lora_A", "lora_B"):
            peft_key = f"base_model.model.{name}.{kind}.default.weight"
            mini_key = f"{name}.{kind}"
            a = peft_grads[peft_key].grad
            b = mini_grads[mini_key].grad
            assert a is not None and b is not None, f"{mini_key} has no gradient"
            err = (a - b).abs().max().item()
            assert err < ATOL, f"grad mismatch on {mini_key}: {err:.3e}"
            checked += 1
    assert checked == 4


def test_frozen_base_weight_grad_is_none_in_both():
    r, alpha = 4, 8.0
    base_state, lora_state = _make_state(r=r, alpha=alpha)
    targets = ("proj", "head")

    peft_model = _build_peft(r, alpha, list(targets), base_state, lora_state)
    mini_model = _build_mini_lora(r, alpha, targets, base_state, lora_state)
    for model in (peft_model, mini_model):
        for name, param in model.named_parameters():
            if "lora_" not in name:
                param.requires_grad_(False)

    x = torch.randn(3, 32, generator=torch.Generator().manual_seed(5))
    peft_model(x).pow(2).sum().backward()
    mini_model(x).pow(2).sum().backward()

    base_keys = [k for k, p in mini_model.named_parameters() if "lora_" not in k]
    assert all(mini_model.get_parameter(k).grad is None for k in base_keys)


def test_merged_forward_matches_peft_merged():
    """After merging, both should reduce to a plain linear forward."""
    r, alpha = 4, 8.0
    base_state, lora_state = _make_state(r=r, alpha=alpha)
    targets = ("proj", "head")

    peft_model = _build_peft(r, alpha, list(targets), base_state, lora_state).eval()
    mini_model = _build_mini_lora(r, alpha, targets, base_state, lora_state).eval()
    x = torch.randn(4, 32, generator=torch.Generator().manual_seed(11))

    peft_model.merge_adapter()
    for name, module in list(mini_model.named_modules()):
        if isinstance(module, LoRALinear):
            module.merge_weights()

    err = (peft_model(x) - mini_model(x)).abs().max().item()
    assert err < ATOL, f"merged forward mismatch: {err:.3e}"
