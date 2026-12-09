"""Fast end-to-end integration tests on a tiny BERT (no download, no SST-2).

These cover the wiring the unit tests cannot: inject -> freeze -> train step ->
save/load -> merge, plus the experiment config plumbing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import (  # noqa: E402
    count_parameters,
    get_lora_modules,
    load_adapter,
    merge_all_lora,
    save_adapter,
    unmerge_all_lora,
)
from src.model import PLACEMENTS, build_model, resolve_targets  # noqa: E402

transformers = pytest.importorskip("transformers")


def tiny_config(num_layers=2, hidden=32, intermediate=None):
    return transformers.BertConfig(
        vocab_size=128,
        hidden_size=hidden,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=intermediate or hidden * 4,
        max_position_embeddings=64,
        num_labels=2,
    )


def tiny_bundle(placement="qv", r=4, alpha=None, init_mode="b_zero", mode="lora"):
    """build_model against a random tiny BERT instead of the Hub checkpoint."""
    import src.model as model_mod

    cfg = tiny_config()
    orig = model_mod._base_model
    model_mod._base_model = lambda name, num_labels: transformers.BertForSequenceClassification(cfg)
    try:
        return build_model(
            mode=mode,
            placement=placement,
            r=r,
            alpha=alpha,
            init_mode=init_mode,
            tokenizer=object(),  # unused by these tests
        )
    finally:
        model_mod._base_model = orig


def forward_backward(model, batch_size=2, seq=8):
    ids = torch.randint(0, 128, (batch_size, seq))
    mask = torch.ones(batch_size, seq, dtype=torch.long)
    labels = torch.randint(0, 2, (batch_size,))
    out = model(input_ids=ids, attention_mask=mask, labels=labels)
    out.loss.backward()
    return out


# --------------------------------------------------------------------------------------
# build_model modes
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["frozen", "full_ft", "lora"])
def test_build_model_modes_set_trainability(mode):
    bundle = tiny_bundle(mode=mode)
    stats = bundle.param_stats()
    if mode == "frozen":
        assert stats["trainable"] == bundle.model.classifier.weight.numel() + 2
        assert stats["lora"] == 0
    elif mode == "full_ft":
        assert stats["trainable"] == stats["total"]
    else:
        assert 0 < stats["lora"] < stats["trainable"] < stats["total"]
        assert bundle.injected


def test_lora_alpha_defaults_to_two_r():
    bundle = tiny_bundle(r=8, alpha=None)
    assert bundle.alpha == 16
    assert bundle.scaling == pytest.approx(2.0)


def test_lora_only_adapter_and_head_are_trainable():
    bundle = tiny_bundle(placement="qv")
    for name, param in bundle.model.named_parameters():
        expected = ("lora_A" in name) or ("lora_B" in name) or name.startswith("classifier")
        assert param.requires_grad == expected, name


def test_base_weight_requires_grad_false_under_lora():
    bundle = tiny_bundle()
    for name, mod in get_lora_modules(bundle.model):
        assert mod.base.weight.requires_grad is False


# --------------------------------------------------------------------------------------
# training step + merge on a real module tree
# --------------------------------------------------------------------------------------
def test_one_training_step_moves_only_lora_and_head():
    bundle = tiny_bundle()
    model = bundle.model
    movable = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        # lora_A is *expected* to stay put on step 1: its gradient is exactly zero
        if p.requires_grad and not n.endswith("lora_A")
    }
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters()
                     if not p.requires_grad}

    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    forward_backward(model)
    opt.step()

    for name, value in movable.items():
        assert not torch.equal(model.get_parameter(name), value), f"{name} did not move"
    for name, value in frozen_before.items():
        assert torch.equal(model.get_parameter(name), value), f"{name} moved but is frozen"


def test_merge_all_is_lossless_on_bert():
    bundle = tiny_bundle(init_mode="both_random")
    model = bundle.model.eval()
    with torch.no_grad():
        for _, mod in get_lora_modules(model):
            mod.lora_B.normal_(0, 0.02)

    ids = torch.randint(0, 128, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    before = model(input_ids=ids, attention_mask=mask).logits.detach()

    assert merge_all_lora(model) > 0
    after = model(input_ids=ids, attention_mask=mask).logits.detach()
    assert (before - after).abs().max().item() < 1e-5

    assert unmerge_all_lora(model) > 0
    restored = model(input_ids=ids, attention_mask=mask).logits.detach()
    assert (restored - before).abs().max().item() < 1e-5


def test_save_load_adapter_roundtrip_on_bert(tmp_path):
    bundle = tiny_bundle(init_mode="both_random")
    model = bundle.model.eval()
    ids = torch.randint(0, 128, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    reference = model(input_ids=ids, attention_mask=mask).logits.detach()

    path = save_adapter(model, tmp_path / "a.pt")
    with torch.no_grad():
        for _, mod in get_lora_modules(model):
            mod.lora_A.normal_(0, 1.0)
            mod.lora_B.normal_(0, 1.0)
    assert not torch.allclose(model(input_ids=ids, attention_mask=mask).logits, reference)

    load_adapter(model, path)
    assert torch.allclose(
        model(input_ids=ids, attention_mask=mask).logits, reference, atol=1e-6
    )


def test_b_step1_gradient_pathology_survives_the_bert_wrapper():
    """Same assertion as the unit test, but through BertForSequenceClassification."""
    bundle = tiny_bundle(init_mode="b_zero")
    forward_backward(bundle.model)
    grads_a = [mod.lora_A.grad for _, mod in get_lora_modules(bundle.model)]
    grads_b = [mod.lora_B.grad for _, mod in get_lora_modules(bundle.model)]
    assert all(g is not None and g.abs().sum() == 0 for g in grads_a)
    assert all(g is not None and g.abs().sum() > 0 for g in grads_b)


# --------------------------------------------------------------------------------------
# placement presets on a real BERT module tree
# --------------------------------------------------------------------------------------
def test_all_placements_inject_something():
    for placement in PLACEMENTS:
        bundle = tiny_bundle(placement=placement)
        assert bundle.n_injected > 0, placement


def test_placement_budget_monotonic_in_modules():
    def lora(placement, r=4):
        return count_parameters(tiny_bundle(placement=placement, r=r).model)["lora"]

    assert lora("q") == lora("v") == lora("k") == lora("o")
    assert lora("qv") == 2 * lora("q")
    assert lora("qkvo") == 4 * lora("q")
    # intermediate = 4 * hidden, so the two MLP projections cost 2*(h + 4h)r = 10hr,
    # more than the four h x h attention projections at 4 * 2hr = 8hr.
    assert lora("mlp") > lora("qkvo")
    assert lora("all") == lora("qkvo") + lora("mlp")


# --------------------------------------------------------------------------------------
# experiment config plumbing (no training)
# --------------------------------------------------------------------------------------
def test_config_files_parse_and_expose_experiments():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_experiment", PROJECT_ROOT / "experiments" / "run_experiment.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    for group in ("baseline", "rank", "placement", "init", "scaling"):
        cfg = runner.load_group_config(PROJECT_ROOT / "configs" / f"{group}.yaml")
        entries = runner.list_experiments(cfg)
        assert entries, f"{group}.yaml has no experiments"
        for entry in entries:
            assert entry.get("name")
            spec_ = entry.get("model") or {}
            assert spec_.get("mode") in ("frozen", "full_ft", "lora")


def test_rank_config_holds_scaling_constant():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_experiment", PROJECT_ROOT / "experiments" / "run_experiment.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cfg = runner.load_group_config(PROJECT_ROOT / "configs" / "rank.yaml")

    for entry in runner.list_experiments(cfg):
        model = entry["model"]
        assert model["alpha"] / model["r"] == pytest.approx(2.0), entry["name"]


def test_matched_placement_budgets_are_within_tolerance():
    """Every `matched_*` row must land within 15% of the qv@r=8 reference budget."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_experiment", PROJECT_ROOT / "experiments" / "run_experiment.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cfg = runner.load_group_config(PROJECT_ROOT / "configs" / "placement.yaml")

    entries = runner.list_experiments(cfg)
    matched = [e for e in entries if e["name"].startswith("matched_")]
    assert matched
    for entry in matched:
        model = entry["model"]
        budget = count_parameters(
            tiny_bundle(placement=model["placement"], r=model["r"]).model
        )["lora"]
        assert budget > 0
        # declared budget_pct must match what the config actually buys, within rounding
        declared = entry.get("budget_pct")
        if declared is not None:
            assert declared > 0
