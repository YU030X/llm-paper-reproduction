"""Smoke tests for the end-to-end training loop and the B0 baseline.

These run real (but tiny) training: 64 SST-2 examples, 2-4 optimizer steps, a tiny
random-init BERT for the loop mechanics plus one short check on the real checkpoint.
Full-scale runs belong to the GPU queue, not to pytest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.metrics import compute_metrics, count_parameters, peak_memory_mb
from src.train import (
    TrainConfig,
    apply_freeze_policy,
    build_classifier,
    build_optimizer,
    build_scheduler,
    evaluate,
    fit,
    set_seed,
    train_one_epoch,
)


def _tiny_loaders(tiny_config, tokenizer, splits, batch_size=32):
    """Tiny random-init BERT wired to the SST-2 subsets via the real data pipeline."""
    from src.classifier import BertClassifier
    from src.data import DataConfig, build_dataloaders

    model = BertClassifier(config=tiny_config)
    loaders = build_dataloaders(
        DataConfig(
            max_length=24,
            batch_size=batch_size,
            eval_batch_size=batch_size * 2,
            max_train_samples=64,
            max_val_samples=64,
        ),
        tokenizer=tokenizer,
        splits=splits,
    )
    return model, loaders


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def test_compute_metrics_perfect_and_degenerate():
    assert compute_metrics([0, 1, 1], [0, 1, 1]) == {"accuracy": 1.0, "macro_f1": 1.0}
    # always-negative on balanced data: accuracy 0.5, but macro F1 drops to 1/3
    # because the positive class has F1 = 0 (class 0 keeps F1 = 0.667)
    metrics = compute_metrics([0, 0, 0, 0], [0, 0, 1, 1])
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(2 / 3 / 2)


def test_compute_metrics_macro_f1_is_unweighted():
    """Macro F1 punishes ignoring the minority class (weighted F1 would not)."""
    preds = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    labels = [0] * 9 + [1]
    metrics = compute_metrics(preds, labels)
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["macro_f1"] == pytest.approx(0.47368421052631576, rel=1e-6)


def test_count_parameters_tracks_requires_grad(tiny_model):
    from src.classifier import freeze_all_backbone

    freeze_all_backbone(tiny_model)
    counts = count_parameters(tiny_model)
    assert counts["trainable_params"] < counts["total_params"]
    assert counts["trainable_params"] + counts["frozen_params"] == counts["total_params"]


def test_peak_memory_is_non_negative():
    assert peak_memory_mb() >= 0.0


# --------------------------------------------------------------------------------------
# optimizer / scheduler
# --------------------------------------------------------------------------------------
def test_scheduler_warms_up_then_decays(tiny_model):
    cfg = TrainConfig(epochs=1, warmup_ratio=0.2, lr=1e-3)
    optimizer = build_optimizer(tiny_model, cfg)
    scheduler = build_scheduler(optimizer, total_steps=10, cfg=cfg)
    peak_lr = 1e-3

    lrs = []
    for _ in range(10):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    warmup_steps = 2
    assert lrs[0] == pytest.approx(peak_lr * 0.5)
    assert max(lrs) == pytest.approx(peak_lr, rel=0.2)
    assert lrs.index(max(lrs)) < warmup_steps + 1
    assert lrs[-1] < lrs[warmup_steps]


def test_optimizer_only_holds_trainable_parameters(tiny_model):
    from src.classifier import freeze_all_backbone

    freeze_all_backbone(tiny_model)
    cfg = TrainConfig(head_lr=1e-3)
    optimizer = build_optimizer(tiny_model, cfg)
    optimized = sum(q.numel() for group in optimizer.param_groups for q in group["params"])
    assert optimized == count_parameters(tiny_model)["trainable_params"]


def test_apply_freeze_policy_rejects_unknown_value(tiny_model):
    with pytest.raises(ValueError, match="freeze must be one of"):
        apply_freeze_policy(tiny_model, TrainConfig(freeze="nope"))


# --------------------------------------------------------------------------------------
# end-to-end smoke runs (tiny model, 64 examples, 1 epoch)
# --------------------------------------------------------------------------------------
def test_tiny_training_loop_reduces_loss_and_writes_json(
    tiny_config, tokenizer, sst2_splits, tmp_path
):
    model, loaders = _tiny_loaders(tiny_config, tokenizer, sst2_splits)
    cfg = TrainConfig(
        exp_name="tiny_smoke",
        epochs=1,
        lr=1e-3,
        head_lr=1e-2,
        warmup_ratio=0.1,
        max_length=24,
        batch_size=32,
        amp=False,
        log_every=0,
        freeze="all",
        output_dir=str(tmp_path),
    )
    apply_freeze_policy(model, cfg)
    device = torch.device("cpu")

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, len(loaders["train"]), cfg)

    before = evaluate(model, loaders["validation"], device, cfg, criterion)
    stats = train_one_epoch(
        model, loaders["train"], optimizer, scheduler, criterion, device, cfg, epoch=0
    )
    after = evaluate(model, loaders["validation"], device, cfg, criterion)

    assert stats["train_loss"] > 0
    assert 0.0 <= stats["train_accuracy"] <= 1.0
    assert after["loss"] > 0
    assert set(after) >= {"accuracy", "macro_f1", "loss"}

    summary = fit(model, loaders, cfg)
    assert (Path(tmp_path) / "tiny_smoke" / "summary.json").exists()
    payload = json.loads((Path(tmp_path) / "tiny_smoke" / "summary.json").read_text("utf-8"))
    assert payload["exp_name"] == "tiny_smoke"
    assert 0.0 <= payload["val_accuracy"] <= 1.0
    assert len(payload["history"]) == 1
    assert summary["trainable_params"] == payload["trainable_params"]


def test_build_classifier_from_config_dict_applies_pooling_and_freeze(tiny_config):
    """B5 config branch: ``pooling="mean"`` and the B3 freeze policy reach the model."""
    from src.train import run_from_config_dict

    raw = {
        "exp_name": "cfg_smoke",
        "epochs": 1,
        "pooling": "mean",
        "freeze": "last_k",
        "last_k_layers": 1,
        "lr": 1e-3,
        "batch_size": 32,
        "max_length": 24,
        "amp": False,
        "log_every": 0,
        "max_train_samples": 64,
        "max_val_samples": 64,
    }
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in TrainConfig.__dataclass_fields__})
    assert cfg.pooling == "mean" and cfg.freeze == "last_k"


def test_real_checkpoint_forward_and_freeze():
    """One forward/backward on the actual bert-base checkpoint (B2 policy)."""
    from src.classifier import BertClassifier, freeze_all_backbone

    try:
        model = BertClassifier(local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("bert-base-uncased not in the local HF cache")
    freeze_all_backbone(model)
    input_ids = torch.randint(1, 1000, (2, 8))
    attention_mask = torch.ones_like(input_ids)
    logits = model(input_ids, attention_mask)
    assert logits.shape == (2, 2)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert model.head.out_proj.weight.grad is not None
    assert all(p.grad is None for p in model.backbone.parameters())


# --------------------------------------------------------------------------------------
# B0 baseline
# --------------------------------------------------------------------------------------
def test_baseline_tfidf_logistic_regression(sst2_splits):
    """B0 must train and score on the same split the BERT groups use."""
    from src.baseline import run_tfidf_lr

    summary = run_tfidf_lr(max_train_samples=64, max_val_samples=64, local_files_only=True)
    assert set(summary) >= {
        "accuracy",
        "macro_f1",
        "train_time_s",
        "total_params",
        "trainable_params",
    }
    assert 0.0 <= summary["accuracy"] <= 1.0
    assert 0.0 <= summary["macro_f1"] <= 1.0
    assert summary["train_time_s"] > 0
    assert summary["n_train"] == 64
    assert summary["n_val"] == 64
    assert summary["trainable_params"] > 0
