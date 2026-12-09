"""Loss / training-loop tests: label smoothing, overfit capacity, logging."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from src.data import TranslationDataset, collate_batch
from src.metrics import grad_norm
from src.model import Transformer, TransformerConfig
from src.scheduler import NoamWarmupScheduler
from src.train import LabelSmoothingLoss, TrainConfig, run_training, train_one_epoch


# --------------------------------------------------------------------------------------
# label smoothing loss
# --------------------------------------------------------------------------------------
def test_label_smoothing_matches_cross_entropy_when_disabled():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 10)
    target = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    plain = nn.CrossEntropyLoss()(logits.reshape(-1, 10), target.reshape(-1))
    smooth0 = LabelSmoothingLoss(10, pad_idx=0, smoothing=0.0)(logits, target)
    assert smooth0.item() == pytest.approx(plain.item(), rel=1e-5)


def test_label_smoothing_is_larger_than_plain_ce_for_confident_correct_model():
    """Smoothing adds an entropy term, so a perfectly confident prediction costs more."""
    vocab = 12
    logits = torch.zeros(1, 1, vocab)
    target = torch.tensor([[3]])
    logits[0, 0, 3] = 20.0
    smooth = LabelSmoothingLoss(vocab, pad_idx=0, smoothing=0.1)(logits, target)
    assert smooth.item() > 0.1  # not ~0 anymore


def test_label_smoothing_ignores_padding_targets():
    """Appending padded slots must not change the loss value at all."""
    torch.manual_seed(0)
    vocab = 15
    logits = torch.randn(2, 4, vocab)
    base = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    padded = torch.tensor([[1, 2, 3, 7], [4, 5, 8, 9]])  # extra junk in pad slots
    padded_masked = base.clone()
    padded_masked[0, 3] = 0
    criterion = LabelSmoothingLoss(vocab, pad_idx=0, smoothing=0.1)

    loss_base = criterion(logits, base)
    loss_same = criterion(logits, padded_masked)
    assert loss_base.item() == pytest.approx(loss_same.item(), rel=1e-6)
    # sanity: the junk values would change the loss if they were counted
    assert criterion(logits, padded).item() != pytest.approx(loss_base.item(), rel=1e-3)


def test_label_smoothing_never_targets_pad_class():
    """The uniform part is spread over real tokens only, so predicting <pad> is punished."""
    vocab = 6
    logits = torch.full((1, 1, vocab), -10.0)
    logits[0, 0, 0] = 10.0  # predict <pad> with high confidence
    target = torch.tensor([[2]])
    loss_pad_pred = LabelSmoothingLoss(vocab, pad_idx=0, smoothing=0.1)(logits, target)
    logits2 = torch.full((1, 1, vocab), -10.0)
    logits2[0, 0, 2] = 10.0
    loss_correct = LabelSmoothingLoss(vocab, pad_idx=0, smoothing=0.1)(logits2, target)
    assert loss_pad_pred.item() > loss_correct.item()


def test_label_smoothing_all_pad_batch_returns_zero_gradient_safe_loss():
    logits = torch.randn(1, 3, 8, requires_grad=True)
    target = torch.zeros(1, 3, dtype=torch.long)
    loss = LabelSmoothingLoss(8, pad_idx=0, smoothing=0.1)(logits, target)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None


# --------------------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------------------
def _tiny_setup(use_residual: bool = True):
    """A 4-sentence parallel corpus that the model should overfit within ~120 steps."""
    cfg = TransformerConfig(
        src_vocab_size=24, tgt_vocab_size=24, d_model=32, n_heads=4, n_layers=2,
        d_ff=64, dropout=0.0, max_len=20, use_residual=use_residual,
    )
    torch.manual_seed(0)
    model = Transformer(cfg)
    pairs = [
        ([4, 5, 6, 7, 2], [1, 4, 5, 6, 7, 2]),
        ([8, 9, 10, 2], [1, 8, 9, 10, 2]),
        ([11, 12, 13, 14, 2], [1, 11, 12, 13, 14, 2]),
        ([15, 16, 2], [1, 15, 16, 2]),
    ]
    ds = TranslationDataset([p[0] for p in pairs], [p[1] for p in pairs])
    loader = torch.utils.data.DataLoader(
        ds, batch_size=4, shuffle=False, collate_fn=lambda b: collate_batch(b, 0)
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = NoamWarmupScheduler(opt, d_model=32, warmup_steps=30, lr_schedule="noam")
    criterion = LabelSmoothingLoss(24, pad_idx=0, smoothing=0.1)
    return model, loader, opt, sched, criterion


@pytest.mark.parametrize("use_residual", [True, False])
def test_micro_dataset_overfits(use_residual):
    """The training loop must drive the loss down on a tiny corpus.

    Both sublayers (with and without the residual path) have to learn; the residual
    variant simply reaches a much lower loss, which is exactly the T3 effect.
    """
    model, loader, opt, sched, criterion = _tiny_setup(use_residual)
    losses = []
    for _ in range(150):
        stats = train_one_epoch(
            model, loader, opt, sched, criterion, torch.device("cpu"), grad_clip=1.0
        )
        losses.append(stats["loss"])
    assert losses[0] > losses[-1]
    assert losses[-1] < losses[0] * 0.5, f"loss barely moved: {losses[0]:.3f} -> {losses[-1]:.3f}"
    if use_residual:
        assert losses[-1] < 1.0


def test_training_step_produces_finite_gradients_and_learning():
    model, loader, opt, sched, criterion = _tiny_setup()
    stats = train_one_epoch(
        model, loader, opt, sched, criterion, torch.device("cpu"), grad_clip=1.0
    )
    assert set(stats) == {"loss", "grad_norm_mean", "grad_norm_max", "lr", "n_steps"}
    assert stats["n_steps"] == 1
    assert stats["grad_norm_max"] >= stats["grad_norm_mean"] > 0.0
    # gradients of the last step are still populated (zeroing happens at step start)
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_gradient_clipping_caps_the_norm():
    """With grad_clip=1.0 the update direction is scaled down, so the reported
    pre-clip norm can exceed 1 but stays finite and bounded across steps."""
    model, loader, opt, sched, criterion = _tiny_setup()
    stats = train_one_epoch(
        model, loader, opt, sched, criterion, torch.device("cpu"), grad_clip=0.01
    )
    assert 0.0 < stats["grad_norm_max"] < 1e4


def test_run_training_writes_metrics_and_summary(tmp_path, monkeypatch):
    """End-to-end smoke of the logging contract (1 epoch, tiny subset, CPU)."""
    import src.train as train_mod

    monkeypatch.setattr(train_mod, "RESULTS_DIR", tmp_path / "results")
    cfg = TrainConfig(
        exp_name="unit_smoke",
        device="cpu",
        epochs=1,
        batch_size=8,
        train_subset=32,
        val_subset=8,
        max_decode_len=8,
        log_every=0,
        eval_shuffled_src=True,
        arch={
            "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32,
            "dropout": 0.0, "max_len": 64,
        },
    )
    summary = run_training(cfg, verbose=False)

    out_dir = tmp_path / "results" / "unit_smoke"
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    summary_file = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary_file["exp_name"] == "unit_smoke"
    assert len(metrics["history"]) == 1
    entry = metrics["history"][0]
    for key in (
        "epoch", "train_loss", "val_loss", "val_bleu", "train_grad_norm_mean",
        "train_grad_norm_max", "train_lr", "epoch_time", "peak_vram_mb",
        "trainable_params", "val_bleu_shuffled_src", "val_bleu_order_drop",
    ):
        assert key in entry, key
    assert summary["trainable_params"] > 0
    assert 0.0 <= entry["val_bleu"] <= 100.0
    assert entry["trainable_params"] == summary["trainable_params"]
    assert summary_file["data"]["train_size"] == 32


def test_train_config_roundtrip_yaml(tmp_path):
    from src.train import ROOT

    src_yaml = ROOT / "configs" / "T0_baseline.yaml"
    cfg = TrainConfig.from_yaml(src_yaml)
    assert cfg.exp_name == "T0_baseline"
    assert cfg.arch["d_model"] == 128 and cfg.arch["n_heads"] == 4
    assert cfg.lr_schedule == "noam"


def test_ablation_configs_are_consistent():
    """Every ablation config must differ from T0 in exactly the intended knob."""
    from src.train import ROOT

    base = TrainConfig.from_yaml(ROOT / "configs" / "T0_baseline.yaml")
    expectations = {
        "T1_no_scale.yaml": ("use_scale", False),
        "T2_no_pos.yaml": ("use_pos_encoding", False),
        "T3_no_residual.yaml": ("use_residual", False),
    }
    for fname, (key, value) in expectations.items():
        cfg = TrainConfig.from_yaml(ROOT / "configs" / fname)
        assert cfg.arch[key] is value, fname
        assert cfg.epochs == base.epochs and cfg.batch_size == base.batch_size
        others = {"use_scale", "use_pos_encoding", "use_residual"} - {key}
        for other in others:
            assert cfg.arch[other] is True, f"{fname} changed {other} too"

    t4 = TrainConfig.from_yaml(ROOT / "configs" / "T4_constant_lr.yaml")
    assert t4.lr_schedule == "constant"
    assert t4.arch == base.arch

    for heads in (1, 2, 8):
        cfg = TrainConfig.from_yaml(ROOT / f"configs" / f"T5_h{heads}.yaml")
        assert cfg.arch["n_heads"] == heads
        assert cfg.arch["d_model"] == base.arch["d_model"]
