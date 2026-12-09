"""Hand-written training / evaluation loops (AdamW + linear warmup + AMP).

Everything the experiment scripts need lives here:

    cfg = TrainConfig(exp_name="B4_full_ft", epochs=3)
    model = build_classifier(cfg)                 # freeze policy applied
    loaders = build_dataloaders(cfg.data_config())
    result = fit(model, loaders, cfg)             # writes results/<exp_name>/
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .classifier import (
    BertClassifier,
    freeze_all_backbone,
    unfreeze_all,
    unfreeze_last_k_layers,
)
from .data import DataConfig, build_dataloaders
from .metrics import compute_metrics, count_parameters, peak_memory_mb, reset_peak_memory

FREEZE_CHOICES = ("none", "head", "last_k", "all")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """One experiment group = one TrainConfig.

    Args:
        freeze: ``"none"`` (no explicit policy), ``"head"`` (B2), ``"last_k"`` (B3),
            ``"all"`` (B4). ``random_init`` switches on B1, ``pooling="mean"`` on B5.
        lr: peak learning rate after warmup. Fine-tuning a pretrained encoder wants
            ~2e-5 .. 5e-5; larger values forget the pretraining signal (B4 sanity
            check) while a head-only run tolerates ~1e-3..2e-3 because the input
            distribution is fixed by a frozen encoder.
        head_lr: optional separate learning rate for the head (discriminative LR).
    """

    exp_name: str = "run"
    seed: int = 42
    device: str = "auto"

    # data
    model_name: str = "google-bert/bert-base-uncased"
    dataset_name: str = "stanfordnlp/sst2"
    max_length: int = 128
    batch_size: int = 32
    eval_batch_size: int | None = 128
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    num_workers: int = 0
    local_files_only: bool = False

    # optimisation
    epochs: int = 3
    lr: float = 2e-5
    head_lr: float | None = None
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    amp: bool = True
    amp_dtype: str = "bf16"  # bf16 | fp16
    log_every: int = 50

    # model / ablation switches
    pooling: str = "cls"
    random_init: bool = False
    handwritten_embeddings: bool = True
    head_dropout: float = 0.1
    head_hidden_dim: int | None = None
    freeze: str = "none"
    last_k_layers: int = 2

    # bookkeeping
    output_dir: str = "results"
    eval_test: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def data_config(self) -> DataConfig:
        return DataConfig(
            model_name=self.model_name,
            dataset_name=self.dataset_name,
            max_length=self.max_length,
            batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size,
            max_train_samples=self.max_train_samples,
            max_val_samples=self.max_val_samples,
            seed=self.seed,
            num_workers=self.num_workers,
            local_files_only=self.local_files_only,
        )

    def results_dir(self) -> Path:
        path = Path(self.output_dir)
        if not path.is_absolute():
            path = _PROJECT_ROOT / path
        return path / self.exp_name


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed python/numpy/torch; ``use_deterministic_algorithms`` is left off because
    the cuBLAS kernels behind bert-base attention would fail on unsupported ops."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def build_classifier(cfg: TrainConfig) -> BertClassifier:
    """Instantiate the model for ``cfg`` and apply its freeze policy."""
    model = BertClassifier(
        model_name=cfg.model_name,
        num_labels=2,
        random_init=cfg.random_init,
        pooling=cfg.pooling,
        handwritten_embeddings=cfg.handwritten_embeddings,
        dropout=cfg.head_dropout,
        hidden_dim=cfg.head_hidden_dim,
        local_files_only=cfg.local_files_only,
    )
    apply_freeze_policy(model, cfg)
    return model


def apply_freeze_policy(model: BertClassifier, cfg: TrainConfig) -> BertClassifier:
    """Dispatch on ``cfg.freeze``; returns the model for chaining."""
    if cfg.freeze not in FREEZE_CHOICES:
        raise ValueError(f"freeze must be one of {FREEZE_CHOICES}, got {cfg.freeze!r}")
    if cfg.freeze == "head":
        freeze_all_backbone(model)
    elif cfg.freeze == "last_k":
        unfreeze_last_k_layers(model, k=cfg.last_k_layers)
    elif cfg.freeze == "all":
        unfreeze_all(model)
    return model


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> AdamW:
    """AdamW over trainable parameters only.

    Two groups are used when ``head_lr`` is set: the frozen backbone contributes no
    parameters at all, so the optimizer state stays small for B2/B3.
    """
    if cfg.head_lr is None:
        params = [p for p in model.parameters() if p.requires_grad]
        return AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    head_ids = {id(p) for p in model.head.parameters()}
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids],
            "lr": cfg.lr,
        },
        {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": cfg.head_lr},
    ]
    groups = [g for g in groups if g["params"]]
    return AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def build_scheduler(
    optimizer: AdamW, total_steps: int, cfg: TrainConfig
) -> LambdaLR:
    """Linear warmup followed by linear decay to zero over ``total_steps``."""
    warmup_steps = max(int(cfg.warmup_ratio * total_steps), 1)

    def factor(step: int) -> float:
        if step < warmup_steps:
            # +1 keeps the very first step at a non-zero lr
            return float(step + 1) / float(warmup_steps)
        remaining = total_steps - step
        return max(float(remaining) / float(max(total_steps - warmup_steps, 1)), 0.0)

    return LambdaLR(optimizer, lr_lambda=factor)


def _autocast_context(device: torch.device, cfg: TrainConfig):
    if not cfg.amp or device.type != "cuda":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


# --------------------------------------------------------------------------------------
# loops
# --------------------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    criterion: nn.Module,
    device: torch.device,
    cfg: TrainConfig,
    scaler: torch.amp.GradScaler | None = None,
    epoch: int = 0,
) -> dict[str, float]:
    """One pass over ``loader``; returns mean loss/accuracy and the LR span used.

    Note the order: forward -> backward -> clip -> step -> scheduler.step(). Stepping
    the scheduler before the optimizer would apply the *next* step's lr to the
    current update and make the warmup phase one step too long.
    """
    model.train()
    total_loss, total_correct, total_seen = 0.0, 0, 0
    lrs: list[float] = []
    start = time.perf_counter()

    for step, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, cfg):
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits.float(), labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                )
            optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

        batch_size = labels.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum())
        total_seen += batch_size

        if cfg.log_every and step % cfg.log_every == 0:
            print(
                f"  [epoch {epoch + 1}] step {step}/{len(loader)} "
                f"loss={total_loss / total_seen:.4f} acc={total_correct / total_seen:.4f} "
                f"lr={lrs[-1]:.2e}"
            )

    return {
        "train_loss": total_loss / max(total_seen, 1),
        "train_accuracy": total_correct / max(total_seen, 1),
        "lr_start": lrs[0] if lrs else 0.0,
        "lr_end": lrs[-1] if lrs else 0.0,
        "epoch_time_s": time.perf_counter() - start,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    cfg: TrainConfig | None = None,
    criterion: nn.Module | None = None,
) -> dict[str, float]:
    """Loss + accuracy + macro F1 (+ mean predicted-positive rate) on one split."""
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    all_preds: list[int] = []
    all_labels: list[int] = []
    total_loss, total_seen = 0.0, 0
    start = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device, non_blocking=True)

        with _autocast_context(device, cfg or TrainConfig()):
            logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits.float(), labels)

        total_loss += float(loss) * labels.size(0)
        total_seen += labels.size(0)
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_preds, all_labels)
    metrics["loss"] = total_loss / max(total_seen, 1)
    metrics["pred_pos_rate"] = float(np.mean(all_preds)) if all_preds else 0.0
    metrics["eval_time_s"] = time.perf_counter() - start
    metrics["n_samples"] = total_seen
    return metrics


def fit(
    model: BertClassifier,
    loaders: dict,
    cfg: TrainConfig,
    tokenizer=None,
) -> dict:
    """Full training run: warmup + AdamW + AMP, per-epoch logging, save metrics.

    Returns a summary dict mirroring ``results/<exp_name>/summary.json``.
    """
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    total_steps = max(len(loaders["train"]) * cfg.epochs, 1)
    scheduler = build_scheduler(optimizer, total_steps, cfg)
    scaler = None
    if cfg.amp and device.type == "cuda" and cfg.amp_dtype == "fp16":
        scaler = torch.amp.GradScaler("cuda")
    reset_peak_memory(device)

    params = count_parameters(model)
    print(
        f"[{cfg.exp_name}] trainable {params['trainable_params']:,} / "
        f"total {params['total_params']:,} ({params['trainable_ratio']:.2%}) | "
        f"steps={total_steps} | device={device}"
    )

    history: list[dict] = []
    wall_start = time.perf_counter()
    best_state = None
    best_acc = -1.0

    for epoch in range(cfg.epochs):
        train_stats = train_one_epoch(
            model, loaders["train"], optimizer, scheduler, criterion, device, cfg, scaler, epoch
        )
        val_stats = evaluate(model, loaders["validation"], device, cfg, criterion)
        record = {
            "epoch": epoch + 1,
            **{k: round(float(v), 6) for k, v in train_stats.items()},
            **{f"val_{k}": round(float(v), 6) for k, v in val_stats.items()},
        }
        history.append(record)
        print(
            f"[{cfg.exp_name}] epoch {epoch + 1}/{cfg.epochs} "
            f"train_loss={train_stats['train_loss']:.4f} "
            f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['accuracy']:.4f} "
            f"val_f1={val_stats['macro_f1']:.4f} ({train_stats['epoch_time_s']:.1f}s)"
        )
        if val_stats["accuracy"] > best_acc:
            best_acc = val_stats["accuracy"]
            best_state = {
                k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()
            }

    train_time_s = time.perf_counter() - wall_start
    peak_mb = peak_memory_mb(device)

    if best_state is not None:
        model.load_state_dict(best_state)
    test_stats = evaluate(model, loaders["test"], device, cfg, criterion) if cfg.eval_test and "test" in loaders else {}

    last_val = {k: v for k, v in history[-1].items() if k.startswith("val_")}
    best_val_epoch = int(max(history, key=lambda r: r["val_accuracy"])["epoch"]) if history else 0

    summary = {
        "exp_name": cfg.exp_name,
        "notes": cfg.notes,
        "seed": cfg.seed,
        "device": str(device),
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "max_length": cfg.max_length,
        "lr": cfg.lr,
        "head_lr": cfg.head_lr,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "amp": cfg.amp,
        "amp_dtype": cfg.amp_dtype,
        "pooling": cfg.pooling,
        "random_init": cfg.random_init,
        "freeze": cfg.freeze,
        "last_k_layers": cfg.last_k_layers,
        "handwritten_embeddings": cfg.handwritten_embeddings,
        "model_name": cfg.model_name,
        "n_train": len(loaders["train"].dataset),
        "n_val": len(loaders["validation"].dataset),
        "n_test": len(loaders["test"].dataset) if "test" in loaders else 0,
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "trainable_ratio": params["trainable_ratio"],
        "train_time_s": train_time_s,
        "peak_memory_mb": peak_mb,
        "best_val_epoch": best_val_epoch,
        "val_accuracy": last_val.get("val_accuracy", 0.0),
        "val_macro_f1": last_val.get("val_macro_f1", 0.0),
        "val_loss": last_val.get("val_loss", 0.0),
        "best_val_accuracy": max((r["val_accuracy"] for r in history), default=0.0),
        "best_val_macro_f1": max((r["val_macro_f1"] for r in history), default=0.0),
        "test_accuracy": test_stats.get("accuracy", None),
        "test_macro_f1": test_stats.get("macro_f1", None),
        "history": history,
        "config": asdict(cfg),
    }

    out_dir = cfg.results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps({"exp_name": cfg.exp_name, "history": history}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{cfg.exp_name}] wrote {out_dir / 'summary.json'}")
    return summary


def run_from_config_dict(raw: dict, overrides: dict | None = None) -> dict:
    """Build config + model + loaders from a dict and train. Used by the runners."""
    known = {f.name for f in TrainConfig.__dataclass_fields__.values()}
    values = {k: v for k, v in raw.items() if k in known}
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    cfg = TrainConfig(**values)
    set_seed(cfg.seed)
    model = build_classifier(cfg)
    loaders = build_dataloaders(cfg.data_config())
    return fit(model, loaders, cfg)
