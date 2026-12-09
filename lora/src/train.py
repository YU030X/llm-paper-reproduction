"""SST-2 training / evaluation loop with the instrumentation the LoRA ablations need.

Everything reported by the experiments comes from ``train_model``:
accuracy, macro F1, loss curve, per-step gradient norms (with ``grad_norm_A`` /
``grad_norm_B`` split out for the first steps), peak VRAM, wall-clock time,
trainable parameter count and adapter file size.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .lora import (
    adapter_size_kb,
    count_parameters,
    get_lora_modules,
    save_adapter,
)
from .metrics import MetricsAccumulator, compute_metrics, grad_norm, timer, track_peak_memory


@dataclass
class TrainConfig:
    """Optimisation hyper-parameters, identical for all three adaptation modes."""

    epochs: int = 3
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    batch_size: int = 32
    eval_batch_size: int = 64
    max_length: int = 128
    seed: int = 42
    scheduler: str = "linear"
    log_every: int = 100
    grad_log_steps: int = 2
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    @classmethod
    def from_dict(cls, cfg: dict) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _lora_grad_norms(model: nn.Module) -> tuple[float, float]:
    """Aggregate ||grad A|| and ||grad B|| over every injected layer."""
    sq_a = sq_b = 0.0
    for _, mod in get_lora_modules(model):
        if mod.lora_A.grad is not None:
            sq_a += float(mod.lora_A.grad.detach().float().pow(2).sum().item())
        if mod.lora_B.grad is not None:
            sq_b += float(mod.lora_B.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_a), math.sqrt(sq_b)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> AdamW:
    """AdamW over trainable tensors only; no weight decay on biases / LayerNorm."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return AdamW([g for g in groups if g["params"]], lr=cfg.lr)


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float, kind: str = "linear"):
    """Linear warmup followed by linear (or cosine) decay."""
    warmup = max(1, int(total_steps * warmup_ratio))

    def _factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, _factor)


# --------------------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Loss + accuracy + macro F1 over a loader (no grad, eval mode)."""
    model.eval()
    acc = MetricsAccumulator()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        acc.update(out.loss.item(), out.logits, batch["labels"])
    model.train()
    return acc.compute()


def predict(
    model: nn.Module,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw (logits, labels) — used by the merge-equivalence latency check."""
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits.append(out.logits.detach().float().cpu())
            labels.append(batch["labels"].detach().cpu())
    model.train()
    return torch.cat(logits), torch.cat(labels)


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------
def train_model(
    bundle,
    loaders: dict,
    cfg: TrainConfig,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Train ``bundle.model`` and return the full metric record.

    ``out_dir`` receives ``adapter.pt`` (LoRA runs only), ``metrics.json`` and
    ``history.json``. Pass ``None`` for a throw-away run (smoke test).
    """
    device = pick_device()
    model = bundle.model.to(device)
    model.train()

    params_before = count_parameters(model)
    n_train_batches = len(loaders["train"])
    total_steps = max(1, n_train_batches * cfg.epochs)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, total_steps, cfg.warmup_ratio, cfg.scheduler)

    history: list[dict] = []
    grad_log: list[dict] = []
    best = {"macro_f1": -1.0, "loss": float("inf"), "epoch": -1, "state": None, "metrics": {}}

    global_step = 0
    run_start = time.perf_counter()
    train_loss_window: list[float] = []

    with track_peak_memory() as peak_tracker, timer() as wall:
        for epoch in range(1, cfg.epochs + 1):
            epoch_start = time.perf_counter()
            acc = MetricsAccumulator()
            for batch in loaders["train"]:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss = out.loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # --- gradient instrumentation ------------------------------------------
                if global_step < cfg.grad_log_steps:
                    g_a, g_b = _lora_grad_norms(model)
                    record = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "grad_norm_total": grad_norm(model.parameters()),
                        "grad_norm_A": g_a,
                        "grad_norm_B": g_b,
                        "grad_norm_head": grad_norm(model.classifier.parameters()),
                        "A_is_zero": g_a == 0.0,
                        "B_is_zero": g_b == 0.0,
                    }
                    grad_log.append(record)
                    if verbose and bundle.is_lora:
                        print(
                            f"  [grad] step {global_step}: loss={record['loss']:.4f} "
                            f"||gA||={g_a:.3e} ||gB||={g_b:.3e} "
                            f"||g_total||={record['grad_norm_total']:.3e}"
                        )

                if cfg.grad_clip and cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                    )
                optimizer.step()
                scheduler.step()
                global_step += 1

                loss_value = float(loss.item())
                train_loss_window.append(loss_value)
                acc.update(loss_value, out.logits, batch["labels"])

                if verbose and cfg.log_every and global_step % cfg.log_every == 0:
                    recent = train_loss_window[-cfg.log_every:]
                    print(
                        f"  [train] epoch {epoch} step {global_step}/{total_steps} "
                        f"loss={sum(recent) / len(recent):.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                    )

            val = evaluate(model, loaders["validation"], device)
            train_metrics = acc.compute()
            epoch_record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "lr": scheduler.get_last_lr()[0],
                "epoch_sec": time.perf_counter() - epoch_start,
            }
            history.append(epoch_record)

            if verbose:
                print(
                    f"[eval] epoch {epoch}: train_loss={epoch_record['train_loss']:.4f} "
                    f"val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f} "
                    f"({epoch_record['epoch_sec']:.1f}s)"
                )

            # model selection on macro F1, ties broken by validation loss
            better = (val["macro_f1"], -val["loss"]) > (best["macro_f1"], -best["loss"])
            if better:
                best.update(
                    macro_f1=val["macro_f1"],
                    loss=val["loss"],
                    epoch=epoch,
                    state={
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                        if k in _trainable_key_set(model)
                    },
                    metrics=dict(val),
                )

    train_time = wall["sec"]
    peak_vram = peak_tracker["peak_mb"]

    # restore the best checkpoint before touching the test split
    if best["state"]:
        model.load_state_dict(best["state"], strict=False)

    test_metrics = evaluate(model, loaders["test"], device)

    result: dict = {
        "mode": bundle.mode,
        "placement": bundle.placement,
        "r": bundle.r,
        "alpha": bundle.alpha,
        "scaling": bundle.scaling,
        "init_mode": bundle.init_mode,
        "n_injected": bundle.n_injected,
        "params": params_before,
        "train_config": asdict(cfg),
        "best_epoch": best["epoch"],
        "best_val": best["metrics"],
        "test": test_metrics,
        "history": history,
        "grad_log": grad_log,
        "train_time_sec": train_time,
        "peak_vram_mb": peak_vram,
        "total_steps": total_steps,
        "device": str(device),
        "adapter_kb": 0.0,
        "adapter_path": None,
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if bundle.is_lora:
            adapter_path = save_adapter(
                model,
                out / "adapter.pt",
                extra_meta={
                    "placement": bundle.placement,
                    "test_accuracy": test_metrics.get("accuracy"),
                    "seed": cfg.seed,
                },
            )
            result["adapter_path"] = str(adapter_path)
            result["adapter_kb"] = adapter_size_kb(adapter_path)
        save_record(result, out)

    return result


def _trainable_key_set(model: nn.Module) -> set[str]:
    return {name for name, p in model.named_parameters() if p.requires_grad}


# --------------------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------------------
def save_record(result: dict, out_dir: str | Path) -> None:
    """Write ``metrics.json`` (flat headline numbers) and ``history.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    flat = {
        "mode": result["mode"],
        "placement": result["placement"],
        "r": result["r"],
        "alpha": result["alpha"],
        "scaling": result["scaling"],
        "init_mode": result["init_mode"],
        "n_injected": result["n_injected"],
        "seed": result["train_config"]["seed"],
        "best_epoch": result["best_epoch"],
        "test_accuracy": result["test"].get("accuracy"),
        "test_macro_f1": result["test"].get("macro_f1"),
        "test_loss": result["test"].get("loss"),
        "val_accuracy": result["best_val"].get("accuracy"),
        "val_macro_f1": result["best_val"].get("macro_f1"),
        "trainable_params": result["params"]["trainable"],
        "total_params": result["params"]["total"],
        "lora_params": result["params"]["lora"],
        "trainable_ratio": result["params"]["trainable_ratio"],
        "adapter_kb": result["adapter_kb"],
        "peak_vram_mb": result["peak_vram_mb"],
        "train_time_sec": result["train_time_sec"],
        "total_steps": result["total_steps"],
    }
    (out / "metrics.json").write_text(json.dumps(flat, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def load_record(exp_dir: str | Path) -> dict:
    return json.loads((Path(exp_dir) / "history.json").read_text(encoding="utf-8"))


__all__ = [
    "TrainConfig",
    "train_model",
    "evaluate",
    "predict",
    "build_optimizer",
    "build_scheduler",
    "pick_device",
    "save_record",
    "load_record",
]
