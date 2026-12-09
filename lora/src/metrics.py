"""Metrics: accuracy, macro F1, and the system-level cost numbers the report needs."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(labels, preds) -> dict[str, float]:
    """Accuracy + macro F1 (+ per-class F1 for the error analysis)."""
    labels = np.asarray(labels).reshape(-1)
    preds = np.asarray(preds).reshape(-1)
    per_class = f1_score(labels, preds, average=None, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_negative": float(per_class[0]),
        "f1_positive": float(per_class[1]),
        "n_samples": int(labels.size),
    }


@dataclass
class MetricsAccumulator:
    """Collect per-batch predictions/losses during an evaluation loop."""

    losses: list[float] = field(default_factory=list)
    logits: list[torch.Tensor] = field(default_factory=list)
    labels: list[torch.Tensor] = field(default_factory=list)

    def update(self, loss: float, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.losses.append(float(loss))
        self.logits.append(logits.detach().float().cpu())
        self.labels.append(labels.detach().cpu())

    def compute(self) -> dict[str, float]:
        if not self.logits:
            return {}
        logits = torch.cat(self.logits)
        labels = torch.cat(self.labels)
        preds = logits.argmax(dim=-1)
        out = compute_metrics(labels.numpy(), preds.numpy())
        out["loss"] = float(np.mean(self.losses))
        return out


# --------------------------------------------------------------------------------------
# system instrumentation
# --------------------------------------------------------------------------------------
def cuda_memory_mb(reset_peak: bool = False) -> float:
    """Peak allocated VRAM in MB for the current process (0.0 on CPU-only runs)."""
    if not torch.cuda.is_available():
        return 0.0
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated() / 1024**2


@contextmanager
def timer():
    """Wall-clock timer: ``with timer() as t: ...`` then read ``t["sec"]``."""
    holder = {"sec": 0.0}
    start = time.perf_counter()
    try:
        yield holder
    finally:
        holder["sec"] = time.perf_counter() - start


@contextmanager
def track_peak_memory():
    """Context manager version of peak VRAM measurement (resets before, reports after)."""
    holder = {"peak_mb": 0.0}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    try:
        yield holder
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            holder["peak_mb"] = torch.cuda.max_memory_allocated() / 1024**2


def grad_norm(parameters) -> float:
    """L2 norm over a group of parameter gradients (skips tensors without grad)."""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum().item())
    return total**0.5


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "compute_metrics",
    "MetricsAccumulator",
    "cuda_memory_mb",
    "timer",
    "track_peak_memory",
    "grad_norm",
    "count_trainable_parameters",
]
