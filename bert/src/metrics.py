"""Metrics: accuracy, macro F1, parameter counts, peak GPU memory, wall-clock time."""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(preds, labels) -> dict[str, float]:
    """Accuracy and macro F1 for hard predictions.

    Macro F1 averages the per-class F1 without weighting by support, so a model that
    only predicts the majority class scores 1.0 on that class and 0.0 on the other,
    giving macro F1 = 0.5 while accuracy looks deceptively high on the same data.
    """
    preds = preds.detach().cpu().tolist() if isinstance(preds, torch.Tensor) else list(preds)
    labels = labels.detach().cpu().tolist() if isinstance(labels, torch.Tensor) else list(labels)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts (``requires_grad`` aware)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
        "trainable_ratio": float(trainable / total) if total else 0.0,
    }


def trainable_parameter_names(model: nn.Module) -> list[str]:
    """Sorted names of parameters that receive gradients (freeze-policy assertions)."""
    return sorted(n for n, p in model.named_parameters() if p.requires_grad)


def peak_memory_mb(device: torch.device | str | None = None) -> float:
    """Peak allocated GPU memory since the last reset, in MiB (0.0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    index = _cuda_index(device)
    return float(torch.cuda.max_memory_allocated(index) / (1024**2))


def reset_peak_memory(device: torch.device | str | None = None) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(_cuda_index(device))


def _cuda_index(device: torch.device | str | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, torch.device):
        return device.index or 0
    if isinstance(device, str) and device.startswith("cuda"):
        parts = device.split(":")
        return int(parts[1]) if len(parts) > 1 else 0
    return torch.cuda.current_device()


@contextmanager
def timer():
    """Context manager yielding a callable that returns elapsed seconds so far."""
    start = time.perf_counter()
    box = {"elapsed": 0.0}

    def elapsed() -> float:
        box["elapsed"] = time.perf_counter() - start
        return box["elapsed"]

    yield elapsed
    elapsed()
