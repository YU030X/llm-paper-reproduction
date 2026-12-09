"""BERT-base sentence classifier with three adaptation modes: Frozen / Full FT / MiniLoRA.

Nothing here depends on `peft`; the LoRA path uses the hand-written modules in `lora.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .lora import (
    count_parameters,
    freeze_parameters,
    get_lora_modules,
    inject_lora,
)

MODEL_NAME = "google-bert/bert-base-uncased"
MODES = ("frozen", "full_ft", "lora")

# Placement preset -> module-name suffixes. Order is the canonical paper ordering (Q, K, V, O).
PLACEMENTS: dict[str, list[str]] = {
    "q": ["attention.self.query"],
    "k": ["attention.self.key"],
    "v": ["attention.self.value"],
    "o": ["attention.output.dense"],
    "qk": ["attention.self.query", "attention.self.key"],
    "qv": ["attention.self.query", "attention.self.value"],
    "qkv": ["attention.self.query", "attention.self.key", "attention.self.value"],
    "qkvo": [
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
    ],
    # MLP needs the anchored regex, otherwise "output.dense" also swallows attention.output.dense
    "mlp": ["intermediate.dense", r"re:encoder\.layer\.\d+\.output\.dense$"],
    "all": [
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
        "intermediate.dense",
        r"re:encoder\.layer\.\d+\.output\.dense$",
    ],
}
PLACEMENTS["qv_all_layers"] = PLACEMENTS["qv"]


def resolve_targets(placement: str | Sequence[str]) -> list[str]:
    """Preset name (``"qkvo"``) or explicit suffix list -> list of match patterns."""
    if isinstance(placement, str):
        key = placement.lower().strip()
        if key not in PLACEMENTS:
            raise ValueError(f"unknown placement {placement!r}; choose from {sorted(PLACEMENTS)}")
        return list(PLACEMENTS[key])
    return list(placement)


@dataclass
class ModelBundle:
    """Model plus everything the trainer/reporting layers need to know about it."""

    model: nn.Module
    tokenizer: object
    mode: str
    placement: str | None = None
    r: int = 0
    alpha: float = 0.0
    scaling: float = 0.0
    init_mode: str = "b_zero"
    injected: list[str] = field(default_factory=list)
    trainable_names: list[str] = field(default_factory=list)

    @property
    def is_lora(self) -> bool:
        return self.mode == "lora"

    @property
    def n_injected(self) -> int:
        return len(self.injected)

    def param_stats(self) -> dict[str, float | int]:
        return count_parameters(self.model)

    def config(self) -> dict:
        return {
            "mode": self.mode,
            "placement": self.placement,
            "r": self.r,
            "alpha": self.alpha,
            "scaling": self.scaling,
            "init_mode": self.init_mode,
            "n_injected": self.n_injected,
        }


def load_tokenizer(model_name: str = MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def _base_model(model_name: str, num_labels: int) -> nn.Module:
    # use_kernels=False: transformers>=5 tries to `kernelize` pretrained modules on .to(cuda),
    # which triggers a Hub download for kernels-community repos and fails offline.
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, use_kernels=False
    )


def build_model(
    mode: str = "lora",
    placement: str | Sequence[str] = "qv",
    r: int = 8,
    alpha: float | None = None,
    dropout: float = 0.05,
    init_mode: str = "b_zero",
    train_bias: str = "none",
    keep_trainable_prefixes: Sequence[str] = ("classifier",),
    model_name: str = MODEL_NAME,
    num_labels: int = 2,
    tokenizer=None,
    verbose: bool = False,
) -> ModelBundle:
    """Build a BERT classifier under one of the three adaptation modes.

    ``alpha=None`` means the paper convention ``alpha = 2 * r`` (i.e. a constant
    ``alpha / r = 2`` across ranks unless overridden by the caller).
    """
    mode = mode.lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    model = _base_model(model_name, num_labels)

    if mode == "lora":
        targets = resolve_targets(placement)
        alpha = float(2 * r if alpha is None else alpha)
        injected = inject_lora(
            model,
            target_modules=targets,
            r=r,
            alpha=alpha,
            dropout=dropout,
            init_mode=init_mode,
        )
        if not injected:
            raise RuntimeError(f"placement {placement!r} matched no nn.Linear layer")
        trainable_names = freeze_parameters(
            model,
            train_bias=train_bias,
            keep_trainable_prefixes=keep_trainable_prefixes,
        )
        scaling = alpha / r
        placement_name = placement if isinstance(placement, str) else "custom"
    elif mode == "frozen":
        for param in model.parameters():
            param.requires_grad_(False)
        for param in model.classifier.parameters():
            param.requires_grad_(True)
        injected, trainable_names, scaling = [], [], 0.0
        r, alpha, placement_name = 0, 0.0, None
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    else:  # full_ft
        for param in model.parameters():
            param.requires_grad_(True)
        injected, scaling = [], 0.0
        r, alpha, placement_name = 0, 0.0, None
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

    bundle = ModelBundle(
        model=model,
        tokenizer=tokenizer if tokenizer is not None else load_tokenizer(model_name),
        mode=mode,
        placement=placement_name,
        r=r,
        alpha=alpha,
        scaling=scaling,
        init_mode=init_mode if mode == "lora" else "n/a",
        injected=injected,
        trainable_names=trainable_names,
    )

    if verbose:
        _print_summary(bundle)
    return bundle


def _print_summary(bundle: ModelBundle) -> None:
    stats = bundle.param_stats()
    print(
        f"[model] mode={bundle.mode} placement={bundle.placement} r={bundle.r} "
        f"alpha={bundle.alpha:g} scaling={bundle.scaling:g} init={bundle.init_mode}"
    )
    print(
        f"[model] total={stats['total']:,} trainable={stats['trainable']:,} "
        f"lora={stats['lora']:,} ({stats['lora_ratio'] * 100:.3f}% of total) "
        f"injected_layers={bundle.n_injected}"
    )


def lora_layer_names(model: nn.Module) -> list[str]:
    return [name for name, _ in get_lora_modules(model)]


def freeze_backbone_keep_head(model: nn.Module) -> None:
    """Utility for the Frozen baseline / staged unfreezing experiments."""
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.classifier.parameters():
        param.requires_grad_(True)


def unfreeze_last_n_encoder_layers(model: nn.Module, n: int) -> list[str]:
    """Partial fine-tuning helper (B3 in the BERT track): unfreeze the top *n* layers."""
    unfrozen: list[str] = []
    layers = model.bert.encoder.layer
    for layer in list(layers)[-n:] if n > 0 else []:
        for name, param in layer.named_parameters():
            param.requires_grad_(True)
            unfrozen.append(name)
    for param in model.bert.pooler.parameters():
        param.requires_grad_(True)
    for param in model.classifier.parameters():
        param.requires_grad_(True)
    return unfrozen


def count_attention_linear_params(model: nn.Module) -> dict[str, int]:
    """Helper for the 'matched parameter budget' placement comparison."""
    names = ("attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense", "intermediate.dense")
    out: dict[str, int] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            for suffix in names:
                if name.endswith(suffix):
                    out[suffix] = out.get(suffix, 0) + mod.weight.numel()
    return out


__all__ = [
    "MODEL_NAME",
    "MODES",
    "PLACEMENTS",
    "ModelBundle",
    "build_model",
    "resolve_targets",
    "load_tokenizer",
    "lora_layer_names",
    "freeze_backbone_keep_head",
    "unfreeze_last_n_encoder_layers",
    "count_attention_linear_params",
    "nn",
]
