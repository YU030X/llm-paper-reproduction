"""Hand-written LoRA (Hu et al., 2021) for BERT on SST-2 — no `peft` in this package."""

from .data import DataConfig, build_dataloaders, load_sst2, set_seed, tokenize_splits
from .lora import (
    LoRALinear,
    adapter_size_kb,
    adapter_state_dict,
    count_parameters,
    freeze_parameters,
    get_lora_modules,
    inject_lora,
    load_adapter,
    lora_parameters,
    merge_all_lora,
    save_adapter,
    unmerge_all_lora,
)
from .metrics import (
    MetricsAccumulator,
    compute_metrics,
    cuda_memory_mb,
    grad_norm,
    track_peak_memory,
)
from .model import MODEL_NAME, PLACEMENTS, ModelBundle, build_model, resolve_targets
from .train import TrainConfig, evaluate, predict, train_model

__all__ = [
    "LoRALinear",
    "inject_lora",
    "freeze_parameters",
    "merge_all_lora",
    "unmerge_all_lora",
    "save_adapter",
    "load_adapter",
    "adapter_state_dict",
    "adapter_size_kb",
    "count_parameters",
    "get_lora_modules",
    "lora_parameters",
    "MODEL_NAME",
    "PLACEMENTS",
    "ModelBundle",
    "build_model",
    "resolve_targets",
    "DataConfig",
    "build_dataloaders",
    "load_sst2",
    "tokenize_splits",
    "set_seed",
    "compute_metrics",
    "MetricsAccumulator",
    "cuda_memory_mb",
    "track_peak_memory",
    "grad_norm",
    "TrainConfig",
    "train_model",
    "evaluate",
    "predict",
]
