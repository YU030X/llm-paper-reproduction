"""Hand-written BERT (Devlin et al., 2019) embeddings + SST-2 classification framework."""

import os

# transformers >= 5 tries to fetch compiled kernels from the HF Hub on first use of
# e.g. GELU. Disable that path up front: the plain PyTorch activations are numerically
# identical for our purposes and the runs stay fully offline/reproducible.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from .baseline import run_tfidf_lr  # noqa: E402
from .classifier import (
    BertClassifier,
    ClassificationHead,
    freeze_all_backbone,
    pool_hidden_states,
    unfreeze_all,
    unfreeze_last_k_layers,
)
from .data import build_dataloaders, collate_batch, load_texts_labels
from .embeddings import BertEmbeddings
from .metrics import (
    compute_metrics,
    count_parameters,
    peak_memory_mb,
    reset_peak_memory,
    trainable_parameter_names,
)
from .train import TrainConfig, evaluate, fit, set_seed, train_one_epoch

__all__ = [
    "BertEmbeddings",
    "BertClassifier",
    "ClassificationHead",
    "pool_hidden_states",
    "freeze_all_backbone",
    "unfreeze_last_k_layers",
    "unfreeze_all",
    "build_dataloaders",
    "collate_batch",
    "load_texts_labels",
    "run_tfidf_lr",
    "compute_metrics",
    "count_parameters",
    "trainable_parameter_names",
    "peak_memory_mb",
    "reset_peak_memory",
    "TrainConfig",
    "train_one_epoch",
    "evaluate",
    "fit",
    "set_seed",
]
