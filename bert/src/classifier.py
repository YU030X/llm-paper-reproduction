"""Hand-written classification head, pooling variants and fine-tuning freeze policies.

The pretrained backbone stays a Hugging Face ``BertModel`` (we do not re-implement
12 transformer layers — they were the subject of ``01-transformer``), but its input
``embeddings`` sub-module is replaced by our own :class:`~src.embeddings.BertEmbeddings`
with aligned weights, and everything above the encoder is hand-written:

    input_ids -> BertEmbeddings -> 12 x BertLayer -> bert_pool -> ClassificationHead -> logits

``bert_pool`` is either the ``[CLS]`` final hidden state or the attention-masked mean.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

from .embeddings import BertEmbeddings

POOLING_CHOICES = ("cls", "mean")


@contextlib.contextmanager
def _quiet_transformers():
    """Silence the per-checkpoint LOAD REPORT (the ``cls.*``/``pooler`` keys we
    intentionally drop would otherwise be printed on every construction)."""
    logger = logging.getLogger("transformers")
    previous = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(previous)


# --------------------------------------------------------------------------------------
# pooling + head
# --------------------------------------------------------------------------------------
def pool_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    pooling: str = "cls",
) -> torch.Tensor:
    """Aggregate (B, L, H) token states into a (B, H) sentence vector.

    Args:
        hidden_states: final encoder output.
        attention_mask: (B, L) with 1 for real tokens, 0 for padding. Required for
            ``"mean"`` unless every sequence has the same real length; padding must
            be excluded from the average or the vector is biased towards the
            representation of ``[PAD]``.
        pooling: ``"cls"`` (position 0) or ``"mean"`` (masked average).
    """
    if pooling == "cls":
        return hidden_states[:, 0]
    if pooling == "mean":
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)  # (B, L, 1)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts
    raise ValueError(f"pooling must be one of {POOLING_CHOICES}, got {pooling!r}")


class ClassificationHead(nn.Module):
    """Dropout + linear projection on top of a pooled sentence vector.

    Mirrors ``BertForSequenceClassification`` in the default configuration (a single
    linear layer); ``hidden_dim`` adds an optional tanh bottleneck.

    Args:
        hidden_size: width of the pooled vector (768 for bert-base).
        num_labels: number of output classes (2 for SST-2).
        dropout: dropout applied to the pooled vector *before* the projection.
        hidden_dim: optional intermediate width; ``None`` keeps a single linear.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 2,
        dropout: float = 0.1,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        if hidden_dim is None:
            self.dense = None
            self.out_proj = nn.Linear(hidden_size, num_labels)
        else:
            self.dense = nn.Linear(hidden_size, hidden_dim)
            self.act = nn.Tanh()
            self.out_proj = nn.Linear(hidden_dim, num_labels)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """pooled: (B, hidden_size) -> logits (B, num_labels)."""
        x = self.dropout(pooled)
        if self.dense is not None:
            x = self.act(self.dense(x))
        return self.out_proj(x)


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class BertClassifier(nn.Module):
    """BERT + pooling + classification head for sentence-level classification.

    Args:
        model_name: Hugging Face checkpoint id (``google-bert/bert-base-uncased``).
        num_labels: number of classes.
        random_init: B1 baseline — build the architecture from the pretrained
            *config* but skip weight loading (no pretraining knowledge).
        pooling: ``"cls"`` for B4 or ``"mean"`` for B5.
        handwritten_embeddings: mount our own ``BertEmbeddings`` (weights copied
            from the checkpoint) instead of Hugging Face's implementation.
        dropout: dropout of the classification head.
        hidden_dim: optional bottleneck width of the head.
        local_files_only: never touch the network (offline runs / tests).
        config: explicit ``BertConfig`` (tiny random model for tests); when given it
            implies ``random_init=True`` and no checkpoint is touched.
    """

    def __init__(
        self,
        model_name: str = "google-bert/bert-base-uncased",
        num_labels: int = 2,
        random_init: bool = False,
        pooling: str = "cls",
        handwritten_embeddings: bool = True,
        dropout: float = 0.1,
        hidden_dim: int | None = None,
        local_files_only: bool = False,
        config: BertConfig | None = None,
    ) -> None:
        super().__init__()
        if pooling not in POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {POOLING_CHOICES}, got {pooling!r}")

        self.model_name = model_name
        self.pooling = pooling
        self.random_init = random_init or config is not None
        self.uses_handwritten_embeddings = handwritten_embeddings

        with _quiet_transformers():
            if config is None:
                config = BertConfig.from_pretrained(
                    model_name, local_files_only=local_files_only
                )
            # The HF pooler (tanh(W·h_cls)) is dropped on purpose: our head consumes
            # the raw final [CLS] state, so a pooler would be dead parameters.
            if self.random_init:
                self.backbone = BertModel(config, add_pooling_layer=False)
            else:
                self.backbone = BertModel.from_pretrained(
                    model_name,
                    config=config,
                    add_pooling_layer=False,
                    local_files_only=local_files_only,
                )

        self.hidden_size = int(config.hidden_size)
        if handwritten_embeddings:
            self.backbone.embeddings = BertEmbeddings.from_hf(self.backbone.embeddings)

        self.head = ClassificationHead(
            hidden_size=self.hidden_size,
            num_labels=num_labels,
            dropout=dropout,
            hidden_dim=hidden_dim,
        )

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids (B, L) -> logits (B, num_labels)."""
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = pool_hidden_states(output.last_hidden_state, attention_mask, self.pooling)
        return self.head(pooled)

    # ------------------------------------------------------------------ backbone access
    @property
    def layers(self) -> nn.ModuleList:
        """The 12 ``BertLayer`` blocks of the encoder."""
        return self.backbone.encoder.layer

    def num_layers(self) -> int:
        return len(self.layers)


# --------------------------------------------------------------------------------------
# freeze policies (B2 / B3 / B4)
# --------------------------------------------------------------------------------------
def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def freeze_all_backbone(model: BertClassifier) -> None:
    """B2 — everything but the classification head is frozen.

    The frozen encoder still runs a forward pass (gradients are not computed but
    activations are stored), so this saves optimizer state and backward compute for
    the encoder, not all memory.
    """
    _set_requires_grad(model.backbone, False)
    _set_requires_grad(model.head, True)


def unfreeze_last_k_layers(model: BertClassifier, k: int = 2) -> None:
    """B3 — freeze the encoder except the last ``k`` layers; head stays trainable.

    Embeddings and layers ``0 .. n-k-1`` remain frozen: the low-level lexical and
    syntactic features are shared with the pretraining task, so adapting them on
    67k SST-2 examples mostly risks catastrophic forgetting.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    n = model.num_layers()
    _set_requires_grad(model.backbone, False)
    start = max(n - k, 0)
    for layer_idx in range(start, n):
        _set_requires_grad(model.layers[layer_idx], True)
    _set_requires_grad(model.head, True)


def unfreeze_all(model: BertClassifier) -> None:
    """B4 — plain full-parameter fine-tuning."""
    _set_requires_grad(model.backbone, True)
    _set_requires_grad(model.head, True)
