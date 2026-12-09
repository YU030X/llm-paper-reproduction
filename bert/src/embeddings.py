"""Hand-written BERT input embeddings (Devlin et al., 2019, §3.1).

    E(input) = LayerNorm(TokEmb + SegEmb + PosEmb)

The module is a drop-in replacement for ``transformers``' ``BertEmbeddings``:
call :meth:`BertEmbeddings.load_from_hf` once and the forward output matches the
official implementation (dropout disabled) up to floating-point noise.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

# google-bert/bert-base-uncased
BERT_BASE = {
    "vocab_size": 30522,
    "hidden_size": 768,
    "max_position_embeddings": 512,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
    "hidden_dropout_prob": 0.1,
    "pad_token_id": 0,
}

# key -> our parameter name
_HF_STATE_MAP = {
    "word_embeddings.weight": "word_embeddings.weight",
    "position_embeddings.weight": "position_embeddings.weight",
    "token_type_embeddings.weight": "token_type_embeddings.weight",
    "LayerNorm.weight": "LayerNorm.weight",
    "LayerNorm.bias": "LayerNorm.bias",
}


class BertEmbeddings(nn.Module):
    """Token + position + segment embeddings, LayerNorm, dropout.

    Args:
        vocab_size: size of the word-piece vocabulary.
        hidden_size: embedding width (``d_model``).
        max_position_embeddings: length of the learned position table.
        type_vocab_size: number of segments (2 for BERT: sentence A / B).
        layer_norm_eps: LayerNorm epsilon; 1e-12 for the original BERT.
        hidden_dropout_prob: dropout probability after the LayerNorm.
        pad_token_id: index of ``[PAD]``; its word vector stays at zero-init but
            no padding_idx masking is applied (BERT's table is fully trained).
    """

    def __init__(
        self,
        vocab_size: int = BERT_BASE["vocab_size"],
        hidden_size: int = BERT_BASE["hidden_size"],
        max_position_embeddings: int = BERT_BASE["max_position_embeddings"],
        type_vocab_size: int = BERT_BASE["type_vocab_size"],
        layer_norm_eps: float = BERT_BASE["layer_norm_eps"],
        hidden_dropout_prob: float = BERT_BASE["hidden_dropout_prob"],
        pad_token_id: int = BERT_BASE["pad_token_id"],
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = pad_token_id

        self.word_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values_length: int = 0,
        cache_length: int = 0,
    ) -> torch.Tensor:
        """input_ids: (B, L) -> (B, L, hidden_size).

        ``position_ids`` defaults to ``0..L-1`` (BERT is position-absolute, not
        offset by padding), ``token_type_ids`` defaults to all zeros (single
        segment), matching the official implementation on a classification input.
        ``inputs_embeds`` / ``past_key_values_length`` / ``cache_length`` keep
        the signature compatible with both HF ``transformers`` 4.x and 5.x.
        """
        offset = past_key_values_length or cache_length
        if input_ids is None and inputs_embeds is None:
            raise ValueError("either input_ids or inputs_embeds must be given")
        if input_ids is not None:
            if input_ids.dim() != 2:
                raise ValueError(f"input_ids must be (B, L), got {tuple(input_ids.shape)}")
            batch_size, seq_length = input_ids.shape
        else:
            if inputs_embeds.dim() != 3:
                raise ValueError(
                    f"inputs_embeds must be (B, L, H), got {tuple(inputs_embeds.shape)}"
                )
            batch_size, seq_length = inputs_embeds.shape[:2]
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        if seq_length + offset > self.max_position_embeddings:
            raise ValueError(
                f"sequence length {seq_length} > max_position_embeddings "
                f"{self.max_position_embeddings}"
            )

        if position_ids is None:
            position_ids = torch.arange(
                offset, seq_length + offset, device=device
            ).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, seq_length)

        if token_type_ids is None:
            token_type_ids = torch.zeros(
                (batch_size, seq_length), dtype=torch.long, device=device
            )

        embeddings = (
            self.word_embeddings(input_ids) if input_ids is not None else inputs_embeds
        )
        embeddings = embeddings + self.token_type_embeddings(token_type_ids)
        embeddings = embeddings + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(embeddings))

    # ------------------------------------------------------------------ weight IO
    def load_from_hf(self, hf_embeddings: Any, strict: bool = True) -> "BertEmbeddings":
        """Copy weights from a Hugging Face ``BertEmbeddings`` module (or state dict).

        Sizes are checked before copying, so a config mismatch fails loudly instead
        of silently producing garbage features.
        """
        state = _as_state_dict(hf_embeddings)
        missing = [k for k in _HF_STATE_MAP if k not in state]
        if missing and strict:
            raise KeyError(f"HF embeddings state dict is missing keys: {missing}")

        our = dict(self.named_parameters())
        with torch.no_grad():
            for hf_key, our_key in _HF_STATE_MAP.items():
                if hf_key not in state:
                    continue
                src = state[hf_key]
                dst = our[our_key]
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"shape mismatch for {our_key}: HF {tuple(src.shape)} "
                        f"vs ours {tuple(dst.shape)}"
                    )
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return self

    @classmethod
    def from_hf(cls, hf_embeddings: Any) -> "BertEmbeddings":
        """Build a :class:`BertEmbeddings` whose architecture mirrors ``hf_embeddings``."""
        state = _as_state_dict(hf_embeddings)
        module = hf_embeddings if isinstance(hf_embeddings, nn.Module) else None
        layer_norm_eps = 1e-12
        dropout_p = 0.1
        pad_token_id = 0
        if module is not None:
            layer_norm_eps = float(module.LayerNorm.eps)
            dropout_p = float(module.dropout.p)
            pad_token_id = module.word_embeddings.padding_idx or 0
        emb = cls(
            vocab_size=state["word_embeddings.weight"].shape[0],
            hidden_size=state["word_embeddings.weight"].shape[1],
            max_position_embeddings=state["position_embeddings.weight"].shape[0],
            type_vocab_size=state["token_type_embeddings.weight"].shape[0],
            layer_norm_eps=layer_norm_eps,
            hidden_dropout_prob=dropout_p,
            pad_token_id=pad_token_id,
        )
        return emb.load_from_hf(hf_embeddings)


def _as_state_dict(hf_embeddings: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(hf_embeddings, nn.Module):
        return hf_embeddings.state_dict()
    if isinstance(hf_embeddings, Mapping):
        return hf_embeddings
    raise TypeError(
        "hf_embeddings must be a nn.Module or a state dict, got "
        f"{type(hf_embeddings)!r}"
    )
