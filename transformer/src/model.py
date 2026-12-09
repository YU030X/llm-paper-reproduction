"""Encoder/Decoder/Transformer assembly, mask utilities and greedy decoding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .layers import PositionwiseFeedForward, SinusoidalPositionalEncoding, SublayerConnection


# --------------------------------------------------------------------------------------
# masks
# --------------------------------------------------------------------------------------
def make_padding_mask(tokens: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """(B, L) token ids -> (B, 1, 1, L) boolean mask, True where the token is padding."""
    return (tokens == pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(size: int, device: torch.device | None = None) -> torch.Tensor:
    """(1, 1, L, L) upper-triangular mask, True above the diagonal (future positions)."""
    mask = torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


def make_src_mask(src: torch.Tensor, pad_idx: int) -> torch.Tensor:
    return make_padding_mask(src, pad_idx)


def make_tgt_mask(tgt: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Combine causal and target padding masks -> (B, 1, L, L)."""
    padding = make_padding_mask(tgt, pad_idx)
    causal = make_causal_mask(tgt.size(1), tgt.device)
    return padding | causal


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
@dataclass
class TransformerConfig:
    """Hyper-parameters of the architecture (architectural ablations live here)."""

    src_vocab_size: int = 8000
    tgt_vocab_size: int = 8000
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.1
    max_len: int = 512
    pad_idx: int = 0
    use_scale: bool = True
    use_pos_encoding: bool = True
    use_residual: bool = True

    @classmethod
    def from_dict(cls, cfg: dict) -> "TransformerConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in cfg.items() if k in known})


# --------------------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    """self-attention + position-wise FFN, each wrapped in a residual/LayerNorm block."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, use_scale=cfg.use_scale
        )
        self.feed_forward = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sublayer = nn.ModuleList(
            SublayerConnection(cfg.d_model, cfg.dropout, use_residual=cfg.use_residual)
            for _ in range(2)
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """x: (B, L, d_model)."""
        if return_attn:
            attn_out, attn = self.self_attn(x, x, x, src_mask, return_attn=True)
            x = self.sublayer[0](x, lambda _: attn_out)
        else:
            attn = None
            x = self.sublayer[0](x, lambda _: self.self_attn(x, x, x, src_mask))
        x = self.sublayer[1](x, self.feed_forward)
        if return_attn:
            return x, attn
        return x


class DecoderLayer(nn.Module):
    """masked self-attention + cross-attention + FFN."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, use_scale=cfg.use_scale
        )
        self.src_attn = MultiHeadAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, use_scale=cfg.use_scale
        )
        self.feed_forward = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sublayer = nn.ModuleList(
            SublayerConnection(cfg.d_model, cfg.dropout, use_residual=cfg.use_residual)
            for _ in range(3)
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """x: (B, Lt, d_model), memory: (B, Ls, d_model)."""
        attn = None
        if return_attn:
            self_out, attn = self.self_attn(x, x, x, tgt_mask, return_attn=True)
        else:
            self_out = self.self_attn(x, x, x, tgt_mask)
        x = self.sublayer[0](x, lambda _: self_out)
        x = self.sublayer[1](x, lambda _: self.src_attn(x, memory, memory, src_mask))
        x = self.sublayer[2](x, self.feed_forward)
        if return_attn:
            return x, attn
        return x


class Encoder(nn.Module):
    """embedding * sqrt(d_model) + PE, then N identical layers, then a final LayerNorm."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.embed = nn.Embedding(cfg.src_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx)
        self.pos_enc = SinusoidalPositionalEncoding(
            cfg.d_model, cfg.max_len, cfg.dropout, use_pos_encoding=cfg.use_pos_encoding
        )
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor | None = None):
        x = self.embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class Decoder(nn.Module):
    """target embedding + PE, N layers with cross-attention, final LayerNorm."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.embed = nn.Embedding(cfg.tgt_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx)
        self.pos_enc = SinusoidalPositionalEncoding(
            cfg.d_model, cfg.max_len, cfg.dropout, use_pos_encoding=cfg.use_pos_encoding
        )
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """Returns (B, Lt, d_model); with ``return_attn`` also the last layer's
        self-attention weights (B, H, Lt, Lt)."""
        x = self.embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        attn = None
        for layer in self.layers:
            if return_attn:
                x, attn = layer(x, memory, tgt_mask, src_mask, return_attn=True)
            else:
                x = layer(x, memory, tgt_mask, src_mask)
        x = self.norm(x)
        if return_attn:
            return x, attn
        return x


class Transformer(nn.Module):
    """Full encoder-decoder Transformer with an output projection over the target vocab."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.generator = nn.Linear(cfg.d_model, cfg.tgt_vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Xavier-uniform for projection/embedding matrices, zeros for biases."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight)
            module.weight.data[module.padding_idx].zero_()

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        return self.encoder(src, src_mask)

    def decode(
        self,
        memory: torch.Tensor,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor | None,
        src_mask: torch.Tensor | None,
        return_attn: bool = False,
    ):
        return self.decoder(tgt, memory, tgt_mask, src_mask, return_attn=return_attn)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, return_attn: bool = False):
        """src: (B, Ls), tgt: (B, Lt) -> logits (B, Lt, tgt_vocab_size)."""
        src_mask = make_src_mask(src, self.cfg.pad_idx)
        tgt_mask = make_tgt_mask(tgt, self.cfg.pad_idx)
        memory = self.encode(src, src_mask)
        if return_attn:
            hidden, attn = self.decode(memory, tgt, tgt_mask, src_mask, return_attn=True)
            return self.generator(hidden), attn
        hidden = self.decode(memory, tgt, tgt_mask, src_mask)
        return self.generator(hidden)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 64,
        src_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batch greedy decoding.

        Uses the cached ``src_mask`` when supplied (avoids recomputing it per step)
        and keeps per-sample finished flags so a padded tail does not change the
        output length distribution. Returns (B, L) token ids *without* the leading
        BOS; sequences shorter than the batch max are padded with ``eos_idx``.
        """
        self.eval()
        batch = src.size(0)
        if src_mask is None:
            src_mask = make_src_mask(src, self.cfg.pad_idx)
        memory = self.encode(src, src_mask)

        ys = torch.full((batch, 1), bos_idx, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            tgt_mask = make_causal_mask(ys.size(1), ys.device)
            hidden = self.decode(memory, ys, tgt_mask, src_mask)
            logits = self.generator(hidden[:, -1])
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(
                finished, torch.full_like(next_tok, eos_idx), next_tok
            )
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | next_tok.eq(eos_idx)
            if bool(finished.all()):
                break
        return ys[:, 1:]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
