"""Positional encoding, feed-forward block and the residual/LayerNorm sublayer wrapper."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoid table added to embeddings (Vaswani et al., 2017, §3.5).

    PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
    PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))

    Args:
        d_model: embedding width.
        max_len: number of cached positions.
        dropout: dropout applied after the addition.
        use_pos_encoding: ablation switch (T2). When ``False`` the module is a
            pure dropout pass-through, i.e. the model becomes order-agnostic.

    Note: the table is a non-persistent buffer, so checkpoint dicts stay clean and
    the values are recomputed (identically) at load time.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        use_pos_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        self.use_pos_encoding = use_pos_encoding
        self.max_len = max_len

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:  # odd d_model: last column is left at sin() to keep shapes consistent
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(1)])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) -> (B, L, d_model) with PE added position-wise.

        The caller is expected to have scaled the embedding by ``sqrt(d_model)``
        (as in the reference implementation), hence no extra scaling here.
        """
        if self.use_pos_encoding:
            length = x.size(1)
            if length > self.pe.size(0):
                raise ValueError(
                    f"sequence length {length} exceeds cached PE size {self.pe.size(0)}"
                )
            # The embedding is scaled by sqrt(d_model) inside Encoder/Decoder so that
            # the PE magnitude and the learned embedding magnitude match.
            x = x + self.pe[:length].unsqueeze(0).to(x.dtype)
            return self.dropout(x)
        return self.dropout(x)


class PositionwiseFeedForward(nn.Module):
    """FFN(x) = W2 · ReLU(W1 · x + b1) + b2, with dropout between the layers."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class SublayerConnection(nn.Module):
    """LayerNorm(x + Dropout(sublayer(x))), i.e. the paper's post-LN residual block.

    Args:
        d_model: normalized width.
        dropout: dropout applied to the sublayer output.
        use_residual: ablation switch (T3). With ``False`` the sublayer output is
            normalized on its own, which removes the identity path entirely.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, use_residual: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.use_residual = use_residual

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        out = self.dropout(sublayer(x))
        if self.use_residual:
            out = x + out
        return self.norm(out)
