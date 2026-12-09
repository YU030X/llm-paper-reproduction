"""pytest fixtures shared by the test modules."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import Transformer, TransformerConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _deterministic() -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(False)


@pytest.fixture
def tiny_cfg() -> TransformerConfig:
    """Small but structurally complete config (dropout off for exact comparisons)."""
    return TransformerConfig(
        src_vocab_size=40,
        tgt_vocab_size=50,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        dropout=0.0,
        max_len=64,
        pad_idx=0,
    )


@pytest.fixture
def tiny_model(tiny_cfg) -> Transformer:
    model = Transformer(tiny_cfg)
    model.eval()
    return model


@pytest.fixture
def tiny_batch():
    torch.manual_seed(1234)
    src = torch.randint(4, 40, (2, 7))
    tgt = torch.randint(4, 50, (2, 6))
    return src, tgt
