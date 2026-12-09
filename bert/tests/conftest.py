"""Shared pytest fixtures.

Heavy objects (the real BERT checkpoint, the SST-2 split) are session-scoped and
loaded at most once. Tests that need the real checkpoint skip cleanly when the
weights are not in the local Hugging Face cache and the network is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_NAME = "google-bert/bert-base-uncased"


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def tiny_config():
    """A ~2M-parameter BERT config so structural tests run in well under a second.

    ``vocab_size`` matches the real tokenizer (30522) so the SST-2 pipeline can feed
    its token ids straight in; everything else is shrunk.
    """
    from transformers import BertConfig

    return BertConfig(
        vocab_size=30522,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=2,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )


@pytest.fixture(scope="session")
def tiny_model(tiny_config):
    from src.classifier import BertClassifier

    torch.manual_seed(0)
    return BertClassifier(config=tiny_config)


@pytest.fixture(scope="session")
def hf_model():
    """Pretrained ``BertModel`` without the pooler, or a skip if uncached/offline."""
    from transformers import BertModel

    try:
        model = BertModel.from_pretrained(
            MODEL_NAME, add_pooling_layer=False, local_files_only=True
        )
    except Exception:  # noqa: BLE001 - network / cache miss both land here
        pytest.skip(f"{MODEL_NAME} not available in the local HF cache")
    return model.eval()


@pytest.fixture(scope="session")
def tokenizer(hf_model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)


@pytest.fixture(scope="session")
def sst2_splits():
    """64 train / 64 validation SST-2 examples from the shared split."""
    from src.data import load_raw_splits

    try:
        splits = load_raw_splits(max_train_samples=64, max_val_samples=64, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("stanfordnlp/sst2 not available in the local HF cache")
    return splits
