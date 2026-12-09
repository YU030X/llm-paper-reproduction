"""Numerical alignment of the hand-written embeddings against Hugging Face."""

from __future__ import annotations

import pytest
import torch

from src.embeddings import BertEmbeddings

TOL = 1e-5


def _encode(tokenizer, sentences, pad=True):
    return tokenizer(
        sentences,
        padding=pad,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )


def test_matches_hf_embeddings_padded_batch(hf_model, tokenizer):
    """Hand-written output must equal ``BertModel.embeddings`` to < 1e-5."""
    sentences = [
        "hide new secretions from the parental units",
        "contains no wit , only labored gags",
        "that loves its characters and communicates something rather beautiful about human nature",
        "short",
    ]
    enc = _encode(tokenizer, sentences)
    ours = BertEmbeddings.from_hf(hf_model.embeddings).eval()

    with torch.no_grad():
        got = ours(enc["input_ids"], enc["token_type_ids"])
        expected = hf_model.embeddings(enc["input_ids"], enc["token_type_ids"])

    assert got.shape == expected.shape == (4, enc["input_ids"].shape[1], 768)
    max_diff = (got - expected).abs().max().item()
    assert max_diff < TOL, f"max abs diff {max_diff:.3e} exceeds {TOL}"


def test_matches_hf_embeddings_token_type_ids(hf_model, tokenizer):
    """Two-segment inputs must also line up (segment embedding actually used)."""
    enc = _encode(tokenizer, ["a b c d e f"], pad=True)
    length = enc["input_ids"].shape[1]
    token_type_ids = torch.zeros_like(enc["input_ids"])
    token_type_ids[:, length // 2 :] = 1
    ours = BertEmbeddings.from_hf(hf_model.embeddings).eval()

    with torch.no_grad():
        got = ours(enc["input_ids"], token_type_ids)
        expected = hf_model.embeddings(enc["input_ids"], token_type_ids)
    assert (got - expected).abs().max().item() < TOL


def test_matches_hf_single_sequence_no_padding(hf_model, tokenizer):
    enc = _encode(tokenizer, ["i loved it"], pad=False)
    ours = BertEmbeddings.from_hf(hf_model.embeddings).eval()
    with torch.no_grad():
        got = ours(enc["input_ids"])
        expected = hf_model.embeddings(enc["input_ids"])
    assert torch.allclose(got, expected, atol=TOL)


def test_weights_copied_exactly(hf_model):
    ours = BertEmbeddings.from_hf(hf_model.embeddings)
    reference = hf_model.embeddings.state_dict()
    assert torch.equal(
        ours.word_embeddings.weight, reference["word_embeddings.weight"]
    )
    assert torch.equal(
        ours.position_embeddings.weight, reference["position_embeddings.weight"]
    )
    assert torch.equal(
        ours.token_type_embeddings.weight, reference["token_type_embeddings.weight"]
    )
    assert torch.equal(ours.LayerNorm.weight, reference["LayerNorm.weight"])
    assert torch.equal(ours.LayerNorm.bias, reference["LayerNorm.bias"])


def test_position_ids_default_is_contiguous():
    """Positions are absolute 0..L-1 - a padded batch must not shift them."""
    emb = BertEmbeddings(
        vocab_size=20, hidden_size=8, max_position_embeddings=16, hidden_dropout_prob=0.0
    )
    ids = torch.zeros(2, 5, dtype=torch.long)
    out = emb(ids, position_ids=None)
    expected = emb(
        ids,
        position_ids=torch.arange(5).unsqueeze(0).expand(2, 5),
    )
    assert torch.allclose(out, expected)


def test_layer_norm_is_last_step_and_dropout_bypassed_in_eval():
    emb = BertEmbeddings(
        vocab_size=20, hidden_size=8, max_position_embeddings=16, hidden_dropout_prob=0.5
    ).eval()
    ids = torch.randint(0, 20, (3, 6))
    with torch.no_grad():
        out = emb(ids)
    # LayerNorm over the hidden dim -> per-token mean ~0, std ~1
    assert out.mean(dim=-1).abs().max().item() < 1e-4
    assert (out.std(dim=-1, unbiased=False) - 1).abs().max().item() < 1e-3


def test_rejects_sequences_longer_than_position_table():
    emb = BertEmbeddings(
        vocab_size=20, hidden_size=8, max_position_embeddings=8, hidden_dropout_prob=0.0
    )
    with pytest.raises(ValueError, match="max_position_embeddings"):
        emb(torch.zeros(1, 9, dtype=torch.long))


def test_load_from_hf_rejects_shape_mismatch():
    other = BertEmbeddings(
        vocab_size=20, hidden_size=8, max_position_embeddings=16, type_vocab_size=2
    )
    target = BertEmbeddings(
        vocab_size=20, hidden_size=16, max_position_embeddings=16, type_vocab_size=2
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        target.load_from_hf(other)
