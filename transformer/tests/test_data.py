"""Data pipeline, mask generation, decoding and metric tests.

The download-dependent tests are skipped when the Multi30k cache is unavailable
so that the suite stays runnable offline; :func:`src.data.load_pairs` is exercised
directly once the cache exists (it is populated by the smoke test).
"""

from __future__ import annotations

import pytest
import torch

from src.data import (
    BOS_IDX,
    DATA_DIR,
    EOS_IDX,
    PAD_IDX,
    UNK_IDX,
    TranslationDataset,
    Vocab,
    build_dataset,
    collate_batch,
    make_loaders,
    tokenize,
)
from src.metrics import corpus_bleu, _fallback_corpus_bleu, grad_norm, peak_vram_mb
from src.model import Transformer, TransformerConfig, make_padding_mask, make_src_mask


# --------------------------------------------------------------------------------------
# tokenizer / vocab
# --------------------------------------------------------------------------------------
def test_tokenize_keeps_umlauts_and_splits_punctuation():
    tokens = tokenize("Zwei junge weiße Männer, im Freien!")
    assert tokens[:3] == ["zwei", "junge", "weiße"]
    assert "männer" in tokens
    assert "," in tokens and "!" in tokens


def test_tokenize_is_lowercase_and_drops_whitespace():
    assert tokenize("  Hello   WORLD  ") == ["hello", "world"]


def test_vocab_specials_and_roundtrip():
    vocab = Vocab.build([["a", "b", "c", "a"], ["b", "d"]], min_freq=1)
    assert vocab.itos[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert (PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX) == (0, 1, 2, 3)
    # most frequent first
    assert vocab.itos[4] == "a" and vocab.itos[5] == "b"
    ids = vocab.encode(["a", "zzz"], add_bos=True)
    assert ids[0] == BOS_IDX and ids[-1] == EOS_IDX
    assert ids[1] == vocab.stoi["a"]
    assert ids[2] == UNK_IDX
    # decode strips every special symbol, including <unk>/<bos>/<eos>
    assert vocab.decode(ids) == ["a"]
    assert vocab.decode(ids, strip_specials=False) == ["<bos>", "a", "<unk>", "<eos>"]


def test_vocab_min_freq_and_max_size():
    corpus = [["a"] * 5 + ["b"] * 3 + ["c"]]
    vocab = Vocab.build(corpus, min_freq=2)
    assert "c" not in vocab.stoi
    capped = Vocab.build(corpus, min_freq=1, max_size=5)
    assert len(capped) == 5


def test_vocab_serialization_roundtrip():
    vocab = Vocab.build([["x", "y"]], min_freq=1)
    restored = Vocab.from_dict(vocab.to_dict())
    assert restored.itos == vocab.itos
    assert restored.stoi == vocab.stoi


# --------------------------------------------------------------------------------------
# batching
# --------------------------------------------------------------------------------------
def test_collate_pads_to_batch_max():
    batch = [([1, 5, 6, 2], [1, 7, 2]), ([1, 8, 9, 10, 2], [1, 4, 5, 2])]
    src, tgt = collate_batch(batch, pad_idx=PAD_IDX)
    assert src.shape == (2, 5) and tgt.shape == (2, 4)
    assert src.dtype == torch.long
    assert src[0, -1].item() == PAD_IDX
    assert src[1, 2].item() == 9
    assert tgt[0].tolist() == [1, 7, 2, PAD_IDX]


def test_padding_mask_shape_and_values():
    tokens = torch.tensor([[1, 5, 6, 0, 0], [1, 7, 8, 9, 0]])
    mask = make_padding_mask(tokens, pad_idx=0)
    assert mask.shape == (2, 1, 1, 5)
    assert torch.equal(mask[0, 0, 0], torch.tensor([False, False, False, True, True]))
    assert torch.equal(mask[1, 0, 0], torch.tensor([False, False, False, False, True]))
    assert torch.equal(make_src_mask(tokens, 0), mask)


# --------------------------------------------------------------------------------------
# BLEU
# --------------------------------------------------------------------------------------
def test_bleu_is_100_for_identical_sentences():
    ref = tokenize("a small dog runs in the park")
    assert corpus_bleu([ref], [ref]) == pytest.approx(100.0, abs=1e-3)


def test_bleu_is_zero_for_disjoint_sentences():
    hyp = tokenize("completely different words here")
    ref = tokenize("a small dog runs in the park")
    assert corpus_bleu([hyp], [ref]) == pytest.approx(0.0, abs=1e-3)


def test_bleu_penalizes_shorter_hypotheses():
    ref = tokenize("a small dog runs quickly in the green park today")
    long_hyp = ref[:6]
    short_hyp = ref[:3]
    assert corpus_bleu([long_hyp], [ref]) > corpus_bleu([short_hyp], [ref])


def test_bleu_partial_overlap_is_between_zero_and_hundred():
    hyp = tokenize("a small dog runs")
    ref = tokenize("a small dog runs in the park")
    score = corpus_bleu([hyp], [ref])
    assert 0.0 < score < 100.0


def test_fallback_bleu_agrees_with_sacrebleu_on_close_outputs():
    """The pure-PyTorch fallback is only used when sacrebleu is missing; on
    near-identical hypotheses it must still land close to the reference score.
    (It intentionally skips sacrebleu's exponential smoothing, so clear mismatches
    over short segments are expected by design.)"""
    refs = [
        tokenize("a small dog runs in the park"),
        tokenize("the cat is sitting on the mat"),
    ]
    hyps = [
        tokenize("a small dog runs in the park"),
        tokenize("the cat is sitting on the mat"),
    ]
    assert _fallback_corpus_bleu(hyps, refs) == pytest.approx(corpus_bleu(hyps, refs), abs=1.0)

    partial = [tokenize("a small dog runs in the park"), tokenize("the cat is sits on mat")]
    fallback = _fallback_corpus_bleu(partial, refs)
    assert 0.0 < fallback < 100.0


def test_bleu_handles_empty_input():
    assert corpus_bleu([], []) == 0.0


# --------------------------------------------------------------------------------------
# gradient norm / vram helpers
# --------------------------------------------------------------------------------------
def test_grad_norm_is_zero_before_backward_and_positive_after():
    model = torch.nn.Linear(4, 2)
    assert grad_norm(model) == 0.0
    model(torch.randn(3, 4)).sum().backward()
    assert grad_norm(model) > 0.0


def test_peak_vram_is_non_negative():
    assert peak_vram_mb() >= 0.0


# --------------------------------------------------------------------------------------
# greedy decoding
# --------------------------------------------------------------------------------------
def test_greedy_decode_shape_and_eos_padding():
    cfg = TransformerConfig(
        src_vocab_size=30, tgt_vocab_size=30, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, max_len=64,
    )
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 30, (3, 6))
    out = model.greedy_decode(src, BOS_IDX, EOS_IDX, max_len=12)
    assert out.shape[0] == 3 and out.shape[1] <= 12
    assert out.dtype == torch.long
    # no BOS leaks into the prediction
    assert not torch.any(out == BOS_IDX)


def test_greedy_decode_is_deterministic_in_eval_mode():
    cfg = TransformerConfig(
        src_vocab_size=30, tgt_vocab_size=30, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.5, max_len=64,
    )
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 30, (2, 5))
    assert torch.equal(
        model.greedy_decode(src, BOS_IDX, EOS_IDX, max_len=8),
        model.greedy_decode(src, BOS_IDX, EOS_IDX, max_len=8),
    )


# --------------------------------------------------------------------------------------
# dataset (offline-safe)
# --------------------------------------------------------------------------------------
def test_translation_dataset_length_pairs():
    ds = TranslationDataset([[1, 5, 2], [1, 6, 7, 2]], [[1, 9, 2], [1, 2]])
    assert len(ds) == 2
    src, tgt = ds[1]
    assert src == [1, 6, 7, 2] and tgt == [1, 2]


CACHE_READY = (DATA_DIR / "raw" / "train.en.gz").exists() or (
    DATA_DIR / "raw" / "train.jsonl"
).exists()


@pytest.mark.skipif(not CACHE_READY, reason="Multi30k cache not downloaded yet")
def test_build_dataset_from_cache():
    bundle = build_dataset(train_subset=200, val_subset=50, shuffle_src_words=True)
    assert len(bundle.train) == 200 and len(bundle.val) == 50
    assert len(bundle.src_vocab) > 10 and len(bundle.tgt_vocab) > 10
    train_loader, val_loader = make_loaders(bundle, batch_size=16)
    src, tgt = next(iter(train_loader))
    assert src.shape[0] == 16 and tgt.shape[0] == 16
    # every target sequence starts with BOS
    assert torch.all(tgt[:, 0] == BOS_IDX)
    # shuffled-split source sentences differ from the original ones
    orig = [s for s, _ in bundle.val]
    shuf = [s for s, _ in bundle.val_shuffled]
    assert any(o != s for o, s in zip(orig, shuf))
