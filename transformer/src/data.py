"""Multi30k En-De loading, tokenization, vocabulary and batching.

Data acquisition strategy (first source that succeeds wins, results are cached):

1. GitHub raw mirror ``multi30k/dataset`` (gzipped task-1 raw files)
2. Hugging Face dataset ``bentrevett/multi30k`` (JSONL files)

Everything is cached under ``01-transformer/data/`` so offline reruns work.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]
PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GITHUB_RAW = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw"
HF_BASE = "https://huggingface.co/datasets/bentrevett/multi30k/resolve/main"

# split name -> (github file suffixes, huggingface file stem)
SPLIT_FILES = {
    "train": ("train", "train"),
    "val": ("val", "val"),
    "test": ("test_2016_flickr", "test"),
}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase whitespace/punctuation tokenizer that keeps Unicode letters.

    ``\\w`` is Unicode-aware in Python 3, so German umlauts survive tokenization.
    """
    return _TOKEN_RE.findall(text.lower().strip())


# --------------------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------------------
def _download(url: str, dest: Path, timeout: float = 60.0) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            return False
        with open(tmp, "wb") as fh:
            fh.write(data)
        tmp.replace(dest)
        return True
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        print(f"[data] {url} failed: {exc}")
        if tmp.exists():
            tmp.unlink()
        return False


def _load_github_pair(split: str) -> tuple[list[str], list[str]] | None:
    stem = SPLIT_FILES[split][0]
    raw_dir = DATA_DIR / "raw"
    en_gz, de_gz = raw_dir / f"{stem}.en.gz", raw_dir / f"{stem}.de.gz"
    if not (_download(f"{GITHUB_RAW}/{stem}.en.gz", en_gz) and
            _download(f"{GITHUB_RAW}/{stem}.de.gz", de_gz)):
        return None
    try:
        en = gzip.decompress(en_gz.read_bytes()).decode("utf-8").splitlines()
        de = gzip.decompress(de_gz.read_bytes()).decode("utf-8").splitlines()
    except OSError:
        return None  # corrupted cache -> let the caller try the other mirror
    if len(en) != len(de) or not en:
        return None
    return en, de


def _load_hf_pair(split: str) -> tuple[list[str], list[str]] | None:
    stem = SPLIT_FILES[split][1]
    dest = DATA_DIR / "raw" / f"{stem}.jsonl"
    if not _download(f"{HF_BASE}/{stem}.jsonl", dest):
        return None
    en, de = [], []
    try:
        with open(dest, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                en.append(rec["en"].strip())
                de.append(rec["de"].strip())
    except (OSError, json.JSONDecodeError, KeyError):
        return None
    if len(en) != len(de) or not en:
        return None
    return en, de


def load_pairs(split: str) -> tuple[list[str], list[str]]:
    """Return (english, german) sentence pairs for ``train`` / ``val`` / ``test``."""
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}")
    for loader in (_load_github_pair, _load_hf_pair):
        pair = loader(split)
        if pair is not None:
            return pair
    raise RuntimeError(
        f"could not fetch the Multi30k {split} split from any mirror; "
        f"check the network or drop the files manually into {DATA_DIR / 'raw'}"
    )


# --------------------------------------------------------------------------------------
# vocabulary
# --------------------------------------------------------------------------------------
@dataclass
class Vocab:
    """Token <-> id mapping with the four special symbols at ids 0..3."""

    itos: list[str] = field(default_factory=lambda: list(SPECIALS))
    stoi: dict[str, int] = field(default_factory=lambda: {t: i for i, t in enumerate(SPECIALS)})
    pad_idx: int = PAD_IDX
    bos_idx: int = BOS_IDX
    eos_idx: int = EOS_IDX
    unk_idx: int = UNK_IDX

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, tokenized: list[list[str]], min_freq: int = 2, max_size: int | None = None) -> "Vocab":
        freq: dict[str, int] = {}
        for tokens in tokenized:
            for tok in tokens:
                freq[tok] = freq.get(tok, 0) + 1
        items = sorted(
            ((t, c) for t, c in freq.items() if c >= min_freq and t not in SPECIALS),
            key=lambda kv: (-kv[1], kv[0]),
        )
        if max_size is not None:
            items = items[: max(0, max_size - len(SPECIALS))]
        itos = list(SPECIALS) + [t for t, _ in items]
        return cls(itos=itos, stoi={t: i for i, t in enumerate(itos)})

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, self.unk_idx) for t in tokens]
        if add_bos:
            ids = [self.bos_idx] + ids
        if add_eos:
            ids = ids + [self.eos_idx]
        return ids

    def decode(self, ids, strip_specials: bool = True) -> list[str]:
        out = [self.itos[i] for i in ids if 0 <= i < len(self.itos)]
        if strip_specials:
            out = [t for t in out if t not in SPECIALS]
        return out

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocab":
        itos = payload["itos"]
        return cls(itos=itos, stoi={t: i for i, t in enumerate(itos)})


# --------------------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------------------
class TranslationDataset(Dataset):
    """Pre-tokenized parallel corpus returning (src_ids, tgt_ids).

    Sequences are expected to be already truncated by :func:`build_dataset`.
    """

    def __init__(self, src_ids: list[list[int]], tgt_ids: list[list[int]]):
        if len(src_ids) != len(tgt_ids):
            raise ValueError("src_ids and tgt_ids must be parallel")
        self.src = src_ids
        self.tgt = tgt_ids

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, idx: int):
        return self.src[idx], self.tgt[idx]


def _truncate(ids: list[int], max_len: int, eos_idx: int = EOS_IDX) -> list[int]:
    """Keep at most ``max_len`` tokens, always preserving the trailing EOS."""
    if len(ids) <= max_len:
        return ids
    return ids[: max_len - 1] + [eos_idx]


def collate_batch(batch, pad_idx: int = PAD_IDX):
    """Pad a list of (src, tgt) id lists into (B, Ls) and (B, Lt) int64 tensors."""
    src_seqs, tgt_seqs = zip(*batch)
    src_len = max(len(s) for s in src_seqs)
    tgt_len = max(len(t) for t in tgt_seqs)

    def _pad(seqs, length):
        out = torch.full((len(seqs), length), pad_idx, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    return _pad(src_seqs, src_len), _pad(tgt_seqs, tgt_len)


@dataclass
class DataBundle:
    """Everything the trainer needs for one experiment."""

    train: Dataset
    val: Dataset
    src_vocab: Vocab
    tgt_vocab: Vocab
    src_pad_idx: int = PAD_IDX
    tgt_pad_idx: int = PAD_IDX
    src_bos_idx: int = BOS_IDX
    tgt_bos_idx: int = BOS_IDX
    src_eos_idx: int = EOS_IDX
    tgt_eos_idx: int = EOS_IDX
    val_shuffled: Dataset | None = None

    def stats(self) -> dict:
        return {
            "train_size": len(self.train),
            "val_size": len(self.val),
            "src_vocab_size": len(self.src_vocab),
            "tgt_vocab_size": len(self.tgt_vocab),
        }


def build_dataset(
    min_freq: int = 2,
    max_vocab: int | None = None,
    max_len: int = 100,
    batch_size: int = 64,
    seed: int = 42,
    train_subset: int | None = None,
    val_subset: int | None = None,
    shuffle_src_words: bool = False,
    num_workers: int = 0,
) -> DataBundle:
    """Download (or reuse) Multi30k, build vocabularies and return a :class:`DataBundle`.

    Args:
        min_freq: minimum token frequency kept in the vocabulary.
        max_vocab: optional cap on vocabulary size (including specials).
        max_len: per-sequence truncation length.
        batch_size: stored on the bundle for convenience (dataloaders are built by
            :meth:`DataBundle.make_loaders` via :func:`make_loaders`).
        seed: used when shuffling source word order.
        train_subset / val_subset: take only the first N pairs (smoke tests).
        shuffle_src_words: randomly permute the *source* tokens of the validation
            split, used for the T0/T2 word-order sensitivity metric.
    """
    tr_en, tr_de = load_pairs("train")
    va_en, va_de = load_pairs("val")
    if train_subset is not None:
        tr_en, tr_de = tr_en[:train_subset], tr_de[:train_subset]
    if val_subset is not None:
        va_en, va_de = va_en[:val_subset], va_de[:val_subset]

    tr_src_tok = [tokenize(s) for s in tr_en]
    tr_tgt_tok = [tokenize(s) for s in tr_de]
    va_src_tok = [tokenize(s) for s in va_en]
    va_tgt_tok = [tokenize(s) for s in va_de]

    src_vocab = Vocab.build(tr_src_tok, min_freq=min_freq, max_size=max_vocab)
    tgt_vocab = Vocab.build(tr_tgt_tok, min_freq=min_freq, max_size=max_vocab)

    def _encode(tok_lists, vocab, add_bos):
        return [
            _truncate(vocab.encode(t, add_bos=add_bos, add_eos=True), max_len)
            for t in tok_lists
        ]

    train = TranslationDataset(
        _encode(tr_src_tok, src_vocab, False),
        _encode(tr_tgt_tok, tgt_vocab, True),
    )
    val = TranslationDataset(
        _encode(va_src_tok, src_vocab, False),
        _encode(va_tgt_tok, tgt_vocab, True),
    )

    val_shuffled = None
    if shuffle_src_words:
        rng = random.Random(seed)
        shuffled_tok = []
        for toks in va_src_tok:
            copy = list(toks)
            rng.shuffle(copy)
            shuffled_tok.append(copy)
        val_shuffled = TranslationDataset(
            _encode(shuffled_tok, src_vocab, False),
            _encode(va_tgt_tok, tgt_vocab, True),
        )

    return DataBundle(
        train=train,
        val=val,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        val_shuffled=val_shuffled,
    )


def make_loaders(
    bundle: DataBundle,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Train (shuffled) and validation (ordered) loaders with the padding collate_fn."""
    pad = bundle.src_pad_idx
    train_loader = DataLoader(
        bundle.train,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        bundle.val,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
