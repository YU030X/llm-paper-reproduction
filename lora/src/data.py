"""SST-2 loading and tokenisation for the BERT classifier."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

SST2_NAME = "stanfordnlp/sst2"


@dataclass
class DataConfig:
    """Everything that determines the tensors handed to the model."""

    max_length: int = 128
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 0
    seed: int = 42
    test_size: float = 0.5


def load_sst2(
    seed: int = 42,
    max_train: int | None = None,
    max_eval: int | None = None,
    test_size: float = 0.5,
):
    """SST-2 splits with an optional subsample (used by the smoke test).

    The official SST-2 ``test`` split is *unlabelled* (every label is ``-1``, standard
    GLUE practice), so it is dropped. The 872 labelled validation examples are split
    in two strata-preserving halves: ``validation`` drives model selection and ``test``
    is held out for the numbers we report.
    """
    raw = load_dataset(SST2_NAME)
    raw.pop("test", None)

    labelled = raw["validation"].filter(lambda ex: ex["label"] >= 0)
    halves = labelled.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label")
    raw["validation"] = halves["train"]
    raw["test"] = halves["test"]

    for split in raw:
        raw[split] = raw[split].filter(lambda ex: ex["label"] >= 0)

    if max_train is not None and max_train < len(raw["train"]):
        raw["train"] = raw["train"].shuffle(seed=seed).select(range(max_train))
    if max_eval is not None:
        for split in ("validation", "test"):
            if max_eval < len(raw[split]):
                raw[split] = raw[split].shuffle(seed=seed).select(range(max_eval))
    return raw


def tokenize_splits(
    raw: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
) -> DatasetDict:
    """Tokenise ``sentence`` -> input_ids / attention_mask / labels (model-ready)."""

    def _map(batch):
        enc = tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        enc["labels"] = batch["label"]
        return enc

    tokenized = raw.map(_map, batched=True, remove_columns=raw["train"].column_names)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


def collate_fn(tokenizer: PreTrainedTokenizerBase):
    """Dynamic padding to the longest sequence in the batch (saves VRAM)."""

    def _collate(features: list[dict]) -> dict[str, torch.Tensor]:
        batch = tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([int(f["labels"]) for f in features], dtype=torch.long)
        return batch

    return _collate


def build_dataloaders(
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
    max_train: int | None = None,
    max_eval: int | None = None,
) -> tuple[dict[str, DataLoader], DatasetDict]:
    """Train / validation / test loaders. Validation is used for model selection."""
    raw = load_sst2(seed=cfg.seed, max_train=max_train, max_eval=max_eval, test_size=cfg.test_size)
    tokenized = tokenize_splits(raw, tokenizer, max_length=cfg.max_length)
    collate = collate_fn(tokenizer)

    def _loader(split: str, bs: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            tokenized[split],
            batch_size=bs,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            collate_fn=collate,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
        )

    loaders = {
        "train": _loader("train", cfg.batch_size, True),
        "validation": _loader("validation", cfg.eval_batch_size, False),
        "test": _loader("test", cfg.eval_batch_size, False),
    }
    return loaders, tokenized


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def describe_splits(tokenized: DatasetDict) -> str:
    return ", ".join(f"{k}={len(v)}" for k, v in tokenized.items())


__all__ = [
    "SST2_NAME",
    "DataConfig",
    "load_sst2",
    "tokenize_splits",
    "collate_fn",
    "build_dataloaders",
    "set_seed",
    "describe_splits",
    "Dataset",
]
