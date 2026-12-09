"""SST-2 loading, tokenization and dataloaders.

All experiment groups (including the TF-IDF baseline B0) consume the exact same
train/validation split produced here, otherwise the ablation table is not
comparable.

SST-2 sizes from ``stanfordnlp/sst2``: 67349 / 872 / 1821 (train/validation/test).
``test`` labels are withheld upstream (every row carries ``label = -1``), so ``test``
is dropped unless the labels are present; model selection *and* reporting use
``validation`` (the 872-example GLUE dev set) as a result. Callers that pass their
own labelled ``test`` split get it evaluated normally.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

DATASET_NAME = "stanfordnlp/sst2"
MODEL_NAME = "google-bert/bert-base-uncased"


@dataclass
class DataConfig:
    """Data-side knobs shared by every experiment group."""

    model_name: str = MODEL_NAME
    dataset_name: str = DATASET_NAME
    max_length: int = 128
    batch_size: int = 32
    eval_batch_size: int | None = None  # defaults to 2 x batch_size
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    seed: int = 42
    num_workers: int = 0
    local_files_only: bool = False

    def eval_batch_size_or(self) -> int:
        return self.eval_batch_size or self.batch_size * 2


def load_raw_splits(
    dataset_name: str = DATASET_NAME,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    seed: int = 42,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Return ``{"train", "validation", "test"}`` raw HF datasets, optionally subsampled.

    Rows whose label is missing (``-1`` in SST-2's test split) are dropped, so every
    returned split is safe to compute cross-entropy on. Subsampling shuffles with a
    fixed seed first, so a 64-example smoke run draws a random slice instead of the
    first 64 (which are ordered by source document).
    """
    from datasets import DownloadConfig, load_dataset

    if local_files_only:
        raw = load_dataset(dataset_name, download_config=DownloadConfig(local_files_only=True))
    else:
        raw = load_dataset(dataset_name)
    splits = {name: labelled_only(raw[name]) for name in ("train", "validation", "test")}
    if max_train_samples is not None:
        splits["train"] = _subsample(splits["train"], max_train_samples, seed)
    if max_val_samples is not None:
        splits["validation"] = _subsample(splits["validation"], max_val_samples, seed + 1)
    return splits


def labelled_only(split):
    """Keep rows with a real class index (SST-2 test uses ``-1`` for withheld labels)."""
    labels = split["label"]
    keep = [i for i, label in enumerate(labels) if 0 <= int(label) < 2]
    if len(keep) == len(labels):
        return split
    return split.select(keep)



def _subsample(split, n: int, seed: int):
    if n >= len(split):
        return split
    return split.shuffle(seed=seed).select(range(n))


def load_texts_labels(split) -> tuple[list[str], list[int]]:
    """Extract ``(sentences, labels)`` lists from an SST-2 split (used by B0)."""
    return [row for row in split["sentence"]], [int(label) for label in split["label"]]


def load_tokenizer(model_name: str = MODEL_NAME, local_files_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.cls_token or "[PAD]"
    return tokenizer


class SST2Dataset(Dataset):
    """Wraps a raw SST-2 split; tokenization happens per item, padding per batch."""

    def __init__(self, split, tokenizer: PreTrainedTokenizerBase, max_length: int = 128) -> None:
        self.sentences = list(split["sentence"])
        self.labels = [int(label) for label in split["label"]]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.sentences[index],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
        )
        item = {key: torch.tensor(value, dtype=torch.long) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def collate_batch(batch: list[dict[str, torch.Tensor]], tokenizer=None) -> dict[str, torch.Tensor]:
    """Pad a list of variable-length items to the longest sequence in the batch.

    ``tokenizer.pad`` fills ``input_ids``/``token_type_ids`` with the tokenizer's pad
    index and ``attention_mask`` with 0; the label column is stacked as-is. Dynamic
    padding keeps mean pooling honest (masks differ per batch) and shaves compute
    versus a fixed 128-token pad on short SST-2 reviews.
    """
    labels = torch.stack([item["labels"] for item in batch])
    features = [{k: v for k, v in item.items() if k != "labels"} for item in batch]
    if tokenizer is None:
        pad_id = 0
        max_len = max(int(item["input_ids"].numel()) for item in features)
        out = {}
        for key in features[0]:
            if key == "attention_mask":
                continue
            out[key] = torch.stack(
                [
                    torch.cat(
                        [item[key], torch.full((max_len - item[key].numel(),), pad_id, dtype=torch.long)]
                    )
                    for item in features
                ]
            )
        out["attention_mask"] = torch.stack(
            [
                torch.cat(
                    [
                        item["attention_mask"],
                        torch.zeros(max_len - item["attention_mask"].numel(), dtype=torch.long),
                    ]
                )
                for item in features
            ]
        )
    else:
        out = tokenizer.pad(features, padding=True, return_tensors="pt")
    out["labels"] = labels
    return out


def make_collate_fn(tokenizer: PreTrainedTokenizerBase):
    def _collate(batch):
        return collate_batch(batch, tokenizer)

    return _collate


def build_dataloaders(
    cfg: DataConfig,
    tokenizer: PreTrainedTokenizerBase | None = None,
    splits: dict[str, object] | None = None,
) -> dict[str, DataLoader]:
    """Build ``{"train", "validation", "test"}`` loaders over the shared split."""
    tokenizer = tokenizer or load_tokenizer(cfg.model_name, cfg.local_files_only)
    if splits is None:
        splits = load_raw_splits(
            cfg.dataset_name,
            cfg.max_train_samples,
            cfg.max_val_samples,
            cfg.seed,
            cfg.local_files_only,
        )
    collate = make_collate_fn(tokenizer)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loaders = {
        "train": DataLoader(
            SST2Dataset(splits["train"], tokenizer, cfg.max_length),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=collate,
            generator=generator,
            drop_last=False,
        ),
        "validation": DataLoader(
            SST2Dataset(splits["validation"], tokenizer, cfg.max_length),
            batch_size=cfg.eval_batch_size_or(),
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate,
        ),
    }
    if len(splits.get("test", [])):  # empty for stanfordnlp/sst2 (labels withheld)
        loaders["test"] = DataLoader(
            SST2Dataset(splits["test"], tokenizer, cfg.max_length),
            batch_size=cfg.eval_batch_size_or(),
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate,
        )
    return loaders
