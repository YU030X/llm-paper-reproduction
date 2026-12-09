"""Training / validation loop with structured metric logging.

Run from ``01-transformer/``:

    python -m src.train --config configs/T0_baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data import DataBundle, build_dataset, collate_batch, make_loaders
from .metrics import corpus_bleu, grad_norm, peak_vram_mb, reset_peak_vram
from .model import Transformer, TransformerConfig
from .scheduler import NoamWarmupScheduler

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Full experiment config: optimisation + data + architecture."""

    exp_name: str = "T0_baseline"
    seed: int = 42
    device: str = "cuda"

    # data
    batch_size: int = 64
    min_freq: int = 2
    max_vocab: int | None = None
    max_len: int = 100
    train_subset: int | None = None
    val_subset: int | None = None

    # optimisation
    epochs: int = 18
    base_lr: float = 1.0          # Noam scales this factor; 1.0 matches the paper
    warmup_steps: int = 400
    lr_schedule: str = "noam"     # noam | constant
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 50

    # evaluation
    max_decode_len: int = 64
    eval_shuffled_src: bool = True

    # architecture (flattened into the YAML `arch:` section)
    arch: dict = None

    def __post_init__(self) -> None:
        if self.arch is None:
            self.arch = asdict(TransformerConfig())

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in payload.items() if k in known}
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# utilities
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class LabelSmoothingLoss(nn.Module):
    """Label-smoothed cross entropy that also zeroes the padding positions.

    Two details are easy to get wrong:

    * the smoothing mass must be redistributed over the *non-pad* vocabulary, else
      the model is rewarded for predicting ``<pad>``;
    * padded target slots must be dropped from the denominator, otherwise the loss
      magnitude depends on how much padding a batch happens to contain.
    """

    def __init__(self, vocab_size: int, pad_idx: int, smoothing: float = 0.1) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits: (B, L, V), target: (B, L) with ``pad_idx`` at padded slots."""
        log_probs = torch.log_softmax(logits, dim=-1)
        n_tokens = (target != self.pad_idx).sum()
        if n_tokens.item() == 0:
            return logits.sum() * 0.0
        # gather() needs valid indices; pad slots are masked out below anyway.
        safe_target = target.masked_fill(target == self.pad_idx, 0)
        target_logp = log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
        nll = -target_logp
        # sum of -log p over every class except <pad> and the ground-truth class
        smooth = -log_probs.sum(dim=-1) + target_logp + log_probs[..., self.pad_idx]
        loss = self.confidence * nll + self.smoothing * smooth / (self.vocab_size - 2)
        loss = loss.masked_fill(target == self.pad_idx, 0.0)
        return loss.sum() / n_tokens


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: Transformer,
    loader,
    criterion: nn.Module,
    bundle: DataBundle,
    device: torch.device,
    max_decode_len: int = 64,
) -> dict:
    """Teacher-forced loss plus corpus BLEU from greedy decoding."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    hypotheses: list[list[str]] = []
    references: list[list[str]] = []
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        loss = criterion(logits, tgt[:, 1:])
        n_tok = (tgt[:, 1:] != bundle.tgt_pad_idx).sum().item()
        total_loss += loss.item() * max(n_tok, 1)
        total_tokens += max(n_tok, 1)

        generated = model.greedy_decode(
            src, bundle.tgt_bos_idx, bundle.tgt_eos_idx, max_len=max_decode_len
        )
        for hyp_ids, ref_ids in zip(generated.cpu(), tgt[:, 1:].cpu()):
            hypotheses.append(bundle.tgt_vocab.decode(hyp_ids.tolist()))
            references.append(bundle.tgt_vocab.decode(ref_ids.tolist()))
    bleu = corpus_bleu(hypotheses, references)
    return {
        "loss": total_loss / max(total_tokens, 1),
        "bleu": bleu,
        "n_sentences": len(hypotheses),
        "samples": [
            {"hyp": " ".join(h), "ref": " ".join(r)}
            for h, r in list(zip(hypotheses, references))[:5]
        ],
    }


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------
def train_one_epoch(
    model: Transformer,
    loader,
    optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
    log_every: int = 0,
    epoch: int = 0,
    pad_idx: int = 0,
) -> dict:
    """One pass over ``loader``; returns loss / grad-norm / lr statistics."""
    model.train()
    total_loss, total_tokens = 0.0, 0
    norms: list[float] = []
    lrs: list[float] = []
    for step, (src, tgt) in enumerate(loader, start=1):
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt[:, :-1])
        loss = criterion(logits, tgt[:, 1:])
        loss.backward()
        norm = grad_norm(model)
        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        n_tok = max((tgt[:, 1:] != pad_idx).sum().item(), 1)
        total_loss += loss.item() * n_tok
        total_tokens += n_tok
        norms.append(norm)
        lrs.append(optimizer.param_groups[0]["lr"])
        if log_every and step % log_every == 0:
            print(
                f"  [epoch {epoch} step {step}/{len(loader)}] "
                f"loss={loss.item():.4f} gnorm={norm:.3f} lr={lrs[-1]:.2e}",
                flush=True,
            )
    return {
        "loss": total_loss / max(total_tokens, 1),
        "grad_norm_mean": sum(norms) / len(norms) if norms else 0.0,
        "grad_norm_max": max(norms) if norms else 0.0,
        "lr": sum(lrs) / len(lrs) if lrs else 0.0,
        "n_steps": len(norms),
    }


def run_training(cfg: TrainConfig, verbose: bool = True) -> dict:
    """Train a model end to end and persist ``metrics.json`` / ``summary.json``."""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = RESULTS_DIR / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_dataset(
        min_freq=cfg.min_freq,
        max_vocab=cfg.max_vocab,
        max_len=cfg.max_len,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        train_subset=cfg.train_subset,
        val_subset=cfg.val_subset,
        shuffle_src_words=True,
    )
    train_loader, val_loader = make_loaders(
        bundle, batch_size=cfg.batch_size, pin_memory=(device.type == "cuda")
    )
    shuffled_loader = None
    if cfg.eval_shuffled_src and bundle.val_shuffled is not None:
        shuffled_loader = DataLoader(
            bundle.val_shuffled,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_batch(b, bundle.src_pad_idx),
        )

    arch = dict(cfg.arch)
    arch.update(
        src_vocab_size=len(bundle.src_vocab),
        tgt_vocab_size=len(bundle.tgt_vocab),
        pad_idx=bundle.tgt_pad_idx,
    )
    model = Transformer(TransformerConfig.from_dict(arch)).to(device)

    criterion = LabelSmoothingLoss(
        len(bundle.tgt_vocab), bundle.tgt_pad_idx, cfg.label_smoothing
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.base_lr, betas=(0.9, 0.98), eps=1e-9
    )
    scheduler = NoamWarmupScheduler(
        optimizer,
        d_model=arch["d_model"],
        warmup_steps=cfg.warmup_steps,
        lr_schedule=cfg.lr_schedule,
    )

    if verbose:
        print(
            f"[{cfg.exp_name}] device={device} params={count_params(model):,} "
            f"src_vocab={len(bundle.src_vocab)} tgt_vocab={len(bundle.tgt_vocab)} "
            f"train={len(bundle.train)} val={len(bundle.val)}",
            flush=True,
        )

    reset_peak_vram(device)
    history: list[dict] = []
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device,
            cfg.grad_clip, cfg.log_every, epoch, bundle.tgt_pad_idx,
        )
        val_stats = evaluate(
            model, val_loader, criterion, bundle, device, cfg.max_decode_len
        )
        entry = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_stats.items()},
            "val_loss": val_stats["loss"],
            "val_bleu": val_stats["bleu"],
            "epoch_time": time.perf_counter() - t0,
            "peak_vram_mb": peak_vram_mb(device),
            "trainable_params": count_params(model),
        }
        if shuffled_loader is not None:
            # T2 / T0 word-order sensitivity: identical model, permuted source words
            shuf = evaluate(
                model, shuffled_loader, criterion, bundle, device, cfg.max_decode_len
            )
            entry["val_bleu_shuffled_src"] = shuf["bleu"]
            entry["val_loss_shuffled_src"] = shuf["loss"]
            entry["val_bleu_order_drop"] = entry["val_bleu"] - shuf["bleu"]
            entry["samples_shuffled_src"] = shuf["samples"]
        entry["samples"] = val_stats["samples"]
        history.append(entry)
        if verbose:
            msg = (
                f"[epoch {epoch}/{cfg.epochs}] train_loss={entry['train_loss']:.4f} "
                f"val_loss={entry['val_loss']:.4f} val_bleu={entry['val_bleu']:.2f} "
                f"gnorm={entry['train_grad_norm_mean']:.3f} lr={entry['train_lr']:.2e} "
                f"time={entry['epoch_time']:.1f}s vram={entry['peak_vram_mb']:.0f}MB"
            )
            if "val_bleu_shuffled_src" in entry:
                msg += f" bleu_shuf={entry['val_bleu_shuffled_src']:.2f}"
            print(msg, flush=True)

    total_time = time.perf_counter() - t_start
    best = max(history, key=lambda e: e["val_bleu"]) if history else {}
    summary = {
        "exp_name": cfg.exp_name,
        "config": cfg.to_dict(),
        "resolved_arch": arch,
        "data": bundle.stats(),
        "trainable_params": count_params(model),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "total_time_sec": total_time,
        "epoch_time_mean": total_time / max(len(history), 1),
        "peak_vram_mb": peak_vram_mb(device),
        "best_val_bleu": best.get("val_bleu"),
        "best_val_bleu_shuffled_src": best.get("val_bleu_shuffled_src"),
        "best_epoch": best.get("epoch"),
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "final_train_loss": history[-1]["train_loss"] if history else None,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if verbose:
        print(
            f"[{cfg.exp_name}] done in {total_time:.1f}s | "
            f"best val BLEU={summary['best_val_bleu']:.2f} | saved to {out_dir}",
            flush=True,
        )
    return summary


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hand-written Transformer")
    parser.add_argument("--config", type=str, default="configs/T0_baseline.yaml")
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    path = Path(args.config)
    if not path.is_absolute() and not path.exists():
        path = ROOT / args.config
    cfg = TrainConfig.from_yaml(path)
    for field_name in ("exp_name", "epochs", "device", "batch_size", "train_subset",
                       "val_subset", "warmup_steps"):
        value = getattr(args, field_name, None)
        if value is not None:
            setattr(cfg, field_name, value)
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = config_from_args(args)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_training(cfg, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
