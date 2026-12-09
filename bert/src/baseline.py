"""B0 baseline — TF-IDF features + Logistic Regression (PyTorch GPU / CPU).

A deliberately strong classical baseline: word 1-2 grams, sublinear TF, 50k features
and L2-regularized logistic regression. When CUDA is available (or ``device='cuda'``),
the L2-regularized logistic regression is solved directly on GPU via PyTorch sparse
matrix multiplication and L-BFGS (optimizing the exact same convex objective as
scikit-learn's ``LogisticRegression(C=C)``), reporting real GPU timing and peak VRAM.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import load_raw_splits, load_texts_labels
from .metrics import compute_metrics


def _scipy_csr_to_torch_coo(mat, device: torch.device) -> torch.Tensor:
    """Convert a SciPy sparse matrix into a coalesced PyTorch COO tensor on ``device``."""
    coo = mat.tocoo()
    indices = np.vstack((coo.row, coo.col))
    i = torch.from_numpy(indices).to(dtype=torch.long, device=device)
    v = torch.from_numpy(coo.data.astype(np.float32, copy=False)).to(device=device)
    return torch.sparse_coo_tensor(i, v, size=coo.shape, dtype=torch.float32, device=device).coalesce()


def _fit_predict_lr_gpu(
    x_train_tfidf,
    y_train: list[int],
    x_val_tfidf,
    C: float,
    max_iter: int,
    seed: int,
    device: torch.device,
) -> tuple[list[int], float, float, float, int]:
    """Solve L2-regularized logistic regression on GPU using PyTorch L-BFGS."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_samples, n_features = x_train_tfidf.shape

    start_train = time.perf_counter()
    x_tr = _scipy_csr_to_torch_coo(x_train_tfidf, device)
    y_tr = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)

    weight = torch.zeros((n_features, 1), dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros((1,), dtype=torch.float32, device=device, requires_grad=True)

    # Exact sklearn objective (scaled by 1/N for well-conditioned L-BFGS step sizes):
    #   (1/N) * sum_i BCEWithLogits(z_i, y_i) + (1 / (2 * C * N)) * ||w||_2^2
    l2_coeff = 1.0 / (2.0 * float(C) * float(n_samples))
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=min(int(max_iter), 60),
        tolerance_grad=1e-5,
        tolerance_change=1e-7,
        history_size=15,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        logits = torch.sparse.mm(x_tr, weight) + bias
        loss = F.binary_cross_entropy_with_logits(logits, y_tr) + l2_coeff * (weight * weight).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_s = time.perf_counter() - start_train

    start_eval = time.perf_counter()
    with torch.no_grad():
        x_va = _scipy_csr_to_torch_coo(x_val_tfidf, device)
        val_logits = torch.sparse.mm(x_va, weight) + bias
        preds = (val_logits.squeeze(1) >= 0.0).to(torch.long).cpu().tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    else:
        peak_mem = 0.0
    eval_time_s = time.perf_counter() - start_eval

    n_params = int(weight.numel() + bias.numel())
    return preds, train_time_s, eval_time_s, peak_mem, n_params


def run_tfidf_lr(
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    seed: int = 42,
    dataset_name: str = "stanfordnlp/sst2",
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 50_000,
    min_df: int = 2,
    C: float = 1.0,
    max_iter: int = 1000,
    local_files_only: bool = False,
    device: str = "auto",
) -> dict:
    """Fit B0 on the shared SST-2 split and report the same metric schema as BERT runs.

    Uses PyTorch GPU L-BFGS when CUDA is available (``device='auto'`` or ``'cuda'``),
    and falls back to scikit-learn CPU ``LogisticRegression`` when ``device='cpu'``
    or no GPU is present.
    """
    splits = load_raw_splits(
        dataset_name, max_train_samples, max_val_samples, seed, local_files_only
    )
    x_train, y_train = load_texts_labels(splits["train"])
    x_val, y_val = load_texts_labels(splits["validation"])

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )

    use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
    if use_cuda and torch.cuda.is_available():
        torch_dev = torch.device("cuda")
        t0 = time.perf_counter()
        x_train_tfidf = vectorizer.fit_transform(x_train)
        tfidf_time_s = time.perf_counter() - t0
        x_val_tfidf = vectorizer.transform(x_val)

        preds, lr_train_time_s, eval_time_s, peak_mem, n_params = _fit_predict_lr_gpu(
            x_train_tfidf,
            y_train,
            x_val_tfidf,
            C=C,
            max_iter=max_iter,
            seed=seed,
            device=torch_dev,
        )
        total_train_time_s = tfidf_time_s + lr_train_time_s
        backend = f"PyTorch L-BFGS ({torch.cuda.get_device_name(torch_dev)})"
        extra_timing = {"tfidf_cpu_time_s": round(tfidf_time_s, 4), "lr_gpu_time_s": round(lr_train_time_s, 4)}
    else:
        clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
        start = time.perf_counter()
        x_train_tfidf = vectorizer.fit_transform(x_train)
        clf.fit(x_train_tfidf, np.asarray(y_train))
        total_train_time_s = time.perf_counter() - start

        eval_start = time.perf_counter()
        x_val_tfidf = vectorizer.transform(x_val)
        preds = clf.predict(x_val_tfidf).tolist()
        eval_time_s = time.perf_counter() - eval_start
        peak_mem = 0.0
        n_params = int(clf.coef_.size + clf.intercept_.size)
        backend = "scikit-learn CPU"
        extra_timing = {}

    metrics = compute_metrics(preds, y_val)
    return {
        "exp_name": "B0_tfidf_lr",
        "model": f"TF-IDF (1-2 gram) + LogisticRegression [{backend}]",
        "device": "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu",
        "seed": seed,
        "epochs": 1,
        "batch_size": len(x_train),
        "max_length": None,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time_s": total_train_time_s,
        "eval_time_s": eval_time_s,
        "peak_memory_mb": peak_mem,
        "total_params": n_params,
        "trainable_params": n_params,
        "trainable_ratio": 1.0,
        "n_train": len(x_train),
        "n_val": len(x_val),
        "vocab_size_tfidf": int(len(vectorizer.vocabulary_)),
        "history": [],
        "hyperparams": {
            "ngram_range": list(ngram_range),
            "max_features": max_features,
            "min_df": min_df,
            "C": C,
            "max_iter": max_iter,
            **extra_timing,
        },
    }
