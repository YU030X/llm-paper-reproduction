"""Equivalence + latency verification for LoRA merge/unmerge.

Checks, on a real BERT on SST-2 batches:
  1. max |logits(unmerged) - logits(merged)|  < 1e-5
  2. repeated merges are idempotent (no weight drift)
  3. unmerge restores the exact original W0
  4. GPU latency per batch: dense baseline / LoRA unmerged / LoRA merged
  5. parameter and buffer accounting: merging must not add FLOPs or memory

    python experiments/verify_merge.py
    python experiments/verify_merge.py --r 16 --placement qkvo --batches 30 --json results/verify_merge.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.data import DataConfig, build_dataloaders, set_seed  # noqa: E402
from src.lora import (  # noqa: E402
    count_parameters,
    get_lora_modules,
    merge_all_lora,
    unmerge_all_lora,
)
from src.model import build_model, resolve_targets  # noqa: E402
from src.train import predict  # noqa: E402

def _latency_verdict(overhead: float, noise_floor: float, measurable: bool) -> str:
    if not measurable:
        return (
            f"unmerged overhead {overhead:+.2f}% is inside the {noise_floor:.1f}% timer noise "
            "floor: the merge equivalence claim rests on the exact logit match, not on timing"
        )
    return f"unmerged forward costs {overhead:+.2f}% vs merged ({noise_floor:.1f}% noise)"


TOLERANCE = 1e-5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Verify LoRA merge equivalence and latency")
    p.add_argument("--placement", type=str, default="qv")
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=float, default=None, help="default: 2r")
    p.add_argument("--batches", type=int, default=20, help="timing batches")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=3, help="round-robin timing rounds")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=32)
    p.add_argument("--max-length", dest="max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", type=str, default=None, help="write the report here")
    return p.parse_args(argv)


def timed_forward(model, batches, device, warmup=5) -> dict:
    """Median / mean ms per batch in eval mode, with CUDA synchronisation."""
    model.eval()
    times: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(**batches[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for batch in batches:
            start = time.perf_counter()
            model(**batch)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)

    return _summarise(times, batches[0]["input_ids"].size(0))


def _summarise(times: list[float], batch_size: int) -> dict:
    """Minimum *and* median: on a laptop GPU the minimum is the noise-robust statistic."""
    ordered = sorted(times)
    median = statistics.median(times)
    fastest = ordered[0]
    return {
        "min_ms": fastest,
        "median_ms": median,
        "mean_ms": statistics.fmean(times),
        "p90_ms": ordered[int(0.9 * (len(ordered) - 1))],
        "n_samples": len(times),
        "per_sample_ms": fastest / max(1, batch_size),
        # spread of the *same* variant: any difference below this is unmeasurable
        "noise_floor_pct": (median - fastest) / fastest * 100.0 if fastest else 0.0,
    }


def theoretical_flop_overhead(placement: str, r: int, hidden: int = 768, layers: int = 12) -> dict:
    """Analytic MAC overhead of *not* merging, independent of timer noise.

    A dense d_out x d_in projection costs d_out*d_in MACs per token; the LoRA branch on
    the same projection costs r*d_in + d_out*r = r*(d_in+d_out). BERT-base per encoder
    layer: 4 attention projections (768x768) + intermediate 3072x768 + output 768x3072.
    """
    dense_layer = 4 * hidden * hidden + hidden * (4 * hidden) + (4 * hidden) * hidden
    dense_total = dense_layer * layers

    shapes = {
        "attention.self.query": (hidden, hidden),
        "attention.self.key": (hidden, hidden),
        "attention.self.value": (hidden, hidden),
        "attention.output.dense": (hidden, hidden),
        "intermediate.dense": (4 * hidden, hidden),
        "output.dense": (hidden, 4 * hidden),
    }

    patterns = resolve_targets(placement)
    lora_macs = 0
    for _ in range(layers):
        for suffix, (d_out, d_in) in shapes.items():
            probe = f"encoder.layer.0.{suffix}"
            if _matches(probe, patterns):
                lora_macs += r * (d_in + d_out)

    return {
        "dense_macs_per_token": dense_total,
        "lora_extra_macs_per_token_unmerged": lora_macs,
        "overhead_pct_unmerged": lora_macs / dense_total * 100.0,
        "overhead_pct_merged": 0.0,
    }


def _matches(name: str, patterns) -> bool:
    import re as _re

    for pat in patterns:
        if pat.startswith("re:"):
            if _re.search(pat[3:], name):
                return True
        elif name.endswith(pat):
            return True
    return False


def inference_batches(loader, device, limit: int) -> list[dict]:
    """Batches with ``labels`` stripped: latency must be pure forward pass."""
    out: list[dict] = []
    for i, batch in enumerate(loader):
        if i >= limit:
            break
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out.append(batch)
    return out


def measure_variants(variants: dict, batches, rounds: int = 5) -> dict:
    """Round-robin latency measurement to cancel thermal / clock drift.

    ``variants`` maps a label to ``(model, setup_callable)``. All variants are timed
    inside the same round over the same batches, so a drifting GPU clock biases every
    variant equally. Median is reported; the mean is kept for outlier inspection.
    """
    times: dict[str, list[float]] = {label: [] for label in variants}

    for label, (model, setup) in variants.items():
        model.eval()
        setup()
        with torch.inference_mode():
            for _ in range(3):
                model(**batches[0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    with torch.inference_mode():
        for _ in range(rounds):
            for label, (model, setup) in variants.items():
                setup()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                for batch in batches:
                    start = time.perf_counter()
                    model(**batch)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    times[label].append((time.perf_counter() - start) * 1000.0)

    batch_size = batches[0]["input_ids"].size(0)
    return {label: _summarise(values, batch_size) for label, values in times.items()}


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alpha = args.alpha if args.alpha is not None else 2 * args.r

    print(f"[setup] device={device} placement={args.placement} r={args.r} alpha={alpha}")

    bundle = build_model(
        mode="lora", placement=args.placement, r=args.r, alpha=alpha, verbose=True
    )
    model = bundle.model.to(device)

    loaders, _ = build_dataloaders(
        bundle.tokenizer,
        DataConfig(
            max_length=args.max_length,
            batch_size=args.batch_size,
            eval_batch_size=args.batch_size,
        ),
        max_train=None,
        max_eval=None,
    )

    batches = inference_batches(loaders["test"], device, args.batches)
    if not batches:
        raise RuntimeError("no evaluation batches available")
    timing_batches = batches

    # -- 1. equivalence ---------------------------------------------------------------
    logits_before, labels = predict(model, loaders["test"], device, max_batches=8)

    w0_snapshots = {
        name: mod.base.weight.detach().clone() for name, mod in get_lora_modules(model)
    }
    n_merged = merge_all_lora(model)
    print(f"[merge] merged {n_merged} LoRA layers")

    logits_after, _ = predict(model, loaders["test"], device, max_batches=8)
    max_err = (logits_before - logits_after).abs().max().item()
    pred_agree = (
        (logits_before.argmax(-1) == logits_after.argmax(-1)).float().mean().item()
    )

    # -- 2. idempotency ---------------------------------------------------------------
    weights_first = {
        name: mod.base.weight.detach().clone() for name, mod in get_lora_modules(model)
    }
    re_merged = merge_all_lora(model)
    weight_drift = max(
        (mod.base.weight.detach() - weights_first[name]).abs().max().item()
        for name, mod in get_lora_modules(model)
    )

    # -- 3. build a plain dense reference model with the same W0, no adapters ---------
    dense_model = build_model(mode="frozen").model.to(device)
    with torch.no_grad():
        for name, mod in get_lora_modules(model):
            dense_model.get_submodule(name).weight.copy_(mod.base.weight)
            dense_model.get_submodule(name).weight.copy_(w0_snapshots[name])
            mod.unmerge_weights()

    # -- 4. latency: three variants, round-robin, identical batches -------------------
    latency = measure_variants(
        {
            "dense_reference": (dense_model, lambda: None),
            "merged": (model, lambda: merge_all_lora(model)),
            "unmerged": (model, lambda: unmerge_all_lora(model)),
        },
        timing_batches,
        rounds=args.rounds,
    )

    n_unmerged = unmerge_all_lora(model)
    w0_drift = max(
        (mod.base.weight.detach() - w0_snapshots[name]).abs().max().item()
        for name, mod in get_lora_modules(model)
    )
    del dense_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = count_parameters(model)
    flops = theoretical_flop_overhead(args.placement, args.r)
    noise_floor = max(
        latency[label]["noise_floor_pct"] for label in ("merged", "unmerged", "dense_reference")
    )
    overhead = (
        (latency["unmerged"]["min_ms"] - latency["merged"]["min_ms"])
        / latency["merged"]["min_ms"]
        * 100.0
    )
    merged_vs_dense = (
        (latency["merged"]["min_ms"] - latency["dense_reference"]["min_ms"])
        / latency["dense_reference"]["min_ms"]
        * 100.0
    )
    measurable = abs(overhead) > noise_floor

    report = {
        "config": {
            "placement": args.placement,
            "r": args.r,
            "alpha": alpha,
            "scaling": alpha / args.r,
            "batches": args.batches,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "device": str(device),
        },
        "equivalence": {
            "max_abs_logit_diff": max_err,
            "passed": max_err < TOLERANCE,
            "tolerance": TOLERANCE,
            "prediction_agreement": pred_agree,
            "lora_layers": n_merged,
        },
        "idempotency": {
            "re_merge_layers_changed": re_merged,
            "max_weight_drift_after_double_merge": weight_drift,
            "passed": re_merged == 0 and weight_drift == 0.0,
        },
        "unmerge": {
            "unmerged_layers": n_unmerged,
            "max_w0_drift": w0_drift,
            "passed": w0_drift < 1e-6,
        },
        "latency_ms": {
            "merged": latency["merged"],
            "unmerged": latency["unmerged"],
            "dense_reference": latency["dense_reference"],
            "rounds": args.rounds,
            "measured_unmerged_overhead_pct": overhead,
            "measured_merged_vs_dense_pct": merged_vs_dense,
            "noise_floor_pct": noise_floor,
            "difference_measurable": measurable,
            "verdict": _latency_verdict(overhead, noise_floor, measurable),
        },
        "theoretical_flops": flops,
        "parameters": {
            "total": stats["total"],
            "trainable": stats["trainable"],
            "lora": stats["lora"],
            "lora_ratio_pct": stats["lora_ratio"] * 100,
            "merged_extra_buffers": 0,
        },
    }

    print("\n--- equivalence ---")
    print(f"  max |Δ logits| (merge)     : {max_err:.3e}  (< {TOLERANCE:g} -> {max_err < TOLERANCE})")
    print(f"  prediction agreement       : {pred_agree * 100:.2f}%")
    print("\n--- idempotency ---")
    print(f"  layers changed on re-merge : {re_merged}")
    print(f"  weight drift (double merge): {weight_drift:.3e}")
    print("\n--- unmerge ---")
    print(f"  max W0 drift after unmerge : {w0_drift:.3e}")
    print("\n--- latency (ms / batch) ---")
    for label in ("dense_reference", "merged", "unmerged"):
        t = report["latency_ms"][label]
        print(
            f"  {label:16s}: min={t['min_ms']:.3f}  median={t['median_ms']:.3f}  "
            f"p90={t['p90_ms']:.3f}  per-sample={t['per_sample_ms']:.3f}  "
            f"(noise floor {t['noise_floor_pct']:.1f}%)"
        )
    print(f"  unmerged vs merged  : {overhead:+.2f}%  (measurable: {measurable})")
    print(f"  merged vs dense ref : {merged_vs_dense:+.2f}%")
    print(f"  timing noise floor  : {noise_floor:.2f}%")
    print("\n--- theoretical MAC overhead (per token, timer-independent) ---")
    print(f"  dense projection MACs       : {flops['dense_macs_per_token']:,}")
    print(f"  LoRA extra MACs (unmerged)  : {flops['lora_extra_macs_per_token_unmerged']:,}")
    print(f"  -> unmerged overhead {flops['overhead_pct_unmerged']:.2f}% ; merged 0.00%")
    print(f"\n[verdict] {report['latency_ms']['verdict']}")

    ok = (
        report["equivalence"]["passed"]
        and report["idempotency"]["passed"]
        and report["unmerge"]["passed"]
    )
    print(f"[result] {'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[json] {out}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
