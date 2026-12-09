"""Run every ablation group and aggregate into results/ablation_summary.{csv,md}.

    # single-seed fast screening (default, seeds come from each config / base.yaml)
    python experiments/run_all_ablations.py

    # multiple seeds for the groups whose conclusions matter
    python experiments/run_all_ablations.py --configs rank placement --seeds 42 1337 2024

    # single processor-safe smoke of the whole machinery
    python experiments/run_all_ablations.py --smoke

Layout:
    results/<exp_name>/metrics.json              single seed
    results/<exp_name>/seed<SEED>/metrics.json   multiple seeds
    results/ablation_summary.csv / .md           aggregate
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

from src.data import set_seed  # noqa: E402
from src.train import TrainConfig  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import (  # noqa: E402
    RESULTS_DIR,
    build_train_config,
    deep_merge,
    list_experiments,
    load_group_config,
    run_single,
)

CONFIG_ORDER = ["baseline", "rank", "placement", "init", "scaling"]
METRIC_KEYS = [
    "test_accuracy",
    "test_macro_f1",
    "val_accuracy",
    "val_macro_f1",
    "trainable_params",
    "lora_params",
    "trainable_ratio",
    "adapter_kb",
    "peak_vram_mb",
    "train_time_sec",
]


# --------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------
def iter_summaries(results_root: Path) -> list[dict]:
    """One row per experiment, merging the per-seed metrics.json files."""
    rows: list[dict] = []
    for exp_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if exp_dir.name.startswith("."):
            continue
        seed_dirs = sorted(exp_dir.glob("seed*"))
        files = [d / "metrics.json" for d in seed_dirs] if seed_dirs else [exp_dir / "metrics.json"]
        files = [f for f in files if f.exists()]
        if not files:
            continue

        records = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        row = {
            "experiment": exp_dir.name,
            "group": records[0].get("group"),
            "n_seeds": len(records),
            "mode": records[0].get("mode"),
            "placement": records[0].get("placement"),
            "r": records[0].get("r"),
            "alpha": records[0].get("alpha"),
            "scaling": records[0].get("scaling"),
            "init_mode": records[0].get("init_mode"),
            "n_injected": records[0].get("n_injected"),
            "budget_pct": records[0].get("budget_pct"),
            "scaling_note": records[0].get("scaling_note"),
        }
        for key in METRIC_KEYS:
            values = [rec[key] for rec in records if rec.get(key) is not None]
            row[key] = statistics.fmean(values) if values else None
            row[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    import csv

    if not rows:
        return
    base_cols = ["experiment", "group", "mode", "placement", "r", "alpha", "scaling",
                 "init_mode", "n_injected", "budget_pct", "n_seeds"]
    metric_cols = [c for k in METRIC_KEYS for c in (k, f"{k}_std")]
    cols = base_cols + metric_cols

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _fmt_cell(row.get(c)) for c in cols})


def _fmt_cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


def write_markdown(rows: list[dict], path: Path, group_titles: dict[str, str]) -> None:
    lines = ["# LoRA ablation summary", ""]
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"Runs: {len(rows)}  |  metrics are mean over seeds, ± is std")
    lines.append("")

    by_group: dict[str, list[dict]] = {}
    for row in rows:
        by_group.setdefault(row.get("group") or "ungrouped", []).append(row)

    for group in [*group_titles, *(g for g in by_group if g not in group_titles)]:
        group_rows = by_group.get(group)
        if not group_rows:
            continue
        title = group_titles.get(group, group)
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| experiment | mode | place | r | alpha | α/r | init | budget | test acc | "
            "test F1 | trainable | adapter KB | VRAM MB | train s |"
        )
        lines.append("|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|")
        for row in sorted(group_rows, key=lambda r: -(r.get("test_accuracy") or 0)):
            acc = _mean_std(row, "test_accuracy", percent=True)
            f1 = _mean_std(row, "test_macro_f1", percent=True)
            params = row.get("trainable_params")
            budget = row.get("budget_pct")
            lines.append(
                "| {name} | {mode} | {place} | {r} | {alpha} | {scaling} | {init} | {budget} | "
                "{acc} | {f1} | {params} | {kb} | {vram} | {time} |".format(
                    name=row["experiment"],
                    mode=row.get("mode"),
                    place=row.get("placement") or "-",
                    r=row.get("r") or "-",
                    alpha=_num(row.get("alpha")),
                    scaling=_num(row.get("scaling")),
                    init=row.get("init_mode") or "-",
                    budget=f"{budget:.0f}%" if budget is not None else "-",
                    acc=acc,
                    f1=f1,
                    params=f"{int(params):,}" if params else "-",
                    kb=_num(row.get("adapter_kb"), 1),
                    vram=_num(row.get("peak_vram_mb"), 0),
                    time=_num(row.get("train_time_sec"), 1),
                )
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _num(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _mean_std(row: dict, key: str, percent: bool = False) -> str:
    mean = row.get(key)
    if mean is None:
        return "-"
    std = row.get(f"{key}_std") or 0.0
    scale = 100.0 if percent else 1.0
    if row.get("n_seeds", 1) > 1:
        return f"{mean * scale:.2f} ±{std * scale:.2f}"
    return f"{mean * scale:.2f}"


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run all LoRA ablations")
    p.add_argument("--configs", nargs="*", default=None,
                   help=f"subset of {CONFIG_ORDER} (default: all)")
    p.add_argument("--seeds", nargs="*", type=int, default=None,
                   help="seeds to average over (default: each config's `seeds`, else 42)")
    p.add_argument("--only", nargs="*", default=None, help="run only these experiment names")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--out-root", dest="out_root", type=str, default=str(RESULTS_DIR))
    p.add_argument("--skip-existing", dest="skip_existing", action="store_true",
                   help="do not rerun experiments whose metrics.json already exists")
    p.add_argument("--smoke", action="store_true", help="64/64 samples, 1 epoch, throw-away")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="print the plan and exit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out_root)
    groups = args.configs or CONFIG_ORDER

    plan: list[tuple[str, dict]] = []
    group_titles: dict[str, str] = {}
    for group in groups:
        cfg_path = ROOT / "configs" / f"{group}.yaml"
        if not cfg_path.exists():
            print(f"[skip] {cfg_path} not found")
            continue
        cfg = load_group_config(cfg_path)
        group_titles[group] = f"{group} — {cfg.get('description', '')}".strip(" —")
        for entry in list_experiments(cfg):
            if args.only and entry["name"] not in args.only:
                continue
            plan.append((group, entry))

    if not plan:
        print("nothing to run")
        return 1

    total = len(plan)
    print(f"[plan] {total} experiments across {len(groups)} groups")
    for group, entry in plan:
        spec = entry.get("model") or {}
        print(f"  - {entry['name']:24s} {json.dumps(spec, ensure_ascii=False)}")
    if args.dry_run:
        return 0

    failures: list[str] = []
    started = time.perf_counter()

    for index, (group, entry) in enumerate(plan, start=1):
        cfg = load_group_config(ROOT / "configs" / f"{group}.yaml")
        # per-entry `train:` overrides inside the config file win over base.yaml
        entry_cfg = deep_merge(cfg, {k: v for k, v in entry.items() if k in ("train", "data")})
        seeds = args.seeds or entry_cfg.get("seeds") or [42]

        base_name = entry["name"]
        for seed in seeds:
            exp_name = base_name if len(seeds) == 1 else f"{base_name}/seed{seed}"
            out_dir = out_root / exp_name
            if args.skip_existing and (out_dir / "metrics.json").exists():
                print(f"[skip] {exp_name} (already done)")
                continue

            print(f"\n=== [{index}/{total}] {exp_name} (group={group}, seed={seed}) ===")
            train_cfg = build_train_config(
                entry_cfg, {"seed": seed, "epochs": args.epochs}
            )
            if args.smoke:
                train_cfg = TrainConfig(
                    **{
                        **train_cfg.__dict__,
                        "epochs": 1,
                        "max_train_samples": 64,
                        "max_eval_samples": 64,
                        "log_every": 10,
                    }
                )

            spec = dict(entry.get("model") or {})
            meta = {
                "group": group,
                "preset": entry.get("preset"),
                # free-form annotations from the config (e.g. budget_pct, scaling_note)
                **{k: v for k, v in entry.items() if k not in ("name", "model", "train", "data")},
            }
            try:
                run_single(
                    spec,
                    train_cfg,
                    exp_name,
                    out_root=out_root,
                    save=True,
                    verbose=True,
                    extra_meta=meta,
                )
                _tag_metrics(out_dir / "metrics.json", group, entry)
            except Exception as exc:  # noqa: BLE001 - keep the sweep alive
                failures.append(f"{exp_name}: {type(exc).__name__}: {exc}")
                print(f"[FAIL] {exp_name}: {type(exc).__name__}: {exc}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    elapsed = time.perf_counter() - started
    print(f"\n[sweep] finished in {elapsed / 60:.1f} min, {len(failures)} failure(s)")
    for line in failures:
        print(f"  ! {line}")

    rows = iter_summaries(out_root)
    if rows:
        write_csv(rows, out_root / "ablation_summary.csv")
        write_markdown(rows, out_root / "ablation_summary.md", group_titles)
        print(f"[summary] {len(rows)} rows -> {out_root / 'ablation_summary.csv'} / .md")
    return 0 if not failures else 2


def _tag_metrics(path: Path, group: str, entry: dict) -> None:
    """Rewrite metrics.json with the group label, annotations and the real run name."""
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["group"] = group
    data["preset"] = entry.get("preset")
    data["experiment"] = path.parent.name.split("/")[0]
    for key, value in entry.items():
        if key not in ("name", "model", "train", "data"):
            data[key] = value
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)
    raise SystemExit(main())
