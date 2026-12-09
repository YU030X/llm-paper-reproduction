"""Run one experiment (or one config entry) and dump a machine-readable record.

Examples
--------
    python experiments/run_experiment.py --config configs/baseline.yaml --name baseline_lora_qv_r8
    python experiments/run_experiment.py --mode lora --placement qv --r 8 --alpha 16 --epochs 1
    python experiments/run_experiment.py --config configs/rank.yaml --smoke

Results land in ``results/<exp_name>/`` as ``metrics.json`` + ``history.json``
(+ ``adapter.pt`` for LoRA runs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.data import DataConfig, build_dataloaders, describe_splits, set_seed  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import TrainConfig, train_model  # noqa: E402

RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "configs"

BUILD_MODEL_KEYS = {
    "mode", "placement", "r", "alpha", "dropout", "init_mode", "train_bias",
    "keep_trainable_prefixes", "model_name", "num_labels", "tokenizer", "verbose",
}


# --------------------------------------------------------------------------------------
# config plumbing
# --------------------------------------------------------------------------------------
def load_yaml(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_group_config(config_path: str | Path | None) -> dict:
    """Read a config yaml and merge it on top of ``configs/base.yaml``."""
    base = load_yaml(CONFIG_DIR / "base.yaml")
    if config_path is None:
        return base
    cfg = load_yaml(config_path)
    return deep_merge(base, cfg)


def find_experiment(cfg: dict, name: str) -> dict:
    """Look in ``experiments`` first, then any ``presets.<key>.experiments`` block."""
    for entry in cfg.get("experiments") or []:
        if entry.get("name") == name:
            return entry
    for preset in (cfg.get("presets") or {}).values():
        for entry in preset.get("experiments") or []:
            if entry.get("name") == name:
                return entry
    raise KeyError(f"experiment {name!r} not found in config")


def list_experiments(cfg: dict) -> list[dict]:
    entries = list(cfg.get("experiments") or [])
    for preset_key, preset in (cfg.get("presets") or {}).items():
        for entry in preset.get("experiments") or []:
            entry = dict(entry)
            entry.setdefault("preset", preset_key)
            entries.append(entry)
    return entries


# --------------------------------------------------------------------------------------
# single run
# --------------------------------------------------------------------------------------
def build_train_config(merged: dict, overrides: dict) -> TrainConfig:
    train_block = dict(merged.get("train") or {})
    train_block.update({k: v for k, v in overrides.items() if v is not None})
    return TrainConfig.from_dict(train_block)


def run_single(
    model_spec: dict,
    train_cfg: TrainConfig,
    exp_name: str,
    out_root: Path = RESULTS_DIR,
    save: bool = True,
    verbose: bool = True,
    extra_meta: dict | None = None,
) -> dict:
    """Build, train and evaluate one configuration."""
    set_seed(train_cfg.seed)

    # a per-experiment `lr` override lives next to the other model keys
    model_kwargs = dict(model_spec)
    lr_override = model_kwargs.pop("lr", None)
    if lr_override is not None:
        train_cfg = TrainConfig(**{**train_cfg.__dict__, "lr": float(lr_override)})
    # config files carry documentation keys (scaling_note, note, ...) that must not be
    # forwarded to build_model
    model_kwargs = {k: v for k, v in model_kwargs.items() if k in BUILD_MODEL_KEYS}

    bundle = build_model(**model_kwargs, verbose=verbose)
    data_cfg = DataConfig(
        max_length=train_cfg.max_length,
        batch_size=train_cfg.batch_size,
        eval_batch_size=train_cfg.eval_batch_size,
        seed=train_cfg.seed,
    )
    loaders, tokenized = build_dataloaders(
        bundle.tokenizer,
        data_cfg,
        max_train=train_cfg.max_train_samples,
        max_eval=train_cfg.max_eval_samples,
    )
    if verbose:
        print(f"[data] {describe_splits(tokenized)}")

    out_dir = (out_root / exp_name) if save else None
    result = train_model(bundle, loaders, train_cfg, out_dir=None, verbose=verbose)
    result["experiment"] = exp_name
    if extra_meta:
        result.update(extra_meta)
    if out_dir is not None:
        _persist(result, bundle, out_dir)

    if verbose:
        print(
            f"[done] {exp_name}: test_acc={result['test']['accuracy']:.4f} "
            f"test_f1={result['test']['macro_f1']:.4f} "
            f"trainable={result['params']['trainable']:,} "
            f"vram={result['peak_vram_mb']:.0f}MB time={result['train_time_sec']:.1f}s "
            f"adapter={result['adapter_kb']:.1f}KB"
        )
    return result


def _persist(result: dict, bundle, out_dir: Path) -> None:
    """Write adapter.pt (LoRA only) and the two JSON records into ``out_dir``."""
    from src.lora import adapter_size_kb, save_adapter
    from src.train import save_record

    out_dir.mkdir(parents=True, exist_ok=True)
    if bundle.is_lora:
        adapter_path = save_adapter(
            bundle.model,
            out_dir / "adapter.pt",
            extra_meta={
                "placement": bundle.placement,
                "test_accuracy": result["test"].get("accuracy"),
                "seed": result["train_config"]["seed"],
            },
        )
        result["adapter_path"] = str(adapter_path)
        result["adapter_kb"] = adapter_size_kb(adapter_path)
    save_record(result, out_dir)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run one LoRA experiment")
    p.add_argument("--config", type=str, default=None, help="configs/*.yaml")
    p.add_argument("--name", type=str, default=None, help="experiment name inside the config")
    p.add_argument("--group", type=str, default=None, help="preset key inside the config")
    p.add_argument("--mode", type=str, default=None, help="frozen | full_ft | lora")
    p.add_argument("--placement", type=str, default=None)
    p.add_argument("--r", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--init-mode", dest="init_mode", type=str, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--max-length", dest="max_length", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-train", dest="max_train", type=int, default=None)
    p.add_argument("--max-eval", dest="max_eval", type=int, default=None)
    p.add_argument("--out-root", dest="out_root", type=str, default=str(RESULTS_DIR))
    p.add_argument("--smoke", action="store_true", help="64 train / 64 eval, 1 epoch, no saving")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def resolve_spec(args) -> tuple[dict, str]:
    """CLI flags win; otherwise pull the named experiment out of the config file."""
    cfg = load_group_config(args.config)

    spec: dict = {}
    name = args.name
    if name:
        entry = find_experiment(cfg, name)
        spec.update(entry.get("model") or {})
        if entry.get("lr") is not None:
            spec["lr"] = entry["lr"]
        cfg = deep_merge(cfg, {k: v for k, v in entry.items() if k in ("train", "data")})
    elif args.group:
        preset = (cfg.get("presets") or {}).get(args.group)
        if preset is None:
            raise KeyError(f"preset {args.group!r} not found")
        entries = preset.get("experiments") or []
        if not entries:
            raise KeyError(f"preset {args.group!r} is empty")
        name = entries[0]["name"]
        spec.update(entries[0].get("model") or {})

    cli = {
        "mode": args.mode,
        "placement": args.placement,
        "r": args.r,
        "alpha": args.alpha,
        "init_mode": args.init_mode,
    }
    spec.update({k: v for k, v in cli.items() if v is not None})

    if not spec.get("mode"):
        spec["mode"] = "lora"
    if name is None:
        parts = [spec["mode"]]
        if spec["mode"] == "lora":
            parts += [str(spec.get("placement")), f"r{spec.get('r')}"]
        name = "_".join(parts)

    return deep_merge(cfg, {"model": spec}), name


def main(argv=None) -> int:
    args = parse_args(argv)
    merged, name = resolve_spec(args)
    spec = merged["model"]

    train_cfg = build_train_config(
        merged,
        {
            "seed": args.seed,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
        },
    )

    save = not args.smoke
    if args.smoke:
        train_cfg = TrainConfig(
            **{
                **train_cfg.__dict__,
                "epochs": 1,
                "max_train_samples": args.max_train or 64,
                "max_eval_samples": args.max_eval or 64,
                "log_every": 10,
            }
        )
        name = f"smoke_{name}"

    result = run_single(
        spec,
        train_cfg,
        name,
        out_root=Path(args.out_root),
        save=save,
        verbose=not args.quiet,
    )

    if not save:
        print(json.dumps(
            {
                "experiment": name,
                "test_accuracy": result["test"]["accuracy"],
                "test_macro_f1": result["test"]["macro_f1"],
                "trainable_params": result["params"]["trainable"],
                "peak_vram_mb": round(result["peak_vram_mb"], 1),
                "train_time_sec": round(result["train_time_sec"], 2),
                "grad_log": result["grad_log"],
            },
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    raise SystemExit(main())
