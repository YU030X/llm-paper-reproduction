"""Hand-written MiniLoRA (Hu et al., 2021) — zero dependency on the `peft` library.

Core math:  W = W_0 + (alpha / r) * B A, with A: (r, d_in), B: (d_out, r).

Layout notes
------------
* ``LoRALinear`` *wraps* an existing ``nn.Linear`` (kept reachable as ``.base``) instead of
  rebuilding it, so every original pretrained weight object is preserved bit-for-bit.
* ``lora_A`` is ``(r, in_features)`` and ``lora_B`` is ``(out_features, r)``, matching the
  paper and huggingface/peft. The forward pass is therefore
  ``h = base(x) + scaling * (dropout(x) @ A.T @ B.T)``.
* ``merged`` guards double-merging: calling ``merge_weights()`` twice must not add the
  low-rank delta twice.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

INIT_MODES = ("b_zero", "a_zero", "both_random")

# Names created by LoRALinear; used everywhere to tell adapter params from pretrained ones.
LORA_PARAM_NAMES = ("lora_A", "lora_B")

ADAPTER_FORMAT = "mini-lora-v1"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def is_lora_param(name: str) -> bool:
    """True if a dotted parameter name belongs to a LoRA adapter (A or B matrix)."""
    return any(part in LORA_PARAM_NAMES for part in name.split("."))


def _match_name(name: str, patterns: Sequence[str]) -> bool:
    """Suffix match by default; a pattern starting with ``re:`` is used as a regex."""
    for pat in patterns:
        if pat.startswith("re:"):
            if re.search(pat[3:], name):
                return True
        elif name.endswith(pat):
            return True
    return False


# --------------------------------------------------------------------------------------
# LoRALinear
# --------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """``h = W_0 x + (alpha / r) * B A dropout(x)`` around a frozen-ish ``nn.Linear``."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        init_mode: str = "b_zero",
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}")
        if init_mode not in INIT_MODES:
            raise ValueError(f"init_mode must be one of {INIT_MODES}, got {init_mode!r}")
        if r <= 0:
            raise ValueError(f"r must be positive, got {r}")

        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.alpha = float(alpha)
        self.init_mode = init_mode
        self.scaling = self.alpha / self.r

        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # merge state flag — protects against additive drift on repeated merges
        self.merged = False
        self.reset_lora_parameters()

    # -- init -------------------------------------------------------------------------
    def reset_lora_parameters(self) -> None:
        """(Re)initialise A/B according to ``init_mode``.

        * ``b_zero``       : A ~ Kaiming-uniform, B = 0  (paper default; delta W = 0 at step 0)
        * ``a_zero``       : A = 0, B ~ Kaiming-uniform (delta W = 0, mirrored gradient pathology)
        * ``both_random``  : A, B both random (delta W != 0, injects an initial perturbation)
        """
        with torch.no_grad():
            if self.init_mode == "b_zero":
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                nn.init.zeros_(self.lora_B)
            elif self.init_mode == "a_zero":
                nn.init.zeros_(self.lora_A)
                nn.init.kaiming_uniform_(self.lora_B, a=math.sqrt(5))
            elif self.init_mode == "both_random":
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.lora_B, a=math.sqrt(5))
        self.merged = False

    # -- forward ----------------------------------------------------------------------
    @property
    def delta_weight(self) -> torch.Tensor:
        """(out_features, in_features) low-rank update, already scaled by alpha / r."""
        if self.r == 0:
            return torch.zeros_like(self.base.weight)
        return (self.scaling * (self.lora_B @ self.lora_A)).to(self.base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged or self.r == 0:
            return out
        # x: (..., in) -> (..., r) -> (..., out)
        delta = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling

    # -- merge / unmerge --------------------------------------------------------------
    @torch.no_grad()
    def merge_weights(self) -> "LoRALinear":
        """Fold BA into the frozen weight. Idempotent thanks to the ``merged`` flag."""
        if self.merged:
            return self
        self.base.weight.add_(self.delta_weight)
        self.merged = True
        return self

    @torch.no_grad()
    def unmerge_weights(self) -> "LoRALinear":
        """Remove the folded BA, restoring the exact original W_0. Idempotent."""
        if not self.merged:
            return self
        self.base.weight.sub_(self.delta_weight)
        self.merged = False
        return self

    # -- misc -------------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, r={self.r}, "
            f"alpha={self.alpha:g}, scaling={self.scaling:g}, "
            f"init={self.init_mode}, merged={self.merged}"
        )


# --------------------------------------------------------------------------------------
# injection
# --------------------------------------------------------------------------------------
def get_lora_modules(model: nn.Module) -> Iterable[tuple[str, LoRALinear]]:
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            yield name, mod


def inject_lora(
    model: nn.Module,
    target_modules: Sequence[str],
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    init_mode: str = "b_zero",
) -> list[str]:
    """In-place replacement of matching ``nn.Linear`` layers with ``LoRALinear``.

    ``target_modules`` entries are matched with ``name.endswith(entry)``. An entry starting
    with ``re:`` is interpreted as a regular expression searched against the full dotted
    module name — needed when a bare suffix is ambiguous (e.g. discriminating
    ``…layer.0.output.dense`` from ``…attention.output.dense``).

    Returns the list of replaced module names.
    """
    if not target_modules:
        return []

    # collect first: mutating the module tree while iterating named_modules() is unsafe
    hits: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear) or not isinstance(mod, nn.Linear):
            continue
        if _match_name(name, target_modules):
            hits.append((name, mod))

    for name, mod in hits:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            LoRALinear(mod, r=r, alpha=alpha, dropout=dropout, init_mode=init_mode),
        )

    return [name for name, _ in hits]


# --------------------------------------------------------------------------------------
# freezing
# --------------------------------------------------------------------------------------
def freeze_parameters(
    model: nn.Module,
    train_bias: str = "none",
    keep_trainable_prefixes: Sequence[str] = ("classifier",),
) -> list[str]:
    """Freeze every pretrained weight, keep LoRA adapters (+ head) trainable.

    ``train_bias``:
        * ``"none"`` — no bias is trained unless covered by ``keep_trainable_prefixes``;
        * ``"all"``  — every bias tensor stays trainable (``bias="all"`` in the paper);
        * ``"lora"`` — only the biases of LoRA-wrapped layers stay trainable.

    ``keep_trainable_prefixes`` defaults to the classification head, which is randomly
    initialised and therefore *must* be trained — a classic footgun when freezing.
    """
    if train_bias not in ("none", "all", "lora"):
        raise ValueError(f"train_bias must be none|all|lora, got {train_bias!r}")

    lora_bias_names = {f"{name}.base.bias" for name, _ in get_lora_modules(model)}
    prefixes = tuple(keep_trainable_prefixes or ())

    trainable: list[str] = []
    for name, param in model.named_parameters():
        keep = is_lora_param(name)
        if not keep and prefixes and name.startswith(prefixes):
            keep = True
        if not keep and name.endswith("bias"):
            if train_bias == "all":
                keep = True
            elif train_bias == "lora" and name in lora_bias_names:
                keep = True
        param.requires_grad_(keep)
        if keep:
            trainable.append(name)
    return trainable


# --------------------------------------------------------------------------------------
# merge / unmerge / count
# --------------------------------------------------------------------------------------
def merge_all_lora(model: nn.Module) -> int:
    """Merge every LoRALinear in the tree. Returns how many were merged."""
    n = 0
    for _, mod in get_lora_modules(model):
        was_merged = mod.merged
        mod.merge_weights()
        n += int(not was_merged)
    return n


def unmerge_all_lora(model: nn.Module) -> int:
    """Undo every merge. Returns how many were unmerged."""
    n = 0
    for _, mod in get_lora_modules(model):
        was_merged = mod.merged
        mod.unmerge_weights()
        n += int(was_merged)
    return n


def count_parameters(model: nn.Module) -> dict[str, float | int]:
    """Total / trainable / LoRA parameter counts and ratios."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora = sum(p.numel() for n, p in model.named_parameters() if is_lora_param(n))
    return {
        "total": total,
        "trainable": trainable,
        "lora": lora,
        "frozen": total - trainable,
        "lora_ratio": lora / total if total else 0.0,
        "trainable_ratio": trainable / total if total else 0.0,
        "lora_vs_trainable_ratio": lora / trainable if trainable else 0.0,
    }


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The adapter tensors only (what an optimizer should see)."""
    return [p for n, p in model.named_parameters() if is_lora_param(n)]


# --------------------------------------------------------------------------------------
# adapter IO
# --------------------------------------------------------------------------------------
def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Detached CPU copy of every LoRA tensor (a few hundred KB, never the full model)."""
    return {
        name: param.detach().to("cpu").clone()
        for name, param in model.named_parameters()
        if is_lora_param(name)
    }


def save_adapter(
    model: nn.Module,
    path: str | Path,
    extra_meta: dict | None = None,
) -> Path:
    """Persist *only* the LoRA deltas plus the config needed to rebuild them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    modules = list(get_lora_modules(model))
    if not modules:
        raise ValueError("save_adapter: model contains no LoRALinear modules")

    first = modules[0][1]
    meta = {
        "format": ADAPTER_FORMAT,
        "r": first.r,
        "alpha": first.alpha,
        "scaling": first.scaling,
        "dropout": getattr(first.lora_dropout, "p", 0.0),
        "init_mode": first.init_mode,
        "injected_modules": [name for name, _ in modules],
        "num_injected": len(modules),
    }
    meta.update(extra_meta or {})

    torch.save({"meta": meta, "state": adapter_state_dict(model)}, path)
    return path


def load_adapter(model: nn.Module, path: str | Path, strict: bool = True) -> dict:
    """Load LoRA deltas back into an (already injected, unmerged) model."""
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("meta", {}).get("format") != ADAPTER_FORMAT:
        raise ValueError(f"{path} is not a {ADAPTER_FORMAT} adapter file")

    meta: dict = ckpt["meta"]
    state: dict[str, torch.Tensor] = ckpt["state"]
    target = dict(model.named_parameters())

    unknown = [k for k in state if k not in target]
    if unknown and strict:
        raise KeyError(f"adapter keys not present in model: {unknown[:5]}")

    loaded, mismatched = [], []
    with torch.no_grad():
        for key, value in state.items():
            param = target.get(key)
            if param is None:
                continue
            if tuple(param.shape) != tuple(value.shape):
                mismatched.append((key, tuple(value.shape), tuple(param.shape)))
                continue
            param.copy_(value.to(device=param.device, dtype=param.dtype))
            loaded.append(key)

    if mismatched and strict:
        raise ValueError(f"adapter shape mismatch (file, model): {mismatched[:3]}")
    if not loaded and strict:
        raise KeyError("load_adapter: no parameter matched, wrong target modules?")

    return {"meta": meta, "loaded": loaded, "skipped": unknown, "mismatched": mismatched}


def adapter_size_kb(path: str | Path) -> float:
    return Path(path).stat().st_size / 1024.0
