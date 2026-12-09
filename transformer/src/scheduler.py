"""Noam warmup learning-rate schedule (Vaswani et al., 2017, §5.3).

    lr(step) = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)

which rises linearly for ``warmup`` steps and then decays proportionally to
``step^-0.5``.
"""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import LambdaLR


def noam_lr_factor(step: int, d_model: int, warmup_steps: int) -> float:
    """Schedule factor for a *1-based* step count (step >= 1)."""
    step = max(int(step), 1)
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))


class NoamWarmupScheduler(LambdaLR):
    """LambdaLR wrapper around :func:`noam_lr_factor`.

    Args:
        optimizer: the optimizer to schedule (built *before* the scheduler).
        d_model: model width, controls the global scale of the curve.
        warmup_steps: length of the linear warmup.
        lr_schedule: ablation switch (T4). ``"noam"`` uses the warmup curve,
            ``"constant"`` pins the factor to 1.0 (the optimizer's base lr).
        last_epoch: standard LambdaLR bookkeeping.
    """

    VALID_SCHEDULES = ("noam", "constant")

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        lr_schedule: str = "noam",
        last_epoch: int = -1,
    ) -> None:
        if lr_schedule not in self.VALID_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {self.VALID_SCHEDULES}, got {lr_schedule!r}"
            )
        self.d_model = d_model
        self.warmup_steps = max(int(warmup_steps), 1)
        self.lr_schedule = lr_schedule

        def _factor(step: int) -> float:
            if lr_schedule == "constant":
                return 1.0
            return noam_lr_factor(step, d_model, self.warmup_steps)

        super().__init__(optimizer, lr_lambda=_factor, last_epoch=last_epoch)

    def current_factor(self) -> float:
        """The schedule factor at the optimizer's current step."""
        return noam_lr_factor(
            self.last_epoch, self.d_model, self.warmup_steps
        ) if self.lr_schedule == "noam" else 1.0
