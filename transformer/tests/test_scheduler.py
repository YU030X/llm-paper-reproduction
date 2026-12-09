"""Noam warmup schedule tests."""

from __future__ import annotations

import math

import pytest
import torch

from src.scheduler import NoamWarmupScheduler, noam_lr_factor


def _make_opt(lr: float = 1.0):
    param = torch.nn.Parameter(torch.zeros(3))
    return torch.optim.Adam([param], lr=lr, betas=(0.9, 0.98), eps=1e-9)


def test_noam_curve_rises_then_decays():
    d_model, warmup = 128, 100
    factors = [noam_lr_factor(step, d_model, warmup) for step in range(1, 401)]

    # strictly increasing during warmup
    assert all(factors[i] < factors[i + 1] for i in range(warmup - 1))
    # peak at exactly the warmup step
    assert max(factors) == pytest.approx(factors[warmup - 1])
    # strictly decreasing afterwards
    assert all(factors[i] > factors[i + 1] for i in range(warmup, len(factors) - 1))


def test_noam_peak_value_matches_formula():
    d_model, warmup = 128, 400
    expected = d_model ** -0.5 * warmup ** -0.5
    assert noam_lr_factor(warmup, d_model, warmup) == pytest.approx(expected)
    # the linear branch equals the inverse-sqrt branch at the peak
    assert warmup ** -0.5 == pytest.approx(warmup * warmup ** -1.5)


def test_noam_linear_warmup_slope():
    """During warmup lr(step) is exactly proportional to step."""
    d_model, warmup = 512, 200
    a = noam_lr_factor(10, d_model, warmup)
    b = noam_lr_factor(20, d_model, warmup)
    assert b / a == pytest.approx(2.0)


def test_noam_decay_follows_step_pow_minus_half():
    """After warmup the curve decays as step^-0.5 (ratio preserved)."""
    d_model, warmup = 128, 50
    a = noam_lr_factor(200, d_model, warmup)
    b = noam_lr_factor(800, d_model, warmup)
    # 800 is 4x 200 -> factor 2x smaller
    assert a / b == pytest.approx(2.0, rel=1e-6)


def test_scheduler_drives_optimizer_lr():
    opt = _make_opt(lr=1.0)
    sched = NoamWarmupScheduler(opt, d_model=128, warmup_steps=10, lr_schedule="noam")
    lrs = []
    for _ in range(15):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[0] < lrs[9]                      # warmup
    assert lrs[9] > lrs[-1]                     # decay after the peak
    assert lrs[9] == pytest.approx(128 ** -0.5 * 10 ** -0.5, rel=1e-6)


def test_constant_schedule_keeps_base_lr():
    opt = _make_opt(lr=0.7)
    sched = NoamWarmupScheduler(opt, d_model=128, warmup_steps=10, lr_schedule="constant")
    for _ in range(30):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.7)
    assert sched.current_factor() == 1.0


def test_scheduler_rejects_unknown_schedule():
    with pytest.raises(ValueError):
        NoamWarmupScheduler(_make_opt(), d_model=64, lr_schedule="cosine")


@pytest.mark.parametrize("step", [0, -3])
def test_noam_handles_non_positive_steps(step):
    """Step 0 is what LambdaLR passes on the first construction."""
    value = noam_lr_factor(step, 128, 100)
    assert math.isfinite(value) and value > 0
