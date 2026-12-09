import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import LoRALinear  # noqa: E402


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_pair(device, *, in_f=16, out_f=8, r=4, alpha=16.0, seed=0, init_mode="b_zero"):
    """A reference nn.Linear and a LoRALinear wrapping an identical copy."""
    torch.manual_seed(seed)
    base = torch.nn.Linear(in_f, out_f)
    wrapped = LoRALinear(
        base, r=r, alpha=alpha, dropout=0.0, init_mode=init_mode
    ).to(device)
    return base.to(device), wrapped


def feed(model, seed=1, shape=(3, 5, 16), device="cpu"):
    torch.manual_seed(seed)
    x = torch.randn(*shape, device=device)
    out = model(x)
    loss = out.pow(2).sum()
    loss.backward()
    return x, out, loss


# --------------------------------------------------------------------------------------
# forward
# --------------------------------------------------------------------------------------
def test_zero_init_is_identity_at_step_zero(device):
    """B = 0 means the adapter is a no-op: LoRA output must equal W0 x exactly."""
    base, wrapped = make_pair(device)
    x = torch.randn(4, 16, device=device)
    assert torch.allclose(wrapped(x), base(x), atol=0.0)
    assert wrapped.lora_B.abs().sum().item() == 0.0


def test_forward_matches_manual_formula(device):
    """h = W0 x + (alpha/r) * B A x, checked against an explicit matmul."""
    base, wrapped = make_pair(device, r=4, alpha=8.0, init_mode="both_random")
    wrapped.lora_B.data.normal_(0, 0.1)
    x = torch.randn(2, 7, 16, device=device)

    manual = (
        x @ base.weight.T
        + base.bias
        + (8.0 / 4) * (x @ wrapped.lora_A.T @ wrapped.lora_B.T)
    )
    assert (wrapped(x) - manual).abs().max().item() < 1e-6


def test_scaling_is_alpha_over_r(device):
    _, w4 = make_pair(device, r=4, alpha=8.0)
    _, w8 = make_pair(device, r=8, alpha=16.0)
    assert w4.scaling == pytest.approx(2.0)
    assert w8.scaling == pytest.approx(2.0)


# --------------------------------------------------------------------------------------
# merge / unmerge
# --------------------------------------------------------------------------------------
def test_merge_preserves_output(device):
    _, wrapped = make_pair(device, init_mode="both_random")
    wrapped.lora_B.data.normal_(0, 0.05)
    x = torch.randn(8, 16, device=device)
    before = wrapped(x).clone()

    wrapped.merge_weights()
    assert wrapped.merged is True
    after = wrapped(x)

    assert (before - after).abs().max().item() < 1e-5


def test_merge_then_unmerge_restores_exact_weight(device):
    _, wrapped = make_pair(device, init_mode="both_random")
    wrapped.lora_B.data.normal_(0, 0.05)
    w0 = wrapped.base.weight.detach().clone()

    wrapped.merge_weights()
    wrapped.unmerge_weights()
    assert wrapped.merged is False
    assert (wrapped.base.weight - w0).abs().max().item() < 1e-6


def test_repeated_merge_is_idempotent(device):
    """The classic bug: merging twice would add the delta twice."""
    _, wrapped = make_pair(device, init_mode="both_random")
    wrapped.lora_B.data.normal_(0, 0.05)

    delta = wrapped.delta_weight.detach().clone()
    w0 = wrapped.base.weight.detach().clone()

    wrapped.merge_weights()
    w_after_first = wrapped.base.weight.detach().clone()
    wrapped.merge_weights()
    wrapped.merge_weights()

    assert (wrapped.base.weight - w_after_first).abs().max().item() == 0.0
    assert (wrapped.base.weight - (w0 + delta)).abs().max().item() < 1e-6


def test_repeated_unmerge_is_idempotent(device):
    _, wrapped = make_pair(device, init_mode="both_random")
    wrapped.lora_B.data.normal_(0, 0.05)
    w0 = wrapped.base.weight.detach().clone()

    wrapped.merge_weights()
    wrapped.unmerge_weights()
    wrapped.unmerge_weights()
    assert (wrapped.base.weight - w0).abs().max().item() < 1e-6


def test_unmerge_restores_gradient_path(device):
    _, wrapped = make_pair(device, init_mode="both_random")
    wrapped.merge_weights()
    wrapped.unmerge_weights()

    x = torch.randn(4, 16, device=device)
    wrapped(x).pow(2).sum().backward()
    assert wrapped.lora_A.grad is not None and wrapped.lora_A.grad.abs().sum() > 0


# --------------------------------------------------------------------------------------
# the step-1 vs step-2 gradient mechanism
# --------------------------------------------------------------------------------------
def test_step1_B_has_grad_A_has_zero_grad(device):
    """With B = 0: dL/dB != 0 but dL/dA == 0 exactly (paper's open question 3)."""
    _, wrapped = make_pair(device, init_mode="b_zero")
    x = torch.randn(4, 16, device=device)
    wrapped(x).pow(2).sum().backward()

    assert wrapped.lora_B.grad is not None
    assert wrapped.lora_B.grad.abs().sum().item() > 0.0
    assert wrapped.lora_A.grad is not None
    assert wrapped.lora_A.grad.abs().sum().item() == 0.0


def test_step2_A_grad_becomes_nonzero_after_one_update(device):
    _, wrapped = make_pair(device, init_mode="b_zero")
    opt = torch.optim.SGD(wrapped.parameters(), lr=1.0)
    x = torch.randn(4, 16, device=device)

    # step 1
    wrapped(x).pow(2).sum().backward()
    assert wrapped.lora_A.grad.abs().sum().item() == 0.0
    opt.step()
    opt.zero_grad(set_to_none=True)

    # B has left zero, so A now receives signal
    assert wrapped.lora_B.abs().sum().item() > 0.0
    wrapped(x).pow(2).sum().backward()
    assert wrapped.lora_A.grad.abs().sum().item() > 0.0


def test_a_zero_mirrors_the_pathology(device):
    """init_mode='a_zero' swaps the roles: A gets gradient at step 1, B does not."""
    _, wrapped = make_pair(device, init_mode="a_zero")
    x = torch.randn(4, 16, device=device)
    wrapped(x).pow(2).sum().backward()

    assert wrapped.lora_A.grad.abs().sum().item() > 0.0
    assert wrapped.lora_B.grad.abs().sum().item() == 0.0


def test_both_random_receives_both_grads_at_step_one(device):
    _, wrapped = make_pair(device, init_mode="both_random")
    x = torch.randn(4, 16, device=device)
    wrapped(x).pow(2).sum().backward()

    assert wrapped.lora_A.grad.abs().sum().item() > 0.0
    assert wrapped.lora_B.grad.abs().sum().item() > 0.0


# --------------------------------------------------------------------------------------
# misc
# --------------------------------------------------------------------------------------
def test_dropout_changes_output_in_train_mode(device):
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 8)
    wrapped = LoRALinear(base, r=4, alpha=8.0, dropout=0.5).to(device)
    wrapped.lora_B.data.normal_(0, 0.1)
    x = torch.randn(32, 16, device=device)

    wrapped.train()
    assert not torch.allclose(wrapped(x), wrapped(x))

    wrapped.eval()
    assert torch.allclose(wrapped(x), wrapped(x))


def test_rejects_bad_init_mode():
    with pytest.raises(ValueError):
        LoRALinear(torch.nn.Linear(4, 4), init_mode="nope")


def test_delta_weight_matches_ba_product(device):
    _, wrapped = make_pair(device, r=4, alpha=8.0, init_mode="both_random")
    expected = 2.0 * (wrapped.lora_B @ wrapped.lora_A)
    assert (wrapped.delta_weight - expected).abs().max().item() < 1e-6
