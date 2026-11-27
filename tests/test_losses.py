import math

import pytest
import torch

from softmax_fix import losses as L

DTYPES = [torch.bfloat16, torch.float32, torch.float64]


def grad(f, z, *args):
    z = z.clone().requires_grad_(True)
    out = f(z, *args)
    (g,) = torch.autograd.grad(out, z)
    return out.detach(), g


def test_paper_hard_target_example():
    # Section 2 listing: z = [9, -9, -9], t = 0, float32.
    z, t = torch.tensor([[9.0, -9.0, -9.0]]), torch.tensor([0])
    v, g = grad(L.standard_cross_entropy, z, t)
    assert v.item() == 0.0 and g[0, 0].item() == 0.0  # Softmax Collapse
    assert g[0, 1].item() == pytest.approx(1.523e-8, rel=1e-3)
    v, g = grad(L.cross_entropy, z, t)
    assert v.item() == pytest.approx(3.046e-8, rel=1e-3)
    assert g[0].tolist() == pytest.approx([-3.046e-8, 1.523e-8, 1.523e-8], rel=1e-3)
    assert L.log_softmax(z)[0, 0].item() == pytest.approx(-3.046e-8, rel=1e-3)


def test_paper_soft_target_example():
    # Section 3 listing: exact fp64 gradient [-4.596e-8, 4.144e-8, 4.513e-9].
    z_t = torch.tensor([[2.0, 1.0, 0.0]])
    z_s = z_t + torch.tensor([[-1e-7, 1e-7, 0.0]])
    _, g = grad(L.soft_target_cross_entropy, z_s, z_t)
    assert g[0].tolist() == pytest.approx([-4.596e-8, 4.144e-8, 4.513e-9], rel=2e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fixed_matches_fp64_reference(dtype):
    torch.manual_seed(0)
    z = (torch.randn(64, 11) * 3).to(dtype)
    t = torch.randint(0, 11, (64,))
    ref = torch.nn.functional.cross_entropy(z.double(), t, reduction="none")
    out = L.cross_entropy(z, t, reduction="none").double()
    tol = {torch.bfloat16: 3e-2, torch.float32: 1e-5, torch.float64: 1e-12}[dtype]
    assert torch.allclose(out, ref, rtol=tol, atol=tol)
    assert torch.allclose(L.log_softmax(z).double(), torch.log_softmax(z.double(), -1), rtol=tol, atol=10 * tol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_target_gradient_survives_past_the_cliff(dtype):
    m = {torch.bfloat16: 12.0, torch.float32: 25.0, torch.float64: 45.0}[dtype]
    z = torch.tensor([[m, 0.0, 0.0, 0.0]], dtype=dtype)
    t = torch.tensor([0])
    _, g = grad(lambda z, t: L.cross_entropy(z, t, "sum"), z, t)
    assert g[0, 0].item() < 0
    assert abs(g.double().sum().item()) <= 1e-2 * abs(g[0, 0].item())
    _, g_std = grad(lambda z, t: L.standard_cross_entropy(z, t, "sum"), z, t)
    assert g_std[0, 0].item() == 0.0  # standard target gradient collapsed
    assert g_std[0, 1].item() > 0  # non-target gradients did not


@pytest.mark.parametrize("dtype", DTYPES)
def test_soft_target_gradient_is_zero_at_teacher(dtype):
    torch.manual_seed(1)
    z = (torch.randn(32, 7) * 2).to(dtype)
    _, g = grad(L.soft_target_cross_entropy, z, z.clone())
    assert torch.count_nonzero(g).item() == 0


def test_no_nan_with_masked_logits():
    # Erratum: all but one logit at -inf must not give NaN gradients.
    z = torch.tensor([[3.0, float("-inf"), float("-inf")]])
    _, g = grad(L.cross_entropy, z, torch.tensor([0]))
    assert torch.isfinite(g).all()
    _, g = grad(lambda z: L.log_softmax(z)[0, 0], z)
    assert torch.isfinite(g).all()


def test_margin_definition():
    z = torch.tensor([[5.0, 1.0, 1.0]])
    assert L.margin(z, torch.tensor([0])).item() == pytest.approx(5 - (1 + math.log(2)))


def test_zero_sum_gradient_sums_to_zero():
    z = torch.tensor([[30.0, 0.0, 0.0]], dtype=torch.float64)
    _, g = grad(L.zero_sum_cross_entropy, z, torch.tensor([0]))
    assert abs(g.sum().item()) < 1e-15


def test_jax_soft_target_cross_entropy_parity_and_cancellation():
    assert L.SOFT_LOSSES == {
        "fixed": L.soft_target_cross_entropy,
        "standard": L.jax_soft_target_cross_entropy,
        "torch": L.standard_soft_target_cross_entropy,
    }
    torch.manual_seed(0)
    for dt, tol in [(torch.float32, 1e-5), (torch.float64, 1e-12)]:
        z_s0 = (torch.randn(16, 11) * 2).to(dt)
        z_t0 = (torch.randn(16, 11) * 2).to(dt)
        z_s = z_s0.clone().requires_grad_(True)
        out = L.jax_soft_target_cross_entropy(z_s, z_t0, reduction="none")
        (g,) = torch.autograd.grad(out.sum(), z_s)
        z_s64 = z_s0.double().requires_grad_(True)
        z_t64 = z_t0.double()
        ref = -(torch.softmax(z_t64, -1) * torch.log_softmax(z_s64, -1)).sum(-1)
        (g_ref,) = torch.autograd.grad(ref.sum(), z_s64)
        assert torch.allclose(out.double(), ref, rtol=tol, atol=tol)
        assert torch.allclose(g.double(), g_ref, rtol=tol, atol=tol)

    torch.manual_seed(1)
    z = (torch.randn(32, 7) * 2).to(torch.bfloat16)
    _, g_std = grad(L.SOFT_LOSSES["standard"], z, z.clone())
    _, g_fixed = grad(L.SOFT_LOSSES["fixed"], z, z.clone())
    assert torch.count_nonzero(g_std).item() > 0
    assert torch.count_nonzero(g_fixed).item() == 0
