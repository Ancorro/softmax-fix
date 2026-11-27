"""Standard and fixed softmax / cross-entropy, plus the two baselines in Table 1.

The fixed functions follow the paper's code listings (Sections 2 and 3), ported from JAX to PyTorch.
Every function computes in the dtype of its inputs; casting to bf16/fp32/fp64 is the caller's job.
"""
import torch
import torch.nn.functional as F


def _mask(z, idx):
    return torch.zeros_like(z, dtype=torch.bool).scatter_(-1, idx, True)


def _zero(z):
    return torch.zeros((), dtype=z.dtype, device=z.device)


def log_softmax(z):
    """Fixed log-softmax: exact 0 at the argmax, then log1p of the non-max sum."""
    i_max = z.argmax(-1, keepdim=True)
    z_max = z.gather(-1, i_max)
    is_max = _mask(z, i_max)
    shifted = torch.where(is_max, _zero(z), z - z_max)
    exp_others = torch.where(is_max, _zero(z), torch.exp(shifted))
    s = exp_others.sum(-1, keepdim=True)
    return shifted - torch.log1p(s)


def softmax(z):
    return torch.exp(log_softmax(z))


def cross_entropy(z, t, reduction="mean"):
    """Fixed hard-target cross-entropy, -log_softmax(z)_t, with zero-sum gradients."""
    idx = t.unsqueeze(-1)
    z_t = z.gather(-1, idx)
    is_t = _mask(z, idx)
    shifted = torch.where(is_t, _zero(z), z - z_t)
    b = shifted.max(-1, keepdim=True).values  # >= 0 because the target slot is 0
    s = torch.where(is_t, _zero(z), torch.exp(shifted - b)).sum(-1)
    b = b.squeeze(-1)
    loss = b + torch.log1p(s + torch.expm1(-b))
    return _reduce(loss, reduction)


def standard_cross_entropy(z, t, reduction="mean"):
    """What frameworks ship: PyTorch's F.cross_entropy, run in the dtype of z."""
    return F.cross_entropy(z, t, reduction=reduction)


def soft_target_cross_entropy(z_s, z_t, reduction="mean"):
    """Fixed soft-target cross-entropy H(p, q), p = softmax(z_t), q = softmax(z_s).

    The forward value is the usual loss; the gradient w.r.t. z_s is replaced by
    g = q - p computed in log space, so g is exactly 0 when z_s == z_t.
    """
    z_t = z_t.detach()
    log_q = log_softmax(z_s)
    q, p = torch.exp(log_q), softmax(z_t)
    delta = z_s - z_t
    d = delta - (p * delta).sum(-1, keepdim=True)
    s = d - torch.log1p((p * torch.expm1(d)).sum(-1, keepdim=True))
    u = torch.where(s.abs() < 1, p * torch.expm1(s), q - p)
    g = u - q * u.sum(-1, keepdim=True)
    loss = -(p * log_q.detach()).sum(-1)
    loss = loss + (g.detach() * (z_s - z_s.detach())).sum(-1)
    return _reduce(loss, reduction)


def jax_log_softmax(z):
    """jax.nn.log_softmax: shifted - log(sum(exp(shifted))), every op in z's dtype.

    PyTorch's fused CUDA kernel accumulates bf16 in fp32, which moves the bf16 cliff;
    this op-by-op form matches the JAX code the paper measured.
    """
    shifted = z - z.max(-1, keepdim=True).values.detach()
    return shifted - torch.log(torch.exp(shifted).sum(-1, keepdim=True))


def jax_cross_entropy(z, t, reduction="mean"):
    """optax.softmax_cross_entropy_with_integer_labels written op by op."""
    loss = -jax_log_softmax(z).gather(-1, t.unsqueeze(-1)).squeeze(-1)
    return _reduce(loss, reduction)


def standard_soft_target_cross_entropy(z_s, z_t, reduction="mean"):
    loss = -(torch.softmax(z_t.detach(), -1) * torch.log_softmax(z_s, -1)).sum(-1)
    return _reduce(loss, reduction)


def jax_softmax(z):
    """jax.nn.softmax: exp(shifted) / sum(exp(shifted)), every op in z's dtype."""
    shifted = z - z.max(-1, keepdim=True).values.detach()
    e = torch.exp(shifted)
    return e / e.sum(-1, keepdim=True)


def jax_soft_target_cross_entropy(z_s, z_t, reduction="mean"):
    """Op-by-op JAX-style soft-target CE so bf16 runs match JAX on CUDA."""
    loss = -(jax_softmax(z_t.detach()) * jax_log_softmax(z_s)).sum(-1)
    return _reduce(loss, reduction)


def zero_sum_cross_entropy(z, t, reduction="mean"):
    """Baseline (Liu et al., 2026): standard CE, then subtract the mean logit gradient."""
    if z.requires_grad:
        z = z.clone()
        z.register_hook(lambda g: g - g.mean(-1, keepdim=True))
    return jax_cross_entropy(z, t, reduction)


def _stablemax_s(z):
    return torch.where(z >= 0, z + 1, 1 / (1 - torch.clamp(z, max=0)))


def stablemax_cross_entropy(z, t, reduction="mean"):
    """Baseline (Prieto et al., 2025): s(x) = x + 1 for x >= 0, 1 / (1 - x) for x < 0."""
    s = _stablemax_s(z)
    logp = torch.log(s) - torch.log(s.sum(-1, keepdim=True))
    loss = -logp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    return _reduce(loss, reduction)


def _reduce(x, reduction):
    if reduction == "mean":
        return x.mean()
    if reduction == "sum":
        return x.sum()
    return x


HARD_LOSSES = {
    "fixed": cross_entropy,
    "standard": jax_cross_entropy,
    "torch": standard_cross_entropy,
    "zerosum": zero_sum_cross_entropy,
    "stablemax": stablemax_cross_entropy,
}

SOFT_LOSSES = {
    "fixed": soft_target_cross_entropy,
    "standard": jax_soft_target_cross_entropy,
    "torch": standard_soft_target_cross_entropy,
}


def margin(z, t):
    """Logit margin m = z_t - logsumexp_{j != t} z_j (Eq. 2), computed in fp64."""
    z = z.detach().double()
    idx = t.unsqueeze(-1)
    z_t = z.gather(-1, idx).squeeze(-1)
    others = z.masked_fill(_mask(z, idx), float("-inf"))
    return z_t - torch.logsumexp(others, -1)
