"""Grokking on modular arithmetic with full-batch AdamW (paper Sections 4-6).

Model weights stay fp32; only the logits are cast to the chosen dtype right before
the loss ("logit precision at the loss"), and the gradient flows back through the cast.
"""
import json
import math
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import losses as L

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
TASKS = {
    "add": lambda a, b, p: (a + b) % p,
    "sq": lambda a, b, p: (a * a + b * b) % p,
    "cube": lambda a, b, p: (a ** 3 + b) % p,
}


@dataclass
class Config:
    task: str = "add"          # add | sq | cube
    p: int = 31
    model: str = "transformer"  # transformer | mlp
    loss: str = "fixed"         # fixed | standard | torch | zerosum | stablemax
    dtype: str = "fp32"
    eps: float = 1e-8
    wd: float = 1.0
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.98
    epochs: int = 10_000
    train_frac: float = 0.5
    seed: int = 0
    d_model: int = 64
    heads: int = 4
    d_mlp: int = 256
    mlp_hidden: int = 512
    embed_std: float = 1.0      # embedding init std is embed_std / sqrt(d_model)
    bias: bool = True           # biases in the transformer MLP
    log_every: int = 10
    device: str = "cuda"


class Transformer(nn.Module):
    """1 layer, ReLU, no LayerNorm. Input tokens [a, b, '='], logits read at '='."""

    def __init__(self, p, d, heads, d_mlp, embed_std=1.0, bias=True):
        super().__init__()
        self.embed = nn.Embedding(p + 1, d)
        nn.init.normal_(self.embed.weight, std=embed_std / math.sqrt(d))
        self.pos = nn.Parameter(torch.randn(3, d) / math.sqrt(d))
        self.attn = nn.MultiheadAttention(d, heads, bias=False, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, d_mlp, bias=bias), nn.ReLU(), nn.Linear(d_mlp, d, bias=bias))
        self.unembed = nn.Linear(d, p, bias=False)

    def forward(self, x):
        h = self.embed(x) + self.pos
        h = h + self.attn(h, h, h, need_weights=False)[0]
        h = h + self.mlp(h)
        return self.unembed(h[:, -1])


class MLP(nn.Module):
    """2-layer ReLU MLP on concatenated one-hot a and b."""

    def __init__(self, p, hidden):
        super().__init__()
        self.p = p
        self.net = nn.Sequential(nn.Linear(2 * p, hidden), nn.ReLU(), nn.Linear(hidden, p))

    def forward(self, x):
        oh = torch.cat([F.one_hot(x[:, 0], self.p), F.one_hot(x[:, 1], self.p)], -1).float()
        return self.net(oh)


def make_data(cfg, device):
    p = cfg.p
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    y = TASKS[cfg.task](a, b, p)
    x = torch.stack([a, b, torch.full_like(a, p)], -1)
    g = torch.Generator().manual_seed(1000 + cfg.seed)
    perm = torch.randperm(p * p, generator=g)
    n = int(cfg.train_frac * p * p)
    tr, te = perm[:n], perm[n:]
    return (x[tr].to(device), y[tr].to(device)), (x[te].to(device), y[te].to(device))


def build_model(cfg):
    if cfg.model == "transformer":
        return Transformer(cfg.p, cfg.d_model, cfg.heads, cfg.d_mlp, cfg.embed_std, cfg.bias)
    return MLP(cfg.p, cfg.mlp_hidden)


def train(cfg: Config, out_path=None):
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(cfg.seed)
    (xtr, ytr), (xte, yte) = make_data(cfg, device)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                            eps=cfg.eps, weight_decay=cfg.wd)
    loss_fn = L.HARD_LOSSES[cfg.loss]
    dt = DTYPES[cfg.dtype]
    log = {"epoch": [], "train_loss": [], "margin": [], "train_acc": [], "test_acc": []}
    t0 = time.time()
    for ep in range(cfg.epochs + 1):
        logits = model(xtr)
        loss = loss_fn(logits.to(dt), ytr)
        if ep % cfg.log_every == 0 or ep == cfg.epochs:
            with torch.no_grad():
                te_logits = model(xte)
                log["epoch"].append(ep)
                log["train_loss"].append(loss.item())
                log["margin"].append(L.margin(logits.to(dt), ytr).mean().item())
                log["train_acc"].append((logits.argmax(-1) == ytr).float().mean().item())
                log["test_acc"].append((te_logits.argmax(-1) == yte).float().mean().item())
        if ep == cfg.epochs:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result = {"config": asdict(cfg), "final_test_acc": log["test_acc"][-1],
              "final_margin": log["margin"][-1], "seconds": time.time() - t0, "log": log}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f)
    return result
