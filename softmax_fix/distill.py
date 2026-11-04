"""Soft-target distillation with the student initialized at the teacher (paper Section 7, Figure 7).

Teacher: 2-layer ReLU MLP trained to 100% test accuracy on a+b mod 53 (50% split), in fp32.
Student: a copy of the teacher's fp32 weights. 2,000 full-batch Adam steps (lr 2e-3, betas 0.9/0.98,
wd 0, eps 1e-8) at temperature T=4. The forward pass and loss run in bf16, fp32 or fp64: master
weights stay fp32 and are cast differentiably for the forward. The true gradient is zero at step 0,
so any movement comes from rounding error in the loss.
"""
import copy
import json
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import losses as L
from .grokking import DTYPES, MLP, Config as GConfig, make_data


@dataclass
class DistillConfig:
    p: int = 53
    hidden: int = 512
    loss: str = "fixed"   # fixed | standard
    dtype: str = "fp32"
    steps: int = 2000
    lr: float = 2e-3
    eps: float = 1e-8
    temperature: float = 4.0
    seed: int = 0
    teacher_epochs: int = 20000
    teacher_wd: float = 1.0
    device: str = "cuda"
    log_every: int = 10


def train_teacher(cfg, data, device):
    torch.manual_seed(cfg.seed)
    (xtr, ytr), (xte, yte) = data
    model = MLP(cfg.p, cfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=cfg.teacher_wd)
    for ep in range(cfg.teacher_epochs):
        loss = L.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if ep % 500 == 0:
            with torch.no_grad():
                acc = (model(xte).argmax(-1) == yte).float().mean().item()
            if acc == 1.0 and (model(xtr).argmax(-1) == ytr).all():
                return model, ep, acc
    with torch.no_grad():
        acc = (model(xte).argmax(-1) == yte).float().mean().item()
    return model, cfg.teacher_epochs, acc


def forward_in(model, x, dtype):
    """Run the MLP with its fp32 parameters cast to dtype (differentiable cast)."""
    lin1, lin2 = model.net[0], model.net[2]
    oh = torch.cat([F.one_hot(x[:, 0], model.p), F.one_hot(x[:, 1], model.p)], -1).to(dtype)
    h = F.relu(F.linear(oh, lin1.weight.to(dtype), lin1.bias.to(dtype)))
    return F.linear(h, lin2.weight.to(dtype), lin2.bias.to(dtype))


def run(cfg: DistillConfig, out_path=None, teacher=None):
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    data = make_data(GConfig(task="add", p=cfg.p, seed=cfg.seed), device)
    (xtr, ytr), (xte, yte) = data
    t0 = time.time()
    if teacher is None:
        teacher, t_ep, t_acc = train_teacher(cfg, data, device)
    else:
        t_ep, t_acc = None, (teacher(xte).argmax(-1) == yte).float().mean().item()
    teacher.eval()
    student = copy.deepcopy(teacher)
    dt = DTYPES[cfg.dtype]
    T = cfg.temperature
    loss_fn = L.soft_target_cross_entropy if cfg.loss == "fixed" else L.standard_soft_target_cross_entropy
    with torch.no_grad():
        zt_tr = forward_in(teacher, xtr, dt) / T
        zt_te64 = forward_in(teacher, xte, torch.float64) / T
    opt = torch.optim.Adam(student.parameters(), lr=cfg.lr, betas=(0.9, 0.98), eps=cfg.eps)
    log = {"step": [], "kl": [], "test_acc": [], "param_dist": []}
    p0 = torch.cat([q.detach().flatten() for q in teacher.parameters()])
    for step in range(cfg.steps + 1):
        if step % cfg.log_every == 0 or step == cfg.steps:
            with torch.no_grad():
                zs_te = forward_in(student, xte, torch.float64) / T
                kl = F.kl_div(torch.log_softmax(zs_te, -1), torch.log_softmax(zt_te64, -1),
                              log_target=True, reduction="batchmean").item()
                acc = (zs_te.argmax(-1) == yte).float().mean().item()
                p = torch.cat([q.detach().flatten() for q in student.parameters()])
                log["step"].append(step)
                log["kl"].append(kl)
                log["test_acc"].append(acc)
                log["param_dist"].append((p - p0).norm().item())
        if step == cfg.steps:
            break
        zs = forward_in(student, xtr, dt) / T
        loss = loss_fn(zs, zt_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result = {"config": asdict(cfg), "teacher_test_acc": t_acc, "teacher_epochs": t_ep,
              "final_kl": log["kl"][-1], "max_kl": max(log["kl"]), "final_test_acc": log["test_acc"][-1],
              "seconds": time.time() - t0, "log": log}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f)
    return result, teacher
