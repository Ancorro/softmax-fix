"""Short CPU versions of the experiments (each well under a minute)."""
import pytest
import torch

from softmax_fix.distill import DistillConfig, MLP, run as run_distill
from softmax_fix.grokking import Config, train


def test_grokking_runs_and_memorizes_on_cpu():
    torch.set_num_threads(2)
    r = train(Config(p=11, epochs=150, lr=3e-3, device="cpu", log_every=50, d_mlp=64))
    assert r["log"]["train_acc"][-1] == 1.0
    assert r["final_margin"] > 3


def test_mlp_task_runs_on_cpu():
    r = train(Config(task="sq", p=13, model="mlp", mlp_hidden=64, wd=0.0, epochs=50, device="cpu", log_every=25))
    assert len(r["log"]["epoch"]) == 3


def test_fixed_distillation_does_not_move_student():
    torch.manual_seed(0)
    teacher = MLP(11, 32)
    for dt in ["bf16", "fp32"]:
        r, _ = run_distill(DistillConfig(p=11, hidden=32, dtype=dt, steps=20, device="cpu", log_every=10), teacher=teacher)
        assert r["max_kl"] == 0.0
        assert r["log"]["param_dist"][-1] == 0.0


def test_standard_distillation_drifts_in_bf16():
    torch.manual_seed(0)
    teacher = MLP(11, 32)
    r, _ = run_distill(DistillConfig(p=11, hidden=32, dtype="bf16", loss="standard", steps=20, device="cpu",
                                     log_every=10), teacher=teacher)
    assert r["log"]["param_dist"][-1] > 0.0


def test_distillation_invalid_loss_raises():
    teacher = MLP(5, 8)
    with pytest.raises(KeyError):
        run_distill(DistillConfig(p=5, hidden=8, loss="invalid", steps=1, device="cpu"), teacher=teacher)
