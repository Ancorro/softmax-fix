"""Figure 7: distillation from an identical teacher, 3 seeds x {bf16, fp32, fp64} x {fixed, standard}.

python -m experiments.distill [--seeds 3] [--device cuda]
One teacher per seed is trained once and shared by the six student runs.
"""
import argparse
import os

from softmax_fix.distill import DistillConfig, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/distill")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in range(a.seeds):
        teacher = None
        for dt in ["bf16", "fp32", "fp64"]:
            for loss in ["standard", "fixed"]:
                cfg = DistillConfig(loss=loss, dtype=dt, seed=s, device=a.device)
                r, teacher = run(cfg, os.path.join(a.out, f"{loss}-{dt}-{s}.json"), teacher)
                print(f"seed={s} {dt} {loss}: teacher_acc={r['teacher_test_acc']:.3f} "
                      f"(ep {r['teacher_epochs']}) max_kl={r['max_kl']:.2e} final_kl={r['final_kl']:.2e} "
                      f"acc={r['final_test_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
