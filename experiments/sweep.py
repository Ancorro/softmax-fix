"""Run a named grid of grokking configs on one GPU with N parallel workers.

python -m experiments.sweep <grid> [--workers 10]
Each run writes results/<grid>/<name>.json; existing files are skipped, so reruns resume.
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SEEDS5 = [0, 1, 2, 3, 4]


def grid(name):
    runs = []
    if name == "pilot2":
        for s in SEEDS5:
            runs.append((f"nobias-{s}", {"bias": "false", "seed": s, "log_every": 100}))
            runs.append((f"emb03-{s}", {"embed_std": 0.3, "seed": s, "log_every": 100}))
    elif name == "table1":
        # Table 1: a+b mod 31, lambda=1, 5 seeds.
        for loss, dt, eps, s in itertools.product(
                ["fixed", "standard"], ["bf16", "fp32", "fp64"], [1e-8, 1e-12, 1e-16], SEEDS5):
            runs.append((f"{loss}-{dt}-{eps:g}-{s}", {"loss": loss, "dtype": dt, "eps": eps, "seed": s}))
        for loss, dt, eps, s in itertools.product(["zerosum"], ["fp32"], [1e-8, 1e-12, 1e-16], SEEDS5):
            runs.append((f"{loss}-{dt}-{eps:g}-{s}", {"loss": loss, "dtype": dt, "eps": eps, "seed": s}))
        for loss, dt, eps, s in itertools.product(["stablemax"], ["fp32", "fp64"], [1e-8, 1e-12, 1e-16], SEEDS5):
            runs.append((f"{loss}-{dt}-{eps:g}-{s}", {"loss": loss, "dtype": dt, "eps": eps, "seed": s}))
    elif name == "slingshot":
        # Figure 2 bottom: MLP, no weight decay, eps=1e-16.
        for task, loss, s in itertools.product(["sq", "cube"], ["fixed", "standard"], SEEDS5):
            runs.append((f"{task}-{loss}-{s}", {"task": task, "p": 97, "model": "mlp", "loss": loss,
                                                "wd": 0.0, "eps": 1e-16, "seed": s}))
    elif name == "benchmarks":
        # Figure 6: four tasks at eps=1e-12; fixed fp32, standard fp32, standard fp64.
        tasks = [("add113", {"task": "add", "p": 113}), ("add31", {"task": "add", "p": 31}),
                 ("sq97", {"task": "sq", "p": 97, "model": "mlp", "wd": 0.2}),
                 ("cube97", {"task": "cube", "p": 97, "model": "mlp", "wd": 0.2})]
        for (tn, kw), (loss, dt), s in itertools.product(
                tasks, [("fixed", "fp32"), ("standard", "fp32"), ("standard", "fp64")], [0, 1, 2]):
            runs.append((f"{tn}-{loss}-{dt}-{s}", {**kw, "loss": loss, "dtype": dt, "eps": 1e-12, "seed": s}))
    else:
        raise SystemExit(f"unknown grid {name}")
    return runs


def run_one(outdir, name, kw):
    out = os.path.join(outdir, name + ".json")
    if os.path.exists(out):
        return f"skip {name}"
    args = [sys.executable, "-m", "experiments.run", "--out", out]
    for k, v in kw.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        return f"FAIL {name}: {p.stderr[-500:]}"
    return p.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    outdir = os.path.join("results", a.grid)
    os.makedirs(outdir, exist_ok=True)
    runs = grid(a.grid)
    print(f"{len(runs)} runs -> {outdir}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda r: run_one(outdir, *r), runs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
