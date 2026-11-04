"""Summarize results/ into results/summary.json and figures in results/figures/."""
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_TABLE1 = {  # (loss, dtype) -> acc at eps 1e-8, 1e-12, 1e-16, then margins
    ("fixed", "fp32"): ([100.0, 99.6, 99.0], [17.9, 27.4, 36.8]),
    ("standard", "fp32"): ([94.3, 96.4, 96.5], [13.0, 15.1, 12.7]),
    ("fixed", "bf16"): ([100.0, 99.8, 98.9], [17.9, 27.4, 36.8]),
    ("standard", "bf16"): ([93.3, 94.9, 94.2], [5.1, 5.6, 5.8]),
    ("fixed", "fp64"): ([100.0, 99.5, 99.0], [17.9, 27.4, 36.8]),
    ("standard", "fp64"): ([100.0, 100.0, 97.2], [17.9, 27.4, 30.1]),
    ("zerosum", "fp32"): ([97.9, 48.9, 49.3], [17.0, 18.9, 18.9]),
    ("stablemax", "fp32"): ([97.3, 95.6, 97.3], [3200, 5661, 6313]),
    ("stablemax", "fp64"): ([97.4, 96.7, 95.6], [3170, 21252, 2322]),
}
EPS = [1e-8, 1e-12, 1e-16]


def load(grid):
    return [json.load(open(f)) for f in sorted(glob.glob(f"results/{grid}/*.json"))]


def table1(runs):
    g = defaultdict(list)
    for r in runs:
        c = r["config"]
        g[(c["loss"], c["dtype"], c["eps"])].append(r)
    rows = []
    for (loss, dt), (pacc, pm) in PAPER_TABLE1.items():
        row = {"loss": loss, "dtype": dt}
        for i, e in enumerate(EPS):
            rs = g.get((loss, dt, e), [])
            acc = [100 * r["final_test_acc"] for r in rs]
            m = [r["final_margin"] for r in rs]
            row[f"{e:g}"] = {"n": len(rs), "acc_mean": float(np.mean(acc)) if rs else None,
                             "acc_std": float(np.std(acc)) if rs else None,
                             "margin": float(np.mean(m)) if rs else None,
                             "paper_acc": pacc[i], "paper_margin": pm[i]}
        rows.append(row)
    return rows


def curves(runs, keyf, title, path, keys=("margin", "train_loss", "test_acc")):
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.6))
    colors = {}
    for r in runs:
        k = keyf(r["config"])
        if k is None:
            continue
        c = colors.setdefault(k, f"C{len(colors)}")
        for ax, key in zip(axes, keys):
            y = np.array(r["log"][key], dtype=float)
            if key == "train_loss":
                y = np.maximum(y, 1e-12)
            ax.plot(r["log"]["epoch"], y, color=c, lw=0.8, alpha=0.7,
                    label=k if key == keys[0] else None)
    for ax, key in zip(axes, keys):
        ax.set_xlabel("epoch")
        ax.set_title(key)
        if key == "train_loss":
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    axes[0].legend(uniq.values(), uniq.keys(), fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs("results/figures", exist_ok=True)
    summary = {}
    t1 = load("table1")
    if t1:
        summary["table1"] = table1(t1)
        for e in EPS:
            curves([r for r in t1 if r["config"]["eps"] == e and r["config"]["loss"] in ("fixed", "standard")
                    and r["config"]["seed"] in (0, 1)],
                   lambda c: f"{c['loss']} {c['dtype']}", f"a+b mod 31, eps={e:g} (seeds 0-1)",
                   f"results/figures/fig5_eps{e:g}.png")
    sl = load("slingshot")
    if sl:
        summary["slingshot"] = {}
        for task in ("sq", "cube"):
            rs = [r for r in sl if r["config"]["task"] == task]
            curves(rs, lambda c: c["loss"], f"{task} mod 97, MLP, wd=0, eps=1e-16", f"results/figures/fig2_{task}.png")
            for loss in ("fixed", "standard"):
                x = [r for r in rs if r["config"]["loss"] == loss]
                summary["slingshot"][f"{task}-{loss}"] = {
                    "n": len(x),
                    "final_acc": [round(100 * r["final_test_acc"], 1) for r in x],
                    "peak_acc": [round(100 * max(r["log"]["test_acc"]), 1) for r in x]}
        rs = [r for r in load("table1") if r["config"]["eps"] == 1e-8 and r["config"]["dtype"] == "fp32"
              and r["config"]["loss"] in ("fixed", "standard")]
        curves(rs, lambda c: c["loss"], "a+b mod 31, wd=1, eps=1e-8, fp32", "results/figures/fig2_add31.png")
    bm = load("benchmarks")
    if bm:
        summary["benchmarks"] = {}
        for tn in ("add113", "add31", "sq97", "cube97"):
            rs = [r for r in bm if os.path.basename(r.get("name", "")) or True]
            sel = [r for r in bm if _bench_name(r["config"]) == tn]
            curves(sel, lambda c: f"{c['loss']} {c['dtype']}", f"{tn}, eps=1e-12", f"results/figures/fig6_{tn}.png")
            for v in (("fixed", "fp32"), ("standard", "fp32"), ("standard", "fp64")):
                x = [r for r in sel if (r["config"]["loss"], r["config"]["dtype"]) == v]
                summary["benchmarks"][f"{tn}-{v[0]}-{v[1]}"] = {
                    "n": len(x), "final_acc": [round(100 * r["final_test_acc"], 1) for r in x],
                    "final_margin": [round(r["final_margin"], 1) for r in x]}
    ds = load("distill")
    if ds:
        summary["distill"] = {}
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for i, r in enumerate(ds):
            c = r["config"]
            k = f"{c['loss']} {c['dtype']}"
            summary["distill"].setdefault(k, []).append(
                {"seed": c["seed"], "max_kl": r["max_kl"], "final_kl": r["final_kl"], "final_acc": r["final_test_acc"]})
            col = {"standard bf16": "C1", "standard fp32": "C0", "standard fp64": "C3",
                   "fixed bf16": "C2", "fixed fp32": "C4", "fixed fp64": "C5"}[k]
            if c["seed"] < 2:
                axes[0].plot(r["log"]["step"], np.maximum(r["log"]["kl"], 1e-12), color=col, lw=0.8,
                             label=k if c["seed"] == 0 else None)
                axes[1].plot(r["log"]["step"], r["log"]["test_acc"], color=col, lw=0.8)
        axes[0].set_yscale("log"); axes[0].set_title("held-out KL(p_T || q_S) (0 shown as 1e-12)")
        axes[1].set_title("test accuracy"); axes[0].legend(fontsize=7)
        for ax in axes:
            ax.set_xlabel("step")
        fig.tight_layout(); fig.savefig("results/figures/fig7_distill.png", dpi=130); plt.close(fig)
    if os.path.exists("results/cliff.json"):
        summary["cliff"] = json.load(open("results/cliff.json"))
    json.dump(summary, open("results/summary.json", "w"), indent=1)
    print(json.dumps({k: (v if k != "table1" else "...") for k, v in summary.items()}, indent=1)[:4000])


def _bench_name(c):
    if c["task"] == "add":
        return f"add{c['p']}"
    return {"sq": "sq97", "cube": "cube97"}[c["task"]]


if __name__ == "__main__":
    main()
