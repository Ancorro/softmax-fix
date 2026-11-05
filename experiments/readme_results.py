"""Write the README Results section from results/summary.json (replaces RESULTS_PLACEHOLDER)."""
import json


def mean(x):
    return sum(x) / len(x)


def main():
    s = json.load(open("results/summary.json"))
    L = []
    L.append("All numbers are from this repo's runs on one RTX 3090 (PyTorch 2.15, CUDA 13.2). Per-run logs are in "
             "`results/`, the summary in `results/summary.json`, figures in `results/figures/`.\n")
    L.append("### Hyperparameters\n")
    L.append("- **Grokking (Table 1, Figures 2, 5, 6):** a+b mod 31 and mod 113 use a 1-layer, 4-head, width-64 ReLU "
             "transformer without LayerNorm (MLP width 256, learned positional embeddings, untied unembedding, "
             "embedding init std 1/sqrt(64)). Input tokens `[a, b, =]`, logits read at `=`. Full-batch AdamW, "
             "lr 1e-3, betas 0.9/0.98, weight decay 1, 10,000 epochs, 50% train split. Model weights fp32; logits "
             "cast to bf16/fp32/fp64 just before the loss. Seeds 0-4 (Table 1, Figure 2), 0-2 (Figure 6).")
    L.append("- **MLP tasks (a^2+b^2 and a^3+b mod 97):** 2-layer ReLU MLP, hidden 512, input one-hot a concatenated "
             "with one-hot b, same AdamW settings; weight decay 0 and eps 1e-16 for Figure 2, weight decay 0.2 and "
             "eps 1e-12 for Figure 6.")
    L.append("- **Distillation (Figure 7):** teacher is a 2-layer ReLU MLP (hidden 512) trained with fixed CE to 100% "
             "test accuracy on a+b mod 53 (AdamW lr 1e-3, weight decay 1). Student starts as a copy of the teacher. "
             "2,000 full-batch Adam steps, lr 2e-3, betas 0.9/0.98, weight decay 0, eps 1e-8, temperature 4. Forward "
             "pass and loss run in the chosen dtype (fp32 master weights cast differentiably). Seeds 0-2.")
    L.append("- **Details the paper does not state** (our choices): token encoding and readout, MLP width, embedding "
             "init, biases, the train/test split, and the margin, logged as the mean over the training set in fp64.\n")

    L.append("### 1. The two bugs: reproduced\n")
    L.append("The PyTorch port gives the paper's exact numbers. For z = [9, -9, -9] the fixed loss is 3.046e-8 with "
             "gradient [-3.046e-8, 1.523e-8, 1.523e-8], where standard CE gives loss 0 and target gradient 0. The "
             "soft-target gradient matches the paper's fp64 value [-4.596e-8, 4.144e-8, 4.513e-9]. Both checks are "
             "tests in `tests/test_losses.py`.\n")
    L.append("Precision cliff: the margin at which the target gradient becomes exactly 0 (31 classes, "
             "`results/cliff.json`).\n")
    L.append("| Loss | bf16 | fp32 | fp64 |\n|---|---|---|---|")
    L.append("| Paper (JAX) | 5.5 | 16.6 | 36.7 |")
    c = {(r["device"], r["dtype"], r["loss"]): r["cliff_margin"] for r in s["cliff"]}
    f = lambda v: "none" if v is None else f"{v:.1f}"
    for dev in ["cuda", "cpu"]:
        for loss, name in [("standard", "JAX-style standard CE"), ("torch", "PyTorch `F.cross_entropy`"),
                           ("fixed", "Fixed CE")]:
            L.append(f"| {name}, {dev} | {f(c[(dev, 'bfloat16', loss)])} | {f(c[(dev, 'float32', loss)])} | "
                     f"{f(c[(dev, 'float64', loss)])} |")
    L.append("\nThe op-by-op (JAX-style) loss hits the cliffs the paper gives. PyTorch's fused CUDA `F.cross_entropy` "
             "computes bf16 inputs in fp32, so its bf16 cliff is about 16, not 5.5: on GPU, bf16 PyTorch users hit "
             "the fp32 version of the bug. The fixed loss reaches 0 only at margins of 87-100, where the true "
             "gradient itself underflows. The \"standard\" loss in all training runs below is the JAX-style one, to "
             "match the paper.\n")

    L.append("### 2. Table 1 (a+b mod 31, weight decay 1, 5 seeds): margins reproduced, accuracies not\n")
    L.append("Test accuracy, mean ± std over 5 seeds, with the final mean margin in brackets. Ours / paper.\n")
    L.append("| Variant | eps 1e-8 | eps 1e-12 | eps 1e-16 |\n|---|---|---|---|")
    for r in s["table1"]:
        cells = [f"{r[e]['acc_mean']:.1f}±{r[e]['acc_std']:.1f} ({r[e]['margin']:.1f}) / {r[e]['paper_acc']} "
                 f"({r[e]['paper_margin']})" for e in ["1e-08", "1e-12", "1e-16"]]
        L.append(f"| {r['dtype']} {r['loss']} | " + " | ".join(cells) + " |")
    L.append("""
- **Margins reproduce.** Fixed CE settles at 17.0 / 26.5 / 36.0 in every precision (paper 17.9 / 27.4 / 36.8;
  theory log(1/eps) = 18.4 / 27.6 / 36.8). Standard CE stalls below its precision's cliff: about 3.4-4.1 in bf16
  (paper 5.1-5.8) and 11-15 in fp32 (paper 12.7-15.1). In fp64 it matches the fixed loss until eps = 1e-16, where it
  stops at 18.3 (paper 30.1). StableMax margins run into the thousands, as in the paper.
- **Accuracies do not reproduce.** Seeds 2 and 4, and seed 3 at small eps, do not grok within 10,000 epochs under
  any loss, including fp64, which has no cliff at these margins. So the gap comes from our architecture or split,
  which the paper does not fully specify, not from the loss. On seeds 0 and 1, fixed CE reaches 100% in every
  precision, standard fp32 reaches 94-100%, and standard bf16 88-100%: the same ordering as the paper.
- On the slow seeds, standard fp32 often scores higher than fixed fp32 at 10,000 epochs (seed 4 at eps 1e-12: 74%
  vs 26%). Here the slingshot spikes seem to speed up grokking, the opposite of the paper's finding with weight
  decay 1.
- Zero-sum projection falls to 46-47% at eps <= 1e-12, as in the paper (48.9 / 49.3). StableMax does worse than in
  the paper (42-55% vs 96-97%).
""")
    sl = s["slingshot"]
    L.append("### 3. Slingshot without weight decay (Figure 2 bottom, 5 seeds): reproduced\n")
    L.append("| Task | Fixed CE final | Standard CE peak → final | Paper |\n|---|---|---|---|")
    L.append(f"| a²+b² mod 97 | {mean(sl['sq-fixed']['final_acc']):.1f}% | {mean(sl['sq-standard']['peak_acc']):.1f}% → "
             f"{mean(sl['sq-standard']['final_acc']):.1f}% | fixed 85%; standard 61% → 23% |")
    L.append(f"| a³+b mod 97 | {mean(sl['cube-fixed']['final_acc']):.1f}% | {mean(sl['cube-standard']['peak_acc']):.1f}% → "
             f"{mean(sl['cube-standard']['final_acc']):.1f}% | standard 60% → 21% |")
    L.append("\nOn every seed, standard CE improves, hits the fp32 cliff and loses accuracy, while fixed CE keeps "
             "improving. Our drops are smaller than the paper's (about 80% to 59% against 61% to 23%) but have the "
             "same shape (`results/figures/fig2_sq.png`, `fig2_cube.png`).\n")
    b = s["benchmarks"]
    L.append("### 4. Four tasks at eps 1e-12 (Figure 6, 3 seeds): reproduced\n")
    L.append("Final test accuracy per seed (mean final margin).\n")
    L.append("| Task | Fixed fp32 | Standard fp32 | Standard fp64 |\n|---|---|---|---|")
    for t, n in [("add113", "a+b mod 113 (transformer)"), ("add31", "a+b mod 31 (transformer)"),
                 ("sq97", "a²+b² mod 97 (MLP)"), ("cube97", "a³+b mod 97 (MLP)")]:
        g = lambda v: ", ".join(f"{a:.0f}" for a in b[f"{t}-{v}"]["final_acc"]) + \
            f" (m {mean(b[f'{t}-{v}']['final_margin']):.1f})"
        L.append(f"| {n} | {g('fixed-fp32')} | {g('standard-fp32')} | {g('standard-fp64')} |")
    L.append("\nAs in the paper, fixed CE in fp32 matches standard CE in fp64 run for run, with the same accuracy and "
             "margin. Standard CE in fp32 stops at the cliff (margin about 15) and loses accuracy on the MLP tasks. "
             "On a+b mod 113 all three reach 100%, so there the cliff costs nothing.\n")
    d = s["distill"]
    L.append("### 5. Distillation from an identical teacher (Figure 7, 3 seeds): reproduced, smaller effect in bf16\n")
    L.append("| Loss, precision | Max KL | Final KL | Final test acc |\n|---|---|---|---|")
    for k in ["standard bf16", "standard fp32", "standard fp64", "fixed bf16", "fixed fp32", "fixed fp64"]:
        v = d[k]
        L.append(f"| {k} | {mean([x['max_kl'] for x in v]):.1e} | {mean([x['final_kl'] for x in v]):.1e} | "
                 f"{100 * mean([x['final_acc'] for x in v]):.0f}% |")
    L.append("\nFixed CE keeps KL at exactly 0 and leaves the weights unchanged in every precision. Standard CE in fp32 "
             "shows the paper's early KL spike and floor (ours about 3e-6, paper about 1e-6). In bf16 the student "
             "drifts (KL about 4e-5), but its test accuracy stays at 100%, where the paper's degraded. In fp64 the "
             "student does not move, as in the paper.\n")
    L.append("### Summary\n")
    L.append("These reproduce: the two bugs, the precision cliffs, the margin equilibrium at log(1/eps), the damage "
             "from slingshot spikes without weight decay, fp32 fixed CE matching fp64 standard CE on four tasks, and "
             "the distillation drift. The paper's Table 1 accuracies (at least 99% for fixed CE across 5 seeds) do "
             "not: with our choices for the architecture details the paper leaves out, 2-3 of 5 splits are still "
             "grokking at 10,000 epochs under every loss.\n")
    r = open("README.md", encoding="utf-8").read().replace("RESULTS_PLACEHOLDER", "\n".join(L))
    open("README.md", "w", encoding="utf-8", newline="\n").write(r)


if __name__ == "__main__":
    main()
