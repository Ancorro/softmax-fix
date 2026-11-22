# softmax-fix

An independent PyTorch reproduction of **"A Fix for Softmax and Cross-Entropy"** by Jonathan T. Barron,
Dan Gnanapragasam and Michael Tschannen ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642), v3, 2026).
The authors released no code; everything here was written from the paper. It is not affiliated with the authors.

The paper says the standard softmax, log-softmax and cross-entropy have two numerical bugs:

- **Softmax Collapse.** Once the target logit's margin passes a precision cliff (about 5.5 in bf16, 16.6 in fp32,
  36.7 in fp64), the target gradient rounds to exactly 0 while the other gradients stay positive.
  Under Adam this produces "slingshot" loss spikes during grokking.
- **Softmax Cancellation.** In soft-target distillation, the gradient is not 0 when the student logits equal
  the teacher logits, so a student that starts out as a copy of its teacher drifts away.

The fix rewrites these functions in log space with `log1p`, `expm1` and an exact zero at the target or argmax.

Who it is for: anyone checking the paper's claims, or wanting a drop-in PyTorch version of the fixed losses.

Built with: Python 3.12, PyTorch, NumPy, Matplotlib.

## How to run

```
bash setup.sh                     # PyPI only; CPU is enough for the tests
python -m pytest -q               # 18 tests, about 20 s on CPU
python -m experiments.cliff results/cliff.json      # where each loss's target gradient hits 0
python -m experiments.run --loss fixed --dtype fp32 --eps 1e-8 --seed 0    # one grokking run
bash experiments/all_grids.sh     # Table 1, Figure 2, Figure 6 grids (191 runs; GPU)
python -m experiments.distill     # Figure 7 (18 runs)
python -m experiments.analyze     # results/summary.json and results/figures/
```

With uv: `uv sync` installs a CUDA build of torch, then prefix the commands with `uv run`.

## Code

- `softmax_fix/losses.py`: fixed `log_softmax`, `softmax`, `cross_entropy`, `soft_target_cross_entropy`
  (ported from the paper's JAX listings), the standard versions, and the two baselines in Table 1
  (zero-sum gradient projection, StableMax).
- `softmax_fix/grokking.py`: modular-arithmetic grokking with full-batch AdamW.
- `softmax_fix/distill.py`: distillation from an identical teacher.
- `experiments/`: the runners, the sweep grids and the analysis.

## Results

All numbers are from this repo's runs on one RTX 3090 (PyTorch 2.15, CUDA 13.2). Per-run logs are in `results/`, the summary in `results/summary.json`, figures in `results/figures/`.

### Hyperparameters

- **Grokking (Table 1, Figures 2, 5, 6):** a+b mod 31 and mod 113 use a 1-layer, 4-head, width-64 ReLU transformer without LayerNorm (MLP width 256, learned positional embeddings, untied unembedding, embedding init std 1/sqrt(64)). Input tokens `[a, b, =]`, logits read at `=`. Full-batch AdamW, lr 1e-3, betas 0.9/0.98, weight decay 1, 10,000 epochs, 50% train split. Model weights fp32; logits cast to bf16/fp32/fp64 just before the loss. Seeds 0-4 (Table 1, Figure 2), 0-2 (Figure 6).
- **MLP tasks (a^2+b^2 and a^3+b mod 97):** 2-layer ReLU MLP, hidden 512, input one-hot a concatenated with one-hot b, same AdamW settings; weight decay 0 and eps 1e-16 for Figure 2, weight decay 0.2 and eps 1e-12 for Figure 6.
- **Distillation (Figure 7):** teacher is a 2-layer ReLU MLP (hidden 512) trained with fixed CE to 100% test accuracy on a+b mod 53 (AdamW lr 1e-3, weight decay 1). Student starts as a copy of the teacher. 2,000 full-batch Adam steps, lr 2e-3, betas 0.9/0.98, weight decay 0, eps 1e-8, temperature 4. Forward pass and loss run in the chosen dtype (fp32 master weights cast differentiably). Seeds 0-2.
- **Details the paper does not state** (our choices): token encoding and readout, MLP width, embedding init, biases, the train/test split, and the margin, logged as the mean over the training set in fp64.

### 1. The two bugs: reproduced

The PyTorch port gives the paper's exact numbers. For z = [9, -9, -9] the fixed loss is 3.046e-8 with gradient [-3.046e-8, 1.523e-8, 1.523e-8], where standard CE gives loss 0 and target gradient 0. The soft-target gradient matches the paper's fp64 value [-4.596e-8, 4.144e-8, 4.513e-9]. Both checks are tests in `tests/test_losses.py`.

Precision cliff: the margin at which the target gradient becomes exactly 0 (31 classes, `results/cliff.json`).

| Loss | bf16 | fp32 | fp64 |
|---|---|---|---|
| Paper (JAX) | 5.5 | 16.6 | 36.7 |
| JAX-style standard CE, cuda | 5.6 | 15.9 | 36.0 |
| PyTorch `F.cross_entropy`, cuda | 15.9 | 15.9 | 36.0 |
| Fixed CE, cuda | 89.3 | 87.3 | none |
| JAX-style standard CE, cpu | 5.6 | 15.2 | 35.3 |
| PyTorch `F.cross_entropy`, cpu | 5.6 | 13.9 | 34.7 |
| Fixed CE, cpu | 89.3 | 100.6 | none |

The op-by-op (JAX-style) loss hits the cliffs the paper gives. PyTorch's fused CUDA `F.cross_entropy` computes bf16 inputs in fp32, so its bf16 cliff is about 16, not 5.5: on GPU, bf16 PyTorch users hit the fp32 version of the bug. The fixed loss reaches 0 only at margins of 87-100, where the true gradient itself underflows. The "standard" loss in all training runs below is the JAX-style one, to match the paper.

### 2. Table 1 (a+b mod 31, weight decay 1, 5 seeds): margins reproduced, accuracies not

Test accuracy, mean ± std over 5 seeds, with the final mean margin in brackets. Ours / paper.

| Variant | eps 1e-8 | eps 1e-12 | eps 1e-16 |
|---|---|---|---|
| fp32 fixed | 74.1±31.1 (17.0) / 100.0 (17.9) | 69.5±31.8 (26.5) / 99.6 (27.4) | 60.6±32.8 (36.0) / 99.0 (36.8) |
| fp32 standard | 79.5±22.8 (11.1) / 94.3 (13.0) | 83.9±16.6 (14.9) / 96.4 (15.1) | 82.2±20.4 (12.2) / 96.5 (12.7) |
| bf16 fixed | 71.6±34.1 (17.0) / 100.0 (17.9) | 55.7±28.0 (26.5) / 99.8 (27.4) | 67.3±32.5 (36.1) / 98.9 (36.8) |
| bf16 standard | 73.5±29.2 (3.4) / 93.3 (5.1) | 71.7±27.4 (3.7) / 94.9 (5.6) | 70.7±27.3 (4.1) / 94.2 (5.8) |
| fp64 fixed | 76.8±26.9 (17.0) / 100.0 (17.9) | 63.7±30.5 (26.5) / 99.5 (27.4) | 62.2±31.5 (36.0) / 99.0 (36.8) |
| fp64 standard | 76.8±27.0 (17.0) / 100.0 (17.9) | 63.3±30.7 (26.5) / 100.0 (27.4) | 73.4±21.9 (18.3) / 97.2 (30.1) |
| fp32 zerosum | 59.0±24.6 (15.9) / 97.9 (17.0) | 45.9±4.1 (15.2) / 48.9 (18.9) | 47.2±1.6 (16.4) / 49.3 (18.9) |
| fp32 stablemax | 42.5±32.8 (1704.0) / 97.3 (3200) | 55.2±30.4 (1523.5) / 95.6 (5661) | 48.2±33.8 (857.7) / 97.3 (6313) |
| fp64 stablemax | 46.7±33.6 (1688.2) / 97.4 (3170) | 50.1±33.0 (3005.4) / 96.7 (21252) | 48.5±33.5 (4188.0) / 95.6 (2322) |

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

### 3. Slingshot without weight decay (Figure 2 bottom, 5 seeds): reproduced

| Task | Fixed CE final | Standard CE peak → final | Paper |
|---|---|---|---|
| a²+b² mod 97 | 93.4% | 80.7% → 58.6% | fixed 85%; standard 61% → 23% |
| a³+b mod 97 | 76.0% | 56.5% → 35.8% | standard 60% → 21% |

On every seed, standard CE improves, hits the fp32 cliff and loses accuracy, while fixed CE keeps improving. Our drops are smaller than the paper's (about 80% to 59% against 61% to 23%) but have the same shape (`results/figures/fig2_sq.png`, `fig2_cube.png`).

### 4. Four tasks at eps 1e-12 (Figure 6, 3 seeds): reproduced

Final test accuracy per seed (mean final margin).

| Task | Fixed fp32 | Standard fp32 | Standard fp64 |
|---|---|---|---|
| a+b mod 113 (transformer) | 100, 100, 100 (m 25.9) | 100, 100, 100 (m 13.6) | 100, 100, 100 (m 25.9) |
| a+b mod 31 (transformer) | 100, 100, 37 (m 26.6) | 94, 98, 56 (m 16.9) | 100, 100, 37 (m 26.6) |
| a²+b² mod 97 (MLP) | 100, 100, 100 (m 23.0) | 92, 92, 92 (m 15.6) | 100, 100, 100 (m 23.0) |
| a³+b mod 97 (MLP) | 100, 100, 100 (m 22.9) | 81, 83, 80 (m 15.3) | 100, 100, 100 (m 22.9) |

As in the paper, fixed CE in fp32 matches standard CE in fp64 run for run, with the same accuracy and margin. Standard CE in fp32 stops at the cliff (margin about 15) and loses accuracy on the MLP tasks. On a+b mod 113 all three reach 100%, so there the cliff costs nothing.

### 5. Distillation from an identical teacher (Figure 7, 3 seeds): reproduced, smaller effect in bf16

| Loss, precision | Max KL | Final KL | Final test acc |
|---|---|---|---|
| standard bf16 | 5.6e-05 | 3.6e-05 | 100% |
| standard fp32 | 4.9e-05 | 3.3e-06 | 100% |
| standard fp64 | 0.0e+00 | 0.0e+00 | 100% |
| fixed bf16 | 0.0e+00 | 0.0e+00 | 100% |
| fixed fp32 | 0.0e+00 | 0.0e+00 | 100% |
| fixed fp64 | 0.0e+00 | 0.0e+00 | 100% |

Fixed CE keeps KL at exactly 0 and leaves the weights unchanged in every precision. Standard CE in fp32 shows the paper's early KL spike and floor (ours about 3e-6, paper about 1e-6). In bf16 the student drifts (KL about 4e-5), but its test accuracy stays at 100%, where the paper's degraded. In fp64 the student does not move, as in the paper.

### Summary

These reproduce: the two bugs, the precision cliffs, the margin equilibrium at log(1/eps), the damage from slingshot spikes without weight decay, fp32 fixed CE matching fp64 standard CE on four tasks, and the distillation drift. The paper's Table 1 accuracies (at least 99% for fixed CE across 5 seeds) do not: with our choices for the architecture details the paper leaves out, 2-3 of 5 splits are still grokking at 10,000 epochs under every loss.


## Sources and attribution

- Paper: Jonathan T. Barron, Dan Gnanapragasam, and Michael Tschannen, "A Fix for Softmax and Cross-Entropy",
  [arXiv:2610.31642](https://arxiv.org/abs/2610.31642) (v3, 2026).
- Libraries: PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), Matplotlib (PSF-based), pytest (MIT).

## Plans

See [ROADMAP.md](ROADMAP.md).

## Repo rules

This repo can be made public at any time, history included.

- No secrets: keys go in `.env` (untracked); `.env.example` lists the names only.
- No private information: cluster paths, run logs, costs and personal notes go in `private/`, which is untracked and backed up outside git.
- Keep the real history: no squashing or force-pushing published commits.
