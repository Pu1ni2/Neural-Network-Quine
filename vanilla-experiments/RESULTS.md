---
title: "Vanilla Quine Experiments: Results"
---

Follow-ups to `../vanilla/RESULTS.md`.

# Single-layer quine: frozen vs. relative loss

## Setup

- **Network**: one-hot coordinate $\to$ fixed random projection $P$ ($n \times n$, std $\alpha$) $\to$ SELU $\to$ linear readout $w \in \mathbb{R}^n$, no biases.
- **Output**: $f(c) = w \cdot \mathrm{SELU}(P_c)$, i.e. $f = S w$ with $S = \mathrm{SELU}(P)$ fixed.
- **Quine condition**: $S w = w$, so $w$ is an eigenvector of $S$ with eigenvalue 1.
- **Exact $\alpha$**: smallest $\alpha \in [0.01, 2]$ with $\det(S(\alpha) - I) = 0$, computed for the model's own projection (`--exact-alpha`). At this $\alpha$ an exact non-trivial quine exists at any scale.
- **Control**: $\alpha = 0.1$ (paper's projection std). Generically no exact quine. The best possible relative loss is $\sigma_{\min}(S - I)^2$.
- **Optimizer**: Adamax, minibatches of 10, 201,000 steps (paper's 100 epochs $\times$ 2,010 steps). Seed 0.

**Losses**

- **frozen**: the paper's $\sum_c (f(c) - \theta_c)^2$, with $\theta$ copied at the start of each epoch and treated as a constant (no gradient through the target).
- **relative**: $\lVert f - w \rVert^2 / \lVert w \rVert^2$, with gradients through both the target $w$ and the norm (`--loss relative`).

For $f = S w$, the frozen update direction is $S^\top (S - I) w$. That matrix isn't symmetric positive semi-definite, so the update isn't descent on any single objective and can amplify some directions. The true gradient of the relative loss is built from $(S - I)^\top (S - I)$, which is positive semi-definite.

**Columns**

- **rel. loss**: final $\lVert f - w \rVert^2 / \lVert w \rVert^2$ (last epoch).
- **best**: best possible relative loss, $\sigma_{\min}(S - I)^2$. It is $\sim 10^{-17}$ in float64 at the exact $\alpha$, shown as 0.
- **cos**: $\lvert\cos(w, v)\rvert$, with $v$ the corresponding singular vector (the exact quine when $\alpha$ is exact).
- **corr**: Pearson correlation between outputs and weights.
- **mean $\lvert w \rvert$**: at the end of training. All runs start at 0.115 ($n = 10$), 0.117 ($n = 30$) and 0.047 ($n = 100$).

## Results

**Exact $\alpha$**: 0.3732 ($n = 10$), 0.2513 ($n = 30$), 0.1661 ($n = 100$).

| $n$ | loss | rel. loss | best | cos | corr | mean $\lvert w \rvert$ |
|--:|:--|--:|--:|--:|--:|--:|
| 10 | frozen | 3.6e-4 | 0 | 0.99997 | +0.9999 | 0.053 |
| 10 | relative | **8.3e-9** | 0 | **1.000000** | +1.0000 | 0.125 |
| 30 | frozen | 0.202 | 0 | 0.625 | +0.896 | 9.82 |
| 30 | relative | **9.8e-7** | 0 | **1.000000** | +1.0000 | 0.136 |
| 100 | frozen | 0.0378 | 0 | 0.529 | +0.982 | 3.46 |
| 100 | relative | **1.3e-5** | 0 | **0.999998** | +1.0000 | 0.155 |

**Control, $\alpha = 0.1$**

| $n$ | loss | rel. loss | best | cos | corr | mean $\lvert w \rvert$ |
|--:|:--|--:|--:|--:|--:|--:|
| 10 | frozen | 0.672 | 0.307 | 0.575 | +0.597 | 23.2 |
| 10 | relative | **0.307** | 0.307 | **1.000000** | +0.906 | 0.117 |
| 30 | frozen | 0.305 | 0.0502 | 0.272 | +0.884 | 29.8 |
| 30 | relative | **0.0502** | 0.0502 | **0.999999** | +0.983 | 0.160 |
| 100 | frozen | 0.103 | 3.2e-4 | 0.029 | +0.950 | 5.55 |
| 100 | relative | **3.4e-4** | 3.2e-4 | **0.99999** | +0.9998 | 0.140 |

With Adamax's fixed step, relative loss fluctuates near the optimum, e.g. between $2.5 \times 10^{-11}$ and $10^{-6}$ for $n = 30$, exact $\alpha$.

**Conclusions**

- **Relative loss reaches the optimum in every case.** At the exact $\alpha$ it finds the exact non-trivial quine ($\cos \approx 1$ to 6+ digits). At $\alpha = 0.1$ it hits the theoretical floor $\sigma_{\min}(S - I)^2$.
- **Frozen loss only works at $n = 10$ with the exact $\alpha$**, and only to about 3 significant digits. Everywhere else the weights grow without limit (mean $\lvert w \rvert$ up to $250\times$ its initial value). Relative loss stalls well above the optimum: 0.04–0.2 where 0 is reachable, and 2–300$\times$ the floor at $\alpha = 0.1$. It never collapses to zero here. The single-layer failure mode is growth.
- **Weights stay normal-sized under the relative loss.** The slow drift (0.12 $\to$ 0.14–0.16) is the usual norm growth of a scale-invariant loss: the gradient is perpendicular to $w$, so each discrete step lengthens it slightly.
- **Larger $n$ makes approximate quines easy even without tuning $\alpha$**: the best possible relative loss at $\alpha = 0.1$ drops from 0.31 ($n = 10$) to $3 \times 10^{-4}$ ($n = 100$).

## Reproducing

```fish
cd vanilla-experiments
# n = 10, 30, 100: --adamax-epochs 201000, 67000, 20100
# (201k steps each). Example for n = 30:

# frozen loss, exact alpha
../.venv/bin/python train.py adamax --layers 1 \
    --proj-dim 30 --exact-alpha --adamax-epochs 67000 \
    --opt-log-every 500 --device cpu --save-weights

# relative loss, alpha = 0.1
../.venv/bin/python train.py adamax --layers 1 \
    --proj-dim 30 --adamax-epochs 67000 --loss relative \
    --opt-log-every 500 --device cpu --save-weights
```

Results are in `results/adamax_long*_L1_d<n>.{json,pt}` (`_relative` suffix for the relative loss), logs in `logs/L1_d<n>_{exact,control}[_relative].log`.
