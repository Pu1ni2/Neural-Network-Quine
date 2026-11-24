---
title: "Vanilla Neural Network Quine: Results"
---

Replication of the vanilla quine from Chang & Lipson, *Neural Network Quine* (arXiv:1803.05859), plus follow-up experiments.

**TL;DR**

- The paper's reported numbers and trends reproduced closely (Adamax best, RMSprop explodes, regeneration loss $\approx 1$).
- Every paper-style solution seems to be trivial: its loss equals the loss of predicting 0 for every weight, 
and predictions are uncorrelated with the weights. 
The loss drops because the weights shrink, not because the network reproduces itself.
- The paper's self-replicating quotient rewards that, so it can't detect the problem.
- Best non-trivial result so far: **LeCun init + Adamax**, 9% better than predicting 0, correlation 0.29.

**How to run**

```fish
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # from repo root
cd vanilla
../.venv/bin/python train.py   # paper experiments -> results/*.json
../.venv/bin/python plot.py    # figures -> results/*.png
```

See [Reproducing](#reproducing) for the extra experiments and options.

# Setup

| | |
|---|---|
| Network | one-hot coordinate $\to$ fixed random projection $\to$ SELU $\to$ 100 $\to$ SELU $\to$ 100 $\to$ SELU $\to$ 1 (linear output), no biases |
| Trainable params | $100 \times 100 + 100 \times 100 + 100 \times 1 = 20{,}100$ (matches paper) |
| Loss | $L_{SR} = \sum_c \left(f_\theta(c) - \theta_c\right)^2$, targets $\theta$ frozen for each epoch |
| Training | minibatches of 10 coordinates; one epoch = all 20,100 coordinates |
| Default init | PyTorch He-uniform ($\sigma \approx 0.058$), projection $\sigma = 0.1$. Gives starting loss 124.7 (paper: 90.16) |
| Seed | 0 for all runs |

**Metrics used below**

| Metric | Meaning | Trivial baseline |
|---|---|---|
| loss | $L_{SR}$, as in the paper | --- |
| relative loss | $\lVert f_\theta - \theta \rVert^2 / \lVert \theta \rVert^2$ | **1.0** = no better than predicting 0 |
| corr | Pearson correlation between predictions $f_\theta(c)$ and weights $\theta_c$ | **0** |
| $Q$ | paper's self-replicating quotient, $-\ln(L_{SR} / 20{,}100)$ | 5.14 for an untrained network |
| rms margin | $\sqrt{L_{SR} / 20{,}100}$; the paper's "average weight prediction margin" | --- |

# 1. Paper replication

## Gradient-based optimizers, 30 epochs (paper Fig. 4)

| optimizer | final loss | best loss | corr | paper |
|---|---|---|---|---|
| **Adamax** | **28.49** | 27.63 (ep 29) | +0.02 | best $\checkmark$ |
| SGD + momentum | 44.87 | 44.87 | +0.23 | |
| Adam | 51.17 | 46.08 (ep 10) | +0.00 | |
| SGD | 65.27 | 64.98 | +0.19 | |
| Adagrad | 71.64 | 64.43 (ep 6) | +0.37 | loss increases $\checkmark$ |
| RMSprop | 720.83 | --- | +0.00 | explodes $\checkmark$ |

![Gradient-based optimizers](results/fig4_optimizers.png)

## Comparison with the paper

| | Paper | Ours | Match? |
|---|---|---|---|
| Best optimizer | Adamax | Adamax | $\checkmark$ |
| RMSprop | explodes | explodes | $\checkmark$ |
| Adagrad | loss increases | increases after epoch 6 | $\checkmark$ |
| Adamax, 100 epochs | $90.16 \to 32.10$ ($\approx \frac{1}{3}$) | $124.7 \to 27.0$ ($\approx \frac{1}{5}$) | $\checkmark$ roughly |
| Regeneration ($T=1$, 10 gen.) | loss 0.86, rms margin 0.0065 | loss 1.28, rms margin 0.0080 | $\checkmark$ |
| Hill-climbing | slow, works | slow, small gain then drifts up | partly |
| Hill-climbing from SGD solution | improves significantly | no gain ($65.3 \to 67.3$) | $\times$ |
| Regeneration, $T=0$ | collapses to zero quine | diverges to NaN | $\times$ |
| Weight scale after regeneration | "in line with a normal network" | shrinks $\approx 8\times$ | $\times$ |

The regeneration numbers are from the CPU rerun. An earlier GPU run of the same config gave loss 0.81, and the $\beta = 0.001$ variant gives 0.76.

## Adamax, 100 epochs

![Adamax, 100 epochs](results/adamax_long.png)

## Hill-climbing (paper Fig. 5)

Perturbation $\sigma = 3 \times 10^{-5}$. The paper doesn't give a value; larger $\sigma$ makes the loss rise.

| run | start | best | final |
|---|---|---|---|
| from init, 1000 epochs | 124.72 | 72.83 (ep 130) | 87.75 |
| from SGD (30 ep), 100 epochs | 65.27 | 65.18 | 67.34 |
| from Adamax (30 ep), 100 epochs | 28.49 | 27.94 | 29.37 |

![Hill-climbing](results/fig5_hill_climbing.png)

## Regeneration (paper Figs. 6, 7)

| run | final loss | mean $\lvert w \rvert$ | notes |
|---|---|---|---|
| $T = 1$ (Adamax) | 1.28 | 0.0064 (init 0.051) | weights shrink $\approx 8\times$ |
| $T = 0$ | NaN | --- | blows up by generation 7 |

![Regeneration loss](results/fig6_regeneration.png)

![Regeneration weight magnitude](results/fig6_regeneration_weights.png)

Weights vs. predictions after regeneration. The predictions are flat: the network outputs $\approx 0$ everywhere.

![Weights vs. predictions after regeneration](results/fig7_regen_weights.png)

# 2. Triviality check

Compare each solution's loss to the loss of predicting 0 for every weight ($= \lVert \theta \rVert^2$).

| run | $L_{SR}$ | $L$ if predicting 0 | corr | pred $\sigma$ | weight $\sigma$ |
|---|---|---|---|---|---|
| Adamax, 30 ep | 28.49 | 27.90 | +0.02 | 0.0062 | 0.0371 |
| Adamax, 100 ep | 26.09 | 26.42 | +0.07 | 0.0034 | 0.0361 |
| SGD, 30 ep | 65.27 | 67.38 | +0.19 | 0.0097 | 0.0579 |
| Regeneration $T=1$ | 0.81 | 0.81 | -0.08 | 0.00007 | 0.0063 |

Numbers from the GPU run; the CPU reruns differ slightly but show the same pattern.

**Conclusion:** the loss always matches the predict-0 baseline. The network can't line its outputs up with its weights, so it minimizes the loss by outputting $\approx 0$ and shrinking its own weights. Regeneration copies those flat outputs back into the weights, which shrinks them further.

# 3. Self-replicating quotient

The paper doesn't spell out its formula. $Q = -\ln(L_{SR} / n)$ reproduces both reported values exactly:

| paper loss | $-\ln(L_{SR}/20{,}100)$ | paper $Q$ |
|---|---|---|
| 32.10 | 6.440 | 6.44 |
| 0.86 | 10.059 | 10.06 |

This follows from the paper's assumption: an output uniform on $[-0.5, 0.5]$ lands in a window of width $\varepsilon = \text{MSE}$ with probability $\varepsilon$. The paper's margins (0.067, 0.040, 0.0065) are $\sqrt{\text{MSE}}$, i.e. RMS, not mean absolute error.

| run | $Q$ | $Q_0$ (predicting 0) | $Q - Q_0$ | corr |
|---|---|---|---|---|
| untrained network (20 seeds) | $5.14 \pm 0.09$ | --- | --- | --- |
| regen $T=1$, $\beta=0.001$ | **10.18** | 10.18 | +0.00 | +0.06 |
| regen $T=1$ | 9.66 | 9.67 | -0.01 | -0.06 |
| Adamax, 100 ep | 6.61 | 6.60 | +0.01 | +0.07 |
| Adagrad, 30 ep | 5.64 | 5.52 | **+0.12** | **+0.37** |
| LeCun init, Adamax 100 ep (Section 5) | 5.27 | 5.18 | +0.09 | **+0.29** |

**Conclusion:** $Q$ tracks $Q_0$ to within $\approx 0.1$ in every run. Shrinking the weights raises $Q$ without any self-copying. $Q - Q_0 = -\ln(\text{relative loss})$, so it adds nothing beyond the relative loss. The runs that actually copy themselves best get some of the *lowest* $Q$.

# 4. KL term ($\beta$ sweep)

$$L = L_{SR} + \beta \cdot \mathrm{KL}\left(\mathcal{N}(\mu_f, \sigma_f^2) \,\Vert\, \mathcal{N}(\mu_\theta, \sigma_\theta^2)\right)$$

Predictions in each minibatch must match the spread of the weights, so they can't sit at $\approx 0$.

## Adamax, 100 epochs

| $\beta$ | relative loss | corr | pred $\sigma$ | weight $\sigma$ |
|---|---|---|---|---|
| 0 | 0.986 | +0.07 | 0.003 | 0.037 |
| **0.001** | **0.973** | +0.15 | 0.011 | 0.055 |
| 0.01 | 1.011 | +0.17 | 0.030 | 0.080 |
| 0.1 | 1.160 | **+0.18** | 0.064 | 0.103 |
| 1 | 1.616 | +0.06 | 0.064 | 0.075 |
| 10 | 1.925 | +0.01 | 0.071 | 0.073 |

## Regeneration, $T = 1$

| $\beta$ | final loss | relative loss | corr |
|---|---|---|---|
| 0 | 1.28 | 1.012 | -0.06 |
| 0.001 | 0.76 | 0.999 | +0.06 |
| 0.01 | 6.21 | 1.006 | +0.08 |
| 0.1 | 22.38 | 1.065 | -0.05 |
| 1 | 99.09 | 2.920 | -0.26 |
| 10 | 20.85 | 1.095 | -0.07 |

![Relative loss and correlation for each beta](results/beta_sweep.png)

**Conclusion:** the KL term stops the collapse (predictions spread out, weights stay normal-sized), and small $\beta$ roughly triples correlation. But no setting gets clearly below predicting 0. With large $\beta$, the network outputs noise of the right size, which doubles the error. Regeneration gains nothing.

# 5. Init and projection scale

SELU is only self-normalizing with LeCun-normal init ($\sigma = 1/\sqrt{100} = 0.1$) and unit-variance input. With the default setup, activations shrink layer by layer.

| init | proj $\sigma$ | activation $\sigma$ per layer | starting loss |
|---|---|---|---|
| he_uniform (default) | 0.1 | $0.135 \to 0.108 \to 0.088$ | 124.7 |
| he_uniform | 1 | $1.0 \to 0.648 \to 0.452$ | 1,580 |
| lecun | 0.1 | $0.135 \to 0.181 \to 0.243$ | 1,560 |
| lecun | 1 | $1.0 \to 0.996 \to 1.011$ (self-normalizing) | 23,957 |

## Adamax, 100 epochs ($\beta = 0$)

| init | proj $\sigma$ | relative loss | corr | weight $\sigma$ | $Q$ |
|---|---|---|---|---|---|
| he_uniform | 0.1 | 0.986 | +0.07 | 0.037 | 6.61 |
| he_uniform | 1 | 1.042 | -0.01 | 0.019 | 7.90 |
| **lecun** | **0.1** | **0.913** | **+0.29** | **0.075** | 5.27 |
| lecun | 1 | 1.008 | +0.00 | 0.018 | 7.98 |

With $\beta = 0.001$ the LeCun / 0.1 run is almost identical (relative loss 0.914, corr +0.28).

LeCun / 0.1 over training:

| epoch | 0 | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|
| relative loss | 7.711 | 0.985 | 0.948 | 0.917 | 0.916 | 0.913 |
| corr | -0.00 | +0.10 | +0.21 | +0.28 | +0.28 | +0.29 |
| weight $\sigma$ | 0.100 | 0.068 | 0.064 | 0.067 | 0.071 | 0.075 |

## Regeneration, $T = 1$ ($\beta = 0$)

| init | proj $\sigma$ | final loss | relative loss | corr |
|---|---|---|---|---|
| he_uniform | 0.1 | 1.28 | 1.012 | -0.06 |
| he_uniform | 1 | 44.07 | 3.022 | -0.14 |
| lecun | 0.1 | 24.10 | 1.113 | +0.02 |
| lecun | 1 | NaN | --- | blows up by gen. 5 |

**Conclusion:** full self-normalization (projection $\sigma = 1$) hurts. Outputs start $\approx 1$ while weights are $\approx 0.1$, and the optimizer crushes both. **LeCun init with projection $\sigma = 0.1$** is the best quine so far: 9% better than predicting 0, correlation 0.29 (plateaus after epoch 60), and the weights don't collapse. Regeneration is only stable when outputs are already tiny, so it doesn't benefit.

# Reproducing

```fish
cd vanilla
../.venv/bin/python train.py                        # all paper experiments (~12 min on GPU)
../.venv/bin/python train.py adamax regen --beta 0.001 --device cpu --save-weights
../.venv/bin/python train.py adamax regen --init lecun --proj-std 0.1 --device cpu --save-weights
../.venv/bin/python plot.py                         # figures -> results/*.png
../.venv/bin/python quotient.py                     # Q table for all saved checkpoints
```

| option | default | |
|---|---|---|
| `--beta` | 0 | KL weight; output files get a `_beta<value>` suffix |
| `--init` | he_uniform | `he_uniform`, `he`, `lecun` |
| `--proj-std` | 0.1 | non-default init/proj adds a `_<init>_proj<value>` suffix |
| `--save-weights` | off | also save `.pt` checkpoints |
| `--device` | cuda | **CPU is faster** for this model (0.63 s vs $\approx 1$ s per epoch); run configs as parallel processes |
| `--threads` | 1 | CPU threads per process |

Logs for each run are in `logs/`. The original GPU run's log is `results.log`.
