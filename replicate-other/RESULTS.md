# Replicating Another Network: Results

Can a network learn to output the weights of a *different* network? Network A uses the paper's quine design, but instead of predicting its own weights it predicts the 19,885 parameters of network B, a small MNIST classifier that is trained first and then frozen. B never changes, so A has a fixed target. Comparing this with a quine copying itself shows how much of the quine's difficulty comes from copying *itself*.

This is a first step toward what the paper calls universal replication: "a neural network that can replicate other neural networks".

**TL;DR**

- **The paper's method:** copying a fixed network is only slightly easier than copying yourself. The relative error is 0.82 for A copying B, 0.85 for A copying a frozen snapshot of its own start, and 0.87 for the quine. All of these stay close to 1, which means "not much better than predicting 0".
- **The relative loss** from `../vanilla-experiments` gets the quine to **0.37**, far better than any fixed copy. A quine can change its own weights to make them easier to predict, and the paper's method (freezing the target every epoch) throws that advantage away.
- **A's copies of B don't work as classifiers.** B rebuilt from A's predictions gets 19–27% accuracy (the original gets 94.3%, an all-zero B 9.8%). B handles random noise well, but A's errors aren't random: A predicts values that are too close to 0.
- **More weights didn't help.** Width 200 (80,200 weights) copied worse than width 100 (20,100) with the same learning rate and 100 epochs.
- **Initialization matters for the vanilla result.** With the paper's He initialization, the paper-style quine is weakly non-trivial (correlation 0.35). That's unlike the correlation of about 0 in `../vanilla/`, which used PyTorch's default initialization.

**How to run** (from the repo root)

```
.venv\Scripts\python replicate-other\experiment.py            # all 3 seeds, all setups (about 6 min per seed on CPU)
.venv\Scripts\python replicate-other\experiment.py --seed 1   # one seed, so seeds can run in parallel
.venv\Scripts\python replicate-other\experiment.py --quick    # 2 epochs, just checks that everything runs
.venv\Scripts\python replicate-other\plots.py                 # table.md and figures/
```

On macOS or Linux, use `.venv/bin/python` and `/` instead. MNIST is downloaded into `replicate-other/data/` on the first run.

# Setup

| | |
|---|---|
| B | 784 → 25 → 10, ReLU, with biases: 19,885 parameters. Adam (lr 0.001), batch 64, 3 epochs. Test accuracy 94.3% ± 0.2% |
| A | The paper's quine design: a fixed random table (std 0.1) gives each position a row of 100 numbers, then two 100 × 100 SELU layers and one linear output, no biases, He initialization. 20,100 weights |
| Training | Adamax (lr 0.002), batches of 10 positions, sum of squared errors, 100 epochs |
| Seeds | 0, 1, 2 (a new B, table and starting weights each time). Numbers are mean ± std over seeds |

**Setups**

| Name | What it learns to output |
|---|---|
| A copies B (width 50 / 100 / 200) | B's 19,885 parameters (fixed) |
| (a) quine, paper loss | Its own weights, re-frozen at the start of every epoch, as in the paper |
| (b) A copies its frozen start | A snapshot of its own starting weights (fixed). It starts from the same network as (a) and (c) |
| (c) quine, relative loss | Its own weights, with the error divided by the size of the weights and the gradient flowing through both (from `../vanilla-experiments`) |

**Measures**

- **copy error:** the sum of (prediction − real value)².
- **relative error:** the copy error divided by the sum of the real values². 1.0 means no better than predicting 0.
- **correlation:** the correlation between predictions and real values. 0 means no relation.
- **rebuilt accuracy:** load A's predictions into a fresh B and test it on MNIST.

# Results

| Setup | Weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean \|w\| (start → end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 249.9 ± 4.5 | 0.899 ± 0.004 | 0.315 ± 0.009 | 18.7% ± 4.7% | 0.087 → 0.087 |
| A copies B (width 100) | 20,100 | 228.4 ± 8.1 | **0.821 ± 0.011** | **0.421 ± 0.012** | **27.1% ± 5.1%** | 0.087 → 0.087 |
| A copies B (width 200) | 80,200 | 249.1 ± 19.1 | 0.895 ± 0.049 | 0.321 ± 0.076 | 22.3% ± 1.5% | 0.087 → 0.087 |
| (b) A copies its frozen start | 20,100 | 341.5 ± 7.1 | 0.847 ± 0.018 | 0.392 ± 0.024 | — | 0.113 → 0.113 |
| (a) quine, paper loss | 20,100 | 180.6 ± 9.1 | 0.874 ± 0.023 | 0.350 ± 0.035 | — | 0.113 → 0.070 |
| (c) quine, relative loss | 20,100 | 2078.2 ± 78.5 | **0.366 ± 0.012** | **0.799 ± 0.007** | — | 0.113 → 0.449 |

The original B gets 94.3% ± 0.2% and the all-zero B gets 9.8%. Copy error can't be compared between rows because the targets have different sizes. For example, (c)'s weights grew 4× during training, so its copy error is large even though its relative error is the best.

![Relative error during training](figures/training.png)

Every fixed-target copy, and the paper-style quine, drops to about 1 within 5 epochs and then improves slowly. The relative-loss quine keeps improving (0.57 at epoch 50, 0.43 at 75, 0.38 at 100 for seed 0) and hasn't levelled off yet.

![Real values vs. A's predictions](figures/scatter.png)

A's predictions are squashed toward 0: B's values reach about ±0.6, while A's mostly stay within ±0.25. Width 100 follows the diagonal best.

![How good does a copy have to be?](figures/noise.png)

In grey is B with random noise added at different sizes. The dots are B rebuilt from A's predictions.

# Answers

**1. Is copying a fixed network easier than copying yourself, and is the moving target the reason?**

With the paper's method, slightly. On the same seeds and starting from the same network, the moving target (a) ends 0.02–0.03 worse than the frozen start (b) in all three seeds. What A copies matters about as much: copying B (0.82) beats copying its own random start (0.85), again in all three seeds. All of these stay close to 1.

The bigger effect goes the other way. When the gradient also flows into the target (c), the quine reaches 0.37 with correlation 0.80, far better than any fixed copy. A quine can change its weights to make them easier to predict, while A can't change B. So self-reference isn't what makes the quine hard; the paper's way of training it is. One thing to watch: under the relative loss the weights grew 4× (mean |w| 0.11 → 0.45), because that loss doesn't care about size.

**2. How close does a copy have to be before the rebuilt network still works?**

B copes well with random noise:

| Noise (relative error) | 0.1 | 0.3 | 1 | 3 | 10 |
|---|--:|--:|--:|--:|--:|
| Correlation with B | 0.95 | 0.88 | 0.71 | 0.50 | 0.30 |
| Accuracy | 93.2% | 90.9% | 78.0% | 56.4% | 27.2% |

A's copies have relative errors of 0.82–0.90 but rebuild to only 19–27%, much worse than noise of the same size. The scatter plot shows why. A's errors aren't noise on top of B: A predicts values that are too small, so B's signal is missing rather than covered up. Measured by correlation, A's copies (0.31–0.42) land near or a bit below the noise curve, so correlation is the better yardstick. To keep about 90% accuracy, a copy needs a correlation of roughly 0.88 or more, and A is far from that.

**3. Does giving the copier spare room improve the copy?**

Not with these settings. Width 50 (5,050 weights) reaches 0.90, width 100 (20,100) reaches 0.82, and width 200 (80,200) reaches 0.90, with the most variation between seeds (0.86–0.95). The training curves are still slowly falling at epoch 100, and wider networks may need a smaller learning rate or more epochs. So this shows that extra weights alone don't help at the paper's settings, not that size never matters.

# Note for the team: initialization changes the vanilla result

The paper says it uses He initialization, so every setup here does too. With He initialization, the paper-style quine (a) isn't fully trivial: its correlation is 0.35 ± 0.04, and its weights shrink by about 40% (0.113 → 0.070) instead of collapsing. In `../vanilla/RESULTS.md`, PyTorch's default (smaller) initialization gave a correlation of about 0.

To check that the difference comes from the initialization and not from this code, I ran the `vanilla-experiments` code with He initialization:

```
.venv\Scripts\python vanilla-experiments\train.py adamax --init he --adamax-epochs 100 --device cpu
```

For seed 0, it gives relative error 0.855 and correlation 0.376. This code gives 0.857 and 0.376.

# Limitations

- **A can't see where a weight sits in B.** The fixed random table gives every position a random row, so A can't tell which layer or pixel a value belongs to. It has to memorize the 19,885 values one by one, and B's structure is invisible to it. Giving A each weight's layer and position as input is a natural next step.
- **Only one setting was tried:** one learning rate and 100 epochs. The relative-loss quine was still improving when training stopped.
