# Replicating Another Network: Results

Can a network learn to output the weights of a *different* network? Network A uses the paper's quine design, but instead of predicting its own weights it predicts the 19,885 parameters of network B, a small MNIST classifier that is trained first and then frozen. B never changes, so A has a fixed target. Comparing this with a quine copying itself shows how much of the quine's difficulty comes from copying *itself*.

This is a first step toward what the paper calls universal replication: "a neural network that can replicate other neural networks".

**TL;DR**

- **A smaller learning rate makes the copy work.** With the paper's settings (Adamax's default learning rate, 0.002), A's copies of B stay close to "predicting 0", and B rebuilt from them gets only 19–27% on MNIST. At 0.0005, width 200 reaches a relative error of 0.146 and its rebuilt B gets 91.0%. After 300 epochs it reaches 0.079 and **93.0%**, close to the original B's 94.3%.
- **More weights help once the learning rate is right.** At 0.0005, widths 50, 100 and 200 reach relative errors of 0.88, 0.57 and 0.15. At the paper's learning rate, width 200 did worse than width 100.
- **Copying a fixed network isn't easier than copying yourself.** At the best learning rate, A copying B, A copying a frozen snapshot of itself, and the paper-style quine end within 0.03 of each other (0.35–0.37 after 300 epochs). The moving target costs a little: the quine ends worse than the frozen copy in all 15 seed and setting pairs, by 0.002–0.056.
- **The relative-loss quine is still the best copier of its size:** 0.153 after 300 epochs, against about 0.35 for the fixed copies. It's the only setup that does best at the largest learning rate, because it can change its own weights to make them easier to predict.
- **For the team:** a smaller learning rate also helps the paper-style quine a lot. With He initialization, it goes from 0.874 at learning rate 0.002 to 0.580 at 0.0005 (100 epochs), and to 0.372 with correlation 0.79 after 300 epochs.

**How to run** (from the repo root)

```
.venv\Scripts\python replicate-other\experiment.py --lr 0.0005 --seed 0   # one learning rate and seed, all 6 setups (about 6 min on CPU)
.venv\Scripts\python replicate-other\experiment.py                        # every learning rate and seed (12 runs like the one above)
.venv\Scripts\python replicate-other\experiment.py --quick                # 2 epochs, just checks that everything runs
.venv\Scripts\python replicate-other\plots.py                             # tables in results/, figures in figures/
```

The longer runs (about 20 min per seed for the first line):

```
.venv\Scripts\python replicate-other\experiment.py --lr 0.0005 --epochs 300 --rows a100 a200 frozen quine quine_rel
.venv\Scripts\python replicate-other\experiment.py --lr 0.002 --epochs 300 --rows quine_rel
```

Results go to `results/lr<rate>/seed<n>/`, with `_ep300` added for 300 epochs. `plots.py` writes a `table.md` into each of these folders and a summary of all learning rates to `results/learning_rates.md`. Runs with a different `--lr` or `--seed` can go in parallel. On macOS or Linux, use `.venv/bin/python` and `/` instead. MNIST is downloaded into `replicate-other/data/` on the first run.

# Setup

| | |
|---|---|
| B | 784 → 25 → 10, ReLU, with biases: 19,885 parameters. Adam (lr 0.001), batch 64, 3 epochs. Test accuracy 94.3% ± 0.2% |
| A | The paper's quine design: a fixed random table (std 0.1) gives each position a row of 100 numbers, then two 100 × 100 SELU layers and one linear output, no biases, He initialization. 20,100 weights |
| Training | Adamax, batches of 10 positions, sum of squared errors. First run: learning rate 0.002 (Adamax's default, as in the paper) for 100 epochs. Then 0.001, 0.0005 and 0.0002 for 100 epochs, and the best settings for 300 epochs |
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

## Before: the paper's settings (learning rate 0.002, 100 epochs)

| Setup | Weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean \|w\| (start → end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 249.9 ± 4.5 | 0.899 ± 0.004 | 0.315 ± 0.009 | 18.7% ± 4.7% | 0.087 → 0.087 |
| A copies B (width 100) | 20,100 | 228.4 ± 8.1 | **0.821 ± 0.011** | **0.421 ± 0.012** | **27.1% ± 5.1%** | 0.087 → 0.087 |
| A copies B (width 200) | 80,200 | 249.1 ± 19.1 | 0.895 ± 0.049 | 0.321 ± 0.076 | 22.3% ± 1.5% | 0.087 → 0.087 |
| (b) A copies its frozen start | 20,100 | 341.5 ± 7.1 | 0.847 ± 0.018 | 0.392 ± 0.024 | — | 0.113 → 0.113 |
| (a) quine, paper loss | 20,100 | 180.6 ± 9.1 | 0.874 ± 0.023 | 0.350 ± 0.035 | — | 0.113 → 0.070 |
| (c) quine, relative loss | 20,100 | 2078.2 ± 78.5 | **0.366 ± 0.012** | **0.799 ± 0.007** | — | 0.113 → 0.449 |

The original B gets 94.3% ± 0.2% and the all-zero B gets 9.8%. Copy error can't be compared between rows because the targets have different sizes. For example, (c)'s weights grew 4× during training, so its copy error is large even though its relative error is the best.

![Relative error during training](figures/lr0.002/training.png)

Every fixed-target copy, and the paper-style quine, drops to about 1 within 5 epochs and then improves slowly. The relative-loss quine keeps improving (0.57 at epoch 50, 0.43 at 75, 0.38 at 100 for seed 0).

![Real values vs. A's predictions](figures/lr0.002/scatter.png)

A's predictions are squashed toward 0. Almost all of B's values lie within ±0.5, and a few in layer 2 reach −0.95, while A's predictions stay within about ±0.4.

![How good does a copy have to be?](figures/lr0.002/noise.png)

In grey is B with random noise added at different sizes. The dots are B rebuilt from A's predictions, and they fall far below the grey curve.

## Improvement: a smaller learning rate

The first run used only the paper's learning rate, and width 200 doing worse than width 100 hinted that the steps were too big. So every setup was rerun at three smaller learning rates (100 epochs, 3 seeds, everything else the same). Relative error, with each setup's best learning rate in bold:

| Setup | 0.002 (paper) | 0.001 | 0.0005 | 0.0002 |
|---|--:|--:|--:|--:|
| A copies B (width 50) | 0.899 | **0.865** | 0.878 | 0.923 |
| A copies B (width 100) | 0.821 | 0.592 | **0.566** | 0.698 |
| A copies B (width 200) | 0.895 | 0.276 | **0.146** | 0.172 |
| (b) A copies its frozen start | 0.847 | 0.599 | **0.562** | 0.698 |
| (a) quine, paper loss | 0.874 | 0.635 | **0.580** | 0.711 |
| (c) quine, relative loss | **0.366** | 0.466 | 0.582 | 0.762 |

Rebuilt accuracy (the original B gets 94.3%):

| Setup | 0.002 (paper) | 0.001 | 0.0005 | 0.0002 |
|---|--:|--:|--:|--:|
| A copies B (width 50) | 18.7% | 31.7% | **33.4%** | 22.9% |
| A copies B (width 100) | 27.1% | 63.9% | **68.2%** | 50.2% |
| A copies B (width 200) | 22.3% | 91.0% | 91.0% | **91.6%** |

The standard deviations over seeds are at most 0.05 for relative error. Rebuilt accuracy varies more for width 100 (49–79% at 0.0005). All numbers, including correlation, are in `results/learning_rates.md`.

![Final results for each learning rate](figures/learning_rate.png)

The fixed-target copies and the paper-style quine do best at 0.0005 (width 50 at 0.001). The relative-loss quine does best at the largest learning rate. Width 200 gains the most, and its rebuilt B gets about 91% at every learning rate of 0.001 or less.

## After: 300 epochs at the best learning rate

At 0.0005 every setup was still improving at epoch 100, so the best settings were trained for 300 epochs. The relative-loss quine was also run at its own best learning rate, 0.002. Width 50 was left out: with 5,050 weights for 19,885 numbers, it barely improves at any learning rate.

| Setup | Learning rate | Relative error | Correlation | Rebuilt accuracy | Target size, mean \|w\| (start → end) |
|---|--:|--:|--:|--:|--:|
| A copies B (width 100) | 0.0005 | 0.349 ± 0.011 | 0.808 ± 0.007 | 86.0% ± 1.1% | 0.087 → 0.087 |
| A copies B (width 200) | 0.0005 | **0.079 ± 0.006** | **0.960 ± 0.003** | **93.0% ± 0.5%** | 0.087 → 0.087 |
| (b) A copies its frozen start | 0.0005 | 0.348 ± 0.017 | 0.808 ± 0.010 | — | 0.113 → 0.113 |
| (a) quine, paper loss | 0.0005 | 0.372 ± 0.025 | 0.794 ± 0.016 | — | 0.113 → 0.137 |
| (c) quine, relative loss | 0.0005 | 0.287 ± 0.007 | 0.844 ± 0.004 | — | 0.113 → 0.257 |
| (c) quine, relative loss | 0.002 | **0.153 ± 0.023** | **0.924 ± 0.008** | — | 0.113 → 0.613 |

![Relative error during 300 epochs](figures/lr0.0005_ep300/training.png)

Width 200 drops below 0.1. The four setups with 20,100 weights stay close together the whole way, and the relative-loss quine ends slightly ahead. The curve for (c) at 0.002 is in `figures/lr0.002_ep300/training.png`.

![Real values vs. A's predictions after 300 epochs](figures/lr0.0005_ep300/scatter.png)

The squashing is gone. Width 200's predictions sit tightly on the diagonal, including layer 2's large values (they now range from −0.87 to 0.56).

![How good does a copy have to be? After 300 epochs](figures/lr0.0005_ep300/noise.png)

A's copies now sit on or just below the grey noise curve.

# Answers

**1. Is copying a fixed network easier than copying yourself, and is the moving target the reason?**

No, once the learning rate is tuned. At 0.0005, A copying B, A copying its own frozen start (b) and the paper-style quine (a) all have 20,100 weights and end within 0.03 of each other: 0.566, 0.562 and 0.580 after 100 epochs, and 0.349, 0.348 and 0.372 after 300. Copying B only looked easier at the paper's learning rate (0.82 against 0.85). At the smaller learning rates, which one wins changes from seed to seed.

The moving target does cost a little. Starting from the same network, the paper-style quine (a) ends worse than the frozen copy (b) in all 15 seed and setting pairs (4 learning rates × 3 seeds, plus the 300-epoch runs), by 0.002–0.056.

The relative-loss quine (c) is the best of all networks with 20,100 weights: 0.366 after 100 epochs at 0.002, and 0.153 after 300, against about 0.35 for the fixed copies at their best learning rate. It's also the only setup that does best at the largest learning rate. A can't change B, but (c) can change its own weights to make them easier to predict, and bigger steps let it do that faster. So copying yourself isn't harder than copying something else, and with a loss that lets the gradient reach the target, it's easier. One thing to watch: (c)'s weights grow (mean |w| 0.11 → 0.61 after 300 epochs at 0.002), because the relative loss doesn't care about size.

**2. How close does a copy have to be before the rebuilt network still works?**

B copes well with random noise:

| Noise (relative error) | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|--:|--:|--:|--:|--:|--:|
| Correlation with B | 0.99 | 0.95 | 0.88 | 0.71 | 0.50 | 0.30 |
| Accuracy | 93.9% | 93.2% | 90.9% | 78.0% | 56.4% | 27.2% |

At the paper's settings, A's copies (relative errors of 0.82–0.90) rebuilt to only 19–27%, much worse than noise of the same size. A predicted values that were too close to 0, so B's signal was missing rather than covered up. With the smaller learning rate that squashing is gone, and A's errors behave like noise. Width 200 after 300 epochs (relative error 0.079, correlation 0.96) rebuilds to 93.0%, the same as random noise of that size.

Correlation is the better yardstick. Width 100 after 300 epochs (correlation 0.81) gets 86.0%, right on the noise curve by correlation but about 3 points below it by relative error. To keep about 90% accuracy, a copy needs a correlation of roughly 0.85 or more.

**3. Does giving the copier spare room improve the copy?**

Yes, once the learning rate is right. At 0.0005 after 100 epochs:

- width 50 (5,050 weights) reaches 0.878, and its rebuilt B gets 33%
- width 100 (20,100 weights) reaches 0.566, and its rebuilt B gets 68%
- width 200 (80,200 weights) reaches 0.146, and its rebuilt B gets 91%

After 300 epochs, width 100 reaches 0.349 (86.0%) and width 200 reaches 0.079 (93.0%). At the paper's learning rate, width 200 was worse than width 100 (0.895 against 0.821), because the bigger network needed smaller steps. Width 50 has about a quarter as many weights as B has parameters, and it stays between 0.87 and 0.92 at every learning rate.

# Compared with the paper

The paper doesn't test replicating another network. It only names it as future work: "Thirdly, we can extend the concept of self-replication to universal replication: a neural network that can replicate other neural networks." So there's no paper number for A's copies of B. The quine controls follow the paper's vanilla quine:

| | Paper | Here |
|---|---|---|
| Network | Two hidden layers of 100 with SELU, a fixed random projection, 20,100 weights | The same (the quine controls, and A at width 100) |
| Training | Adamax with "default hyperparameter settings" (Adamax's default learning rate is 0.002), mini-batches of 10, He initialization | The same in the first run |
| Vanilla quine | Loss 90.16 → 32.10 after 100 epochs | Close to predicting 0 at the paper's settings (relative error 0.87, correlation 0.35), as `../vanilla/` also found |

The paper's MNIST result (90.41% for its auxiliary quine, against 96.33% for the same network trained only on MNIST) comes from a different experiment: a quine that also classifies digits. It can't be compared with the rebuilt accuracy here.

What each change did:

| Change | Where | Result |
|---|---|---|
| KL term: predictions must spread out like the weights | `../vanilla/` | Stops the collapse, but the relative loss stays near 1 (best 0.973) |
| LeCun initialization | `../vanilla/` | Best quine there: 0.913, correlation 0.29 |
| Relative loss, with the gradient flowing through the target | `../vanilla-experiments/` | (c) here: 0.366 after 100 epochs, 0.153 after 300 |
| Smaller learning rate (0.002 → 0.0005) | here | Paper-style quine 0.874 → 0.580; width 200 copying B 0.895 → 0.146 |
| 300 epochs | here | Paper-style quine 0.372; width 200 copying B 0.079, with a rebuilt accuracy of 93.0% |
| Wider copier (width 200) | here | Only helps with the smaller learning rate |

The `../vanilla/` runs used different initializations, so comparing their numbers with these is only rough.

# Note for the team: initialization and learning rate change the vanilla result

The paper says it uses He initialization, so every setup here does too. With He initialization, the paper-style quine (a) isn't fully trivial even at the paper's learning rate: its correlation is 0.35 ± 0.04, and its weights shrink by about 40% (0.113 → 0.070) instead of collapsing. In `../vanilla/RESULTS.md`, PyTorch's default (smaller) initialization gave a correlation of about 0.

To check that the difference comes from the initialization and not from this code, I ran the `vanilla-experiments` code with He initialization:

```
.venv\Scripts\python vanilla-experiments\train.py adamax --init he --adamax-epochs 100 --device cpu
```

For seed 0, it gives relative error 0.855 and correlation 0.376. This code gives 0.857 and 0.376.

The learning rate matters even more. At 0.0005, the paper-style quine reaches a relative error of 0.580 after 100 epochs and 0.372 after 300 (correlation 0.79), and its weights grow slightly (0.113 → 0.137) instead of shrinking. So with He initialization, Adamax's default learning rate looks like a big part of why the paper's quine stays close to trivial. It would be worth trying `torch.optim.Adamax(model.parameters(), lr=0.0005)` in `../vanilla/`.

# Limitations

- **A can't see where a weight sits in B.** The random table gives every position a random row, so A has to memorize the 19,885 values one by one. A quick test built each row from the weight's layer and the two neurons it connects instead (seed 0, learning rate 0.0005, width 200, 100 epochs; not part of `experiment.py`). Its relative error and correlation were close to the random table's (0.184 and 0.90, against 0.136 and 0.93), but the rebuilt B only got 65.6% (against 92.1%), so the idea was dropped.
- **Only Adamax and four learning rates were tried.** The relative-loss quine did best at the largest one, so an even larger learning rate might help it.
- **Only the best settings got 300 epochs,** and most curves are still falling slowly at the end.
- **The relative loss doesn't care about size,** so (c)'s weights grew more than 5× (0.11 → 0.61).
