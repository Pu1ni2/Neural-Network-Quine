# Neural-Quine

Our replication of [*Neural Network Quine*](https://arxiv.org/abs/1803.05859) (Chang & Lipson, 2018), plus our own follow-up experiments.
A CS 7150 project by Armita KazemiNajafabadi, Sai Punith Kolla and Vadym Matviichuk.

**Try the demo:** [neural-quine-demo.vercel.app](https://neural-quine-demo.vercel.app)

[![The playground in our demo, with a small quine training live](demo/screenshot.png)](https://neural-quine-demo.vercel.app)

A **quine** is a network that outputs its own weights. You give it the position of a weight, and it predicts that weight's value.

![How the network turns the position of a weight into a guess for that weight](report/figs/quine_diagram.png)

The position goes through a fixed random projection (its "address") and then the trained SELU layers. For a quine, the targets are its own weights. When copying network B, the targets are B's weights.

## What's in this repo

| Folder | What we did | Details |
|---|---|---|
| [`vanilla/`](vanilla/) | Rebuilt the paper's quine and checked whether it really copies itself | [RESULTS.md](vanilla/RESULTS.md), [PDF with figures](vanilla/RESULTS.pdf) |
| [`vanilla-experiments/`](vanilla-experiments/) | Tested a better loss on a one-layer quine | [RESULTS.md](vanilla-experiments/RESULTS.md) |
| [`aux-quine-mnist/`](aux-quine-mnist/) | A quine that also reads handwritten digits, and the copies it makes of itself | [notebook](aux-quine-mnist/Fix_NN_Quine.ipynb), [lineage.py](aux-quine-mnist/lineage.py) |
| [`replicate-other/`](replicate-other/) | Trained a network to copy a different network | [RESULTS.md](replicate-other/RESULTS.md) |
| [`demo/`](demo/) | The interactive demo, with a playground where small quines train live | [README.md](demo/README.md) |

## How we measure a copy

**Relative error** (called *relative loss* in the vanilla folders) is how far the copy is from the real weights, divided by how big the real weights are.

- **1** means no better than predicting 0 for every weight
- **0** means a perfect copy

## Main results

### 1. The paper's quine (`vanilla/`)

- We reproduced the paper's main numbers: Adamax trains best, and RMSprop blows up.
- But the paper's quine doesn't really copy itself. Its error drops only because its weights shrink toward 0, so it's no better than predicting 0. The paper's self-replication score can't tell the difference.
- With the paper's loss, our best real quine uses LeCun initialization, and it is only 9% better than predicting 0.

### 2. A better loss (`vanilla-experiments/`)

- The paper's loss copies a frozen snapshot of the weights. Our **relative loss** trains on the relative error directly, and it also lets training adjust the weights being copied.
- On a one-layer quine, the relative loss reaches the best possible result every time. The paper's loss mostly fails, and its weights grow without limit.
- On the paper's 20,100-weight quine, the relative loss makes a real (approximate) copy: relative error 0.15 and correlation 0.92 after 300 epochs. This run is in `replicate-other/`.

### 3. A quine that also reads digits (`aux-quine-mnist/`)

The paper's auxiliary quine reads MNIST digits and also predicts its own 21,100 weights. We put those predicted weights into a new network (generation 1), let it predict its own weights for generation 2, and so on. Then we test each generation on MNIST.

- We match the paper's accuracy: 90.76% (paper: 90.41%). But generation 1 gets only 13.5% (chance is 10%).
- Our fix rescales every layer to a fixed size, so the weights can't shrink or blow up over the generations, and it puts generations 1 to 5 in the training loss. Then generation 1 gets 75.3% and generation 5 gets 38.5%.
- Generation 6, which is not in the loss, is back near chance.

![MNIST accuracy of each generation, with our fix and trained like the paper](aux-quine-mnist/generations.png)

The numbers are from our notebook run, the same as in the report. The paper-style run was only tested up to generation 5.

### 4. Copying another network (`replicate-other/`)

The paper only mentions this as future work. Network A, built like the quine, learns all 19,885 weights of a small trained MNIST classifier B. Then we load A's copy into B and test it.

- With the paper's settings, the copy fails: the rebuilt B gets about 20% on MNIST.
- With a smaller learning rate (0.0005 instead of 0.002), a wider A and 300 epochs, the rebuilt B gets **93%**. The original B gets 94%.
- Copying another network turned out to be no easier than a quine copying itself.
- A smaller learning rate and longer training also help the paper's own quine (relative error 0.87 → 0.37).

![A's copy of B, before and after](replicate-other/figures/before_after.png)

Each dot is one of B's weights. A perfect copy puts every dot on the gray line.

## How to run

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows
.venv/bin/pip install -r requirements.txt          # macOS / Linux
```

Each folder's RESULTS.md shows how to run its experiments.
For `aux-quine-mnist/`, run the notebook in Google Colab (it loads MNIST with Keras, which is not in requirements.txt). `lineage.py` is its last cell as a script with a fixed seed (the demo uses it), so its numbers are not exactly the same as the notebook's. It reads the MNIST files that `replicate-other/` downloads.
How to open the demo and rebuild its data is in [demo/README.md](demo/README.md).

## Paper

Oscar Chang and Hod Lipson. *Neural Network Quine.* 2018. [arXiv:1803.05859](https://arxiv.org/abs/1803.05859)
