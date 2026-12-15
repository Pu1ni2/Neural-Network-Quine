# Interactive demo

A short tour of our project in the browser, then a playground in the style of
TensorFlow Playground. Everything in the playground trains live in the page.

## Open it

Double-click `index.html`. No internet, server or install needed.
Use Chrome or Edge, and press F11 for full screen.

| Key | What it does |
|---|---|
| Space or → | next part |
| ← or Shift + Space | back |
| dots at the top | jump to a chapter |

You can also link straight to a part, for example `index.html#play`.

## What is on the page

| | Part | What it shows |
|---|---|---|
| 1 | What is a quine | runs a small quine program, then the paper's 20,100 weights |
| 2 | The idea | a tiny network: one-hot input, random address, layers, guess, compared with the weight |
| 3 | The auxiliary quine | a 420-weight quine that also tells two moons apart: its network, then frozen targets, relative loss and a plain classifier trained live |
| 4 | What we found | the paper's claims next to our runs |
| 5 | Playground | the main part, see below |
| | At the paper's size | our saved PyTorch runs for the experiment picked in the playground |
| 6 | Auxiliary playground | the three two-moons networks side by side, plus a network browser |
| 7 | Regeneration | Armita's auxiliary quine on MNIST and its children M1 to M5: draw a digit for all six, test them on 10,000 digits |
| 8 | Copying network B | network A prints the weights of B, a small digit reader; B rebuilt from the copy is tested (also in the playground's Experiment menu) |

## The playground

- **Top bar:** play, one epoch, reset, and the options: experiment, training
  (gradient descent, hill-climbing, regeneration), optimizer, learning rate,
  loss, activation, regularization (our KL term) and its rate.
- **Data:** the numbers the network must print. Usually its own weights, or the
  weights of network B (our MNIST digit reader). Start weights, batch size,
  address scale α and new random addresses are here too, plus the extra controls
  of the chosen training (noise size σ, regeneration, exact α, break and repair).
- **Network:** every weight is a wire, blue is positive and red is negative.
  The + and − buttons change the address size, the number of hidden layers and
  the neurons per layer. Click a wire to follow that weight step by step
  under the picture.
- **Output:** the loss next to the answer-0 loss (what printing 0 for every
  weight would score), the relative error, the correlation, the loss over
  epochs, every guess, and guess against real weight. With no hidden layer the
  chart also shows the best loss any weights could have at this α (the smallest
  singular value of S − I, squared). It is 0 only at an exact α.
- **Saved result:** the small network often does better than the paper's big
  one, so a box under the output shows what our saved run found for the same
  experiment at the paper's size (20,100 weights). **Graphs ↓** jumps to that
  run's graphs.

The **Experiment** menu sets everything up for one of the paper's experiments
(gradients, hill-climbing, regeneration) or one of ours (the catch, KL and
LeCun fixes, an exact quine, self-repair, copying network B), and shows our
saved runs of it at the paper's size under the playground.

The playground networks are small (2 to 216 weights), so they do not always
behave like the paper's 20,100-weight network. That is why each experiment also
shows the saved full-size runs.

## The auxiliary playground

Three copies of the same 420-weight network train from the same start and see the
same points: a quine with the paper's frozen targets, a quine with our relative loss,
and a plain classifier. Each column shows test accuracy, quine error, the decision map
(click it to move the probe) and every weight against its guess. The task weight λ,
learning rate, speed, moon noise, new moons and new start weights are in the top bar.

The **network browser** under the columns shows one of the three networks wire by wire.
Ask it about **a weight c** (click a square of the one-hot input, or a wire) or about
**a point (x, y)** (click the small plane or any map). Each neuron's picture is its value
for every input of that kind: one square per weight, or a map of the plane. The half of
the network the question never uses is dimmed.

It is ported from `../auxiliary-quine-two-moons-demo.html`; `node test/test_aux.js`
checks that both give exactly the same weights.

## Regeneration

M0 is the auxiliary quine of Armita's notebook `aux-quine-mnist/Fix_NN_Quine.ipynb`:
21,100 weights that read a handwritten digit and also print each of their own weights.
M1 is built only from M0's printout, M2 from M1's, and so on. M0 was trained with its
children in the loss (one more generation every 4 epochs), so they can still read digits.
The page runs all six in the browser: draw a digit, or test them on the 10,000 test digits.

`aux-quine-mnist/lineage.py` is the notebook's last cell as a script, with seed 0, that
saves the weights. The page has the weights of M0 to M5 and PyTorch's accuracy for
generations 0 to 10.

## Where the numbers come from

- **Live parts** use `js/quine.js` (the paper's network) and `js/toy.js`
  (the playground's networks), JavaScript copies of the team's PyTorch code.
  They start from the same random numbers as PyTorch (seed 0), and at the
  paper's size `toy.js` gives exactly the same numbers as `quine.js`.
  `node test/test_engine.js` checks both against PyTorch.
- **Saved curves and weights** are in `data/`. They come from our code in `vanilla/`,
  `vanilla-experiments/`, `replicate-other/` and `aux-quine-mnist/`, run again on CPU by `export_data.py`.
  CPU numbers differ a little from `vanilla/RESULTS.md` (GPU runs). For example,
  regeneration with T = 1 ends at 1.01 here.

## Rebuild the data

From the `demo` folder, with the project's Python environment:

```
..\.venv\Scripts\python.exe export_data.py train
..\.venv\Scripts\python.exe export_data.py pack
```

`train` reruns every experiment into `build/` (about 15 minutes, many runs side by side;
the regeneration run of chapter 7 takes longer, about 30 to 45 minutes).
`pack` turns the results into the `data/*.js` files the page loads.
`export_data.py pack-lineage` packs only the regeneration run.

## Run the tests

```
..\.venv\Scripts\python.exe test\make_fixtures.py
node test\test_engine.js
```

The first line saves numbers from the PyTorch code into `test/fixtures.json`.
The second checks the JavaScript engines against them and ends with `all good`.

## Files

- `index.html`, `style.css`: the page and the intro
- `playground.css`, `panels.css`: the playground and the saved-run panels
- `js/story.js`: steps, keys and chapter dots
- `js/quine.js`: the paper's network, optimizers and one-layer quine
- `js/toy.js`: small networks of any shape for the playground
- `js/netview.js`: the network picture and the weight squares
- `js/playground.js`: the playground's options, training and output
- `js/panels.js`: the saved runs at the paper's size, one panel per experiment
- `js/mnist.js`: network B and the drawing pad
- `js/charts.js`, `js/live.js`: charts and weight maps
- `js/ch01.js`, `js/ch02.js`, `js/ch03.js`: chapters 1, 2 and 4
- `js/aux-engine.js`: the auxiliary quine on two moons (network, training, metrics)
- `js/auxiliary.js`, `auxiliary.css`: chapter 3, the auxiliary playground and its network browser
- `js/lineage.js`: chapter 7, M0 to M5 (chapter 8 is the copy panel of `js/panels.js`)
- `lib/d3.min.js`: D3 v7, for the charts
- `fonts/`: Geist and Geist Mono (SIL Open Font License, see `fonts/LICENSE.txt`)
