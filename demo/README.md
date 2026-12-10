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
| 3 | What we found | the paper's claims next to our runs |
| 4 | Playground | the main part, see below |
| | At the paper's size | our saved PyTorch runs for the experiment picked in the playground |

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

The **Experiment** menu sets everything up for one of the paper's experiments
(gradients, hill-climbing, regeneration) or one of ours (the catch, KL and
LeCun fixes, an exact quine, self-repair, copying network B), and shows our
saved runs of it at the paper's size under the playground.

The playground networks are small (2 to 216 weights), so they do not always
behave like the paper's 20,100-weight network. That is why each experiment also
shows the saved full-size runs.

## Where the numbers come from

- **Live parts** use `js/quine.js` (the paper's network) and `js/toy.js`
  (the playground's networks), JavaScript copies of the team's PyTorch code.
  They start from the same random numbers as PyTorch (seed 0), and at the
  paper's size `toy.js` gives exactly the same numbers as `quine.js`.
  `node test/test_engine.js` checks both against PyTorch.
- **Saved curves and weights** are in `data/`. They come from our code in `vanilla/`,
  `vanilla-experiments/` and `replicate-other/`, run again on CPU by `export_data.py`.
  CPU numbers differ a little from `vanilla/RESULTS.md` (GPU runs). For example,
  regeneration with T = 1 ends at 1.01 here.

## Rebuild the data

From the `demo` folder, with the project's Python environment:

```
..\.venv\Scripts\python.exe export_data.py train
..\.venv\Scripts\python.exe export_data.py pack
```

`train` reruns every experiment into `build/` (about 15 minutes, many runs side by side).
`pack` turns the results into the `data/*.js` files the page loads.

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
- `js/ch01.js` … `js/ch03.js`: the three intro chapters
- `lib/d3.min.js`: D3 v7, for the charts
- `fonts/`: Geist and Geist Mono (SIL Open Font License, see `fonts/LICENSE.txt`)
