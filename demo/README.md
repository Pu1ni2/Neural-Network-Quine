# Interactive demo

A step-by-step tour of our project in the browser: what a quine is, the paper's three
experiments, and what we found. Most parts run live in the page.

## Open it

Double-click `index.html`. No internet, server or install needed.
Use Chrome or Edge, and press F11 for full screen.

| Key | What it does |
|---|---|
| Space or → | next step |
| ← or Shift + Space | back |
| dots at the top | jump to a chapter |

You can also link straight to a step, for example `index.html#s8-4`.

## Chapters

| | Chapter | Live in the page |
|---|---|---|
| 1 | What is a quine | runs a small quine program |
| 2 | How the network points at itself | real numbers from the untrained network |
| 3 | Paper experiment 1: gradients (Fig. 4) | trains the full network, 6 optimizers |
| 4 | Paper experiment 2: hill-climbing (Fig. 5) | random nudges |
| 5 | Paper experiment 3: regeneration (Figs. 6–7) | regenerate button |
| 6 | The catch: the loss is the "answer 0" loss | guesses of a saved network |
| 7 | Fixes we tried: KL term, LeCun start | |
| 8 | The math: an exact one-layer quine | 2-weight picture, the α search, paper loss vs. relative loss |
| 9 | Self-repair (new) | damage and repair, success rate |
| 10 | Copying another network (B, an MNIST classifier) | tests rebuilt B on all 10,000 test digits, draw a digit |
| 11 | Summary and team | |

## Where the numbers come from

- **Live parts** use `js/quine.js`, a JavaScript copy of the team's PyTorch code.
  It starts from the same random numbers as PyTorch (seed 0), so a live run
  follows our saved run. `node test/test_engine.js` checks it against PyTorch.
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
The second checks the JavaScript engine against them and ends with `all good`.

## Files

- `index.html`, `style.css`: the page
- `js/story.js`: steps, keys and chapter dots
- `js/quine.js`: the network, optimizers and one-layer quine
- `js/mnist.js`: network B and the drawing pad
- `js/charts.js`, `js/live.js`: charts and weight maps
- `js/ch01.js` … `js/ch11.js`: one file per chapter
- `lib/d3.min.js`: D3 v7, for the charts
- `fonts/`: Geist and Geist Mono (SIL Open Font License, see `fonts/LICENSE.txt`)
