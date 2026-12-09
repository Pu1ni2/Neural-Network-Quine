// Shared pieces for the chapters that train the paper's network live.

// works out the guesses for a copy of the weights, a slice at a time, so the page never freezes
function makeMeasurer(q) {
  const m = { busy: false, pos: 0, cache: makeCache(100) }
  m.start = function (theta, done) {
    m.theta = theta.slice()
    m.pred = new Float32Array(q.n)
    m.pos = 0
    m.busy = true
    m.done = done
  }
  m.work = function (ms) {
    if (!m.busy) return
    const end = performance.now() + ms
    while (m.pos < q.n && performance.now() < end) {
      const stop = Math.min(q.n, m.pos + 250)
      for (let c = m.pos; c < stop; c++) m.pred[c] = forward(q, m.theta, c, m.cache)
      m.pos = stop
    }
    if (m.pos >= q.n) {
      m.busy = false
      m.done(metrics(m.theta, m.pred), m.pred, m.theta)
    }
  }
  return m
}

// The guesses for one set of weights take about a third of a second.
// For the saved weights, the page works them out in the background while you read,
// a few milliseconds per frame, so a chapter never freezes when it needs them.
// 'start' is the paper's network before training.
const SAVED_GUESSES = ['start', 'adamax100', 'adamax30', 'regen_T1', 'lecun100']
const guessJobs = {}
let guessNet = null

function guessJob(name) {
  if (!guessNet) guessNet = paperQuine()
  if (!guessJobs[name]) {
    const theta = name === 'start' ? guessNet.theta : decodeFloats(WEIGHTS[name])
    guessJobs[name] = { theta, pred: new Float32Array(guessNet.n), pos: 0, done: false, cache: makeCache(100) }
  }
  return guessJobs[name]
}

function guessSome(job, ms) {
  const end = performance.now() + ms
  while (job.pos < guessNet.n && performance.now() < end) {
    const stop = Math.min(guessNet.n, job.pos + 250)
    for (let c = job.pos; c < stop; c++) job.pred[c] = forward(guessNet, job.theta, c, job.cache)
    job.pos = stop
  }
  job.done = job.pos >= guessNet.n
}

// the guesses for one saved set of weights (finished right away if the background is not done yet)
function savedGuesses(name) {
  const job = guessJob(name)
  guessSome(job, Infinity)
  return job.pred.slice()
}

function guessInBackground() {
  const name = SAVED_GUESSES.find(n => !guessJob(n).done)
  if (!name) return
  guessSome(guessJob(name), 6)
  requestAnimationFrame(guessInBackground)
}

window.addEventListener('load', () => setTimeout(guessInBackground, 1000))

// two weight maps: the weights and the network's guesses for them
function mapPair(container, scale, hoverName) {
  const pair = el('div', 'map-stack')
  container.appendChild(pair)
  const state = { theta: null, pred: null }
  const hover = c => {
    const p = weightPlace(c)
    const rows = [['place', p.layer + ' [' + p.row + ', ' + p.col + ']'], ['weight θ', fmt(state.theta ? state.theta[c] : NaN, 4)]]
    if (state.pred) rows.push(['guess f', fmt(state.pred[c], 4)])
    return cardRows((hoverName || 'Weight') + ' ' + c.toLocaleString(), rows)
  }
  const top = weightMap(pair, { scale, title: 'Weights θ', hover })
  const bottom = weightMap(pair, { scale, title: 'Guesses f(c), one for each weight', hover })
  return {
    show(theta, pred) {
      state.theta = theta
      top.draw(theta, 0.1)
      if (pred) {
        state.pred = pred
        bottom.draw(pred, 0.1)
      }
    },
    showGuesses(pred) {
      state.pred = pred
      bottom.draw(pred, 0.1)
    },
    top, bottom
  }
}
