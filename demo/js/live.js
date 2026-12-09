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

// the guesses for a set of weights, all at once (about a third of a second)
function guessesFor(q, theta) {
  return predictAll(q, theta)
}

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
