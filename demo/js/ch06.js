// Chapter 6: the catch. Every paper-style result is no better than answering 0.

chapter(6, {
  init(stage) {
    this.stage = stage
    this.net = paperQuine()
    // loss and predict-0 loss for Adamax, 100 epochs
    const h = RUNS.adamax_long
    const zero = h.epoch.map((e, i) => [e, h.loss[i] / h.rel_loss[i]])
    this.lossChart = lineChart(document.getElementById('zeroChart'), {
      height: 420, xDomain: [0, 100], yDomain: [0, 140], xName: 'epoch', xLabel: 'epoch', yLabel: 'loss',
      margin: { right: 170 }
    })
    this.lossChart.update([
      { id: 'loss', label: 'The network', color: SERIES.adamax.color, values: points(h, 'loss') },
      { id: 'zero', label: 'Answer 0', color: '#1d1d1f', values: zero, dashed: true }
    ], { notes: [{ x: 1, y: zero[1][1], text: 'from epoch 1 on, the two lines are the same', dx: 70, dy: -60, anchor: 'start' }] })
    this.rowsBox = el('div')
    document.getElementById('zeroChart').appendChild(this.rowsBox)
    this.buildRows()
    this.buildScatter()
    this.buildHist()
    this.buildQ()
  },

  runs() {
    const last = (h, k) => h[k][h[k].length - 1]
    const list = OPT_NAMES.map(n => [SERIES[n].label + ', 30 epochs', RUNS.opt[n]])
    list.push(['Adamax, 100 epochs', RUNS.adamax_long], ['Hill-climbing, 1,000', RUNS.hill_scratch], ['Regeneration, T = 1', RUNS.regen_T1])
    return list.map(([label, h]) => ({ label, loss: last(h, 'loss'), zero: last(h, 'loss') / last(h, 'rel_loss'), q: last(h, 'quotient'), q0: last(h, 'quotient_zero'), rel: last(h, 'rel_loss') }))
  },

  buildRows() {
    const rows = this.runs().map(r => ({
      label: r.label,
      marks: [{ v: r.loss, kind: 'dot', color: '#257de0', name: 'the network' }, { v: r.zero, kind: 'ring', name: 'answer 0' }],
      text: (r.rel * 100).toFixed(0) + '% of the cheat'
    }))
    this.rows = dotRows(this.rowsBox, rows, {
      title: 'Every saved run: its loss next to the loss of answering 0',
      log: true, domain: [0.5, 1000], xLabel: 'final loss, log scale', width: 860, left: 170, right: 150
    })
    this.rows.appendChild(el('div', 'keys-row', '<span class="key"><i class="dot-mark" style="background:#257de0"></i>the network</span>' +
      '<span class="key"><i class="dot-mark" style="background:#fff;box-shadow:inset 0 0 0 2px #1d1d1f"></i>answering 0 for every weight</span>'))
  },

  buildScatter() {
    this.scatter = scatterPlot(document.getElementById('catchScatter'), { size: 440 })
  },

  buildHist() {
    this.hist = histogram(document.getElementById('catchHist'), {
      height: 400, xDomain: [-0.12, 0.12], xLabel: 'weight value', yLabel: 'number of weights', margin: { right: 40 }
    })
    const start = this.net.theta
    const end = decodeFloats(WEIGHTS.adamax100)
    this.hist.setData([
      { id: 'start', label: 'start', color: '#86868b', values: start },
      { id: 'end', label: 'after 100 epochs', color: SERIES.adamax.color, values: end }
    ], 0.12, 60)
    for (const s of this.hist.series) s.end = false
    const peak = this.hist.series[1].values.reduce((a, b) => (b[1] > a[1] ? b : a))
    this.hist.update(this.hist.series, {
      notes: [
        { x: 0.085, y: 330, text: 'start: spread 0.058', dx: 0, dy: -40 },
        { x: peak[0], y: peak[1], text: 'after 100 epochs: spread 0.037,\npiled up near 0', dx: 60, dy: 6, anchor: 'start' }
      ]
    })
  },

  buildQ() {
    const rows = this.runs().filter(r => isFinite(r.q)).map(r => ({
      label: r.label,
      marks: [{ v: r.q, kind: 'dot', color: '#257de0', name: 'Q, the paper\'s score' }, { v: r.q0, kind: 'ring', name: 'Q₀, score of answering 0' }],
      text: 'relative loss ' + r.rel.toFixed(3)
    }))
    dotRows(document.getElementById('catchQ'), rows, {
      title: 'Higher Q looks better, but the cheat scores the same',
      domain: [3, 11], format: d3.format('d'), xLabel: 'score, higher looks better', width: 860, left: 170, right: 150
    })
    document.getElementById('catchQ').appendChild(el('div', 'keys-row', '<span class="key"><i class="dot-mark" style="background:#257de0"></i>Q of the network</span>' +
      '<span class="key"><i class="dot-mark" style="background:#fff;box-shadow:inset 0 0 0 2px #1d1d1f"></i>Q₀ of answering 0</span>' +
      '<span class="key">relative loss = loss / loss of answering 0</span>'))
  },

  step(n) {
    const scenes = ['zero', 'zero', 'scatter', 'hist', 'q']
    showScene(this.stage, scenes[n - 1])
    const cap = document.getElementById('zeroCaption')
    if (n === 1) {
      cap.innerHTML = 'Our saved Adamax run, 100 epochs: its loss, and the loss it would get by answering 0'
      this.lossChart.box.style.display = ''
      this.rowsBox.style.display = 'none'
    }
    if (n === 2) {
      cap.innerHTML = 'All of our saved paper-style runs'
      this.lossChart.box.style.display = 'none'
      this.rowsBox.style.display = ''
    }
    if (n === 3 && !this.scatterDone) {
      this.scatterDone = true
      const theta = decodeFloats(WEIGHTS.adamax30)
      const pred = predictAll(this.net, theta)
      const m = metrics(theta, pred)
      this.scatter.draw(theta, pred, 0.15, { label: 'correlation ' + m.corr.toFixed(2) })
    }
  }
})
