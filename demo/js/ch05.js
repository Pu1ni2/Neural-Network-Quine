// Chapter 5: regeneration, the guesses become the new weights (paper Figures 6 and 7).

chapter(5, {
  init(stage) {
    this.stage = stage
    this.maps = mapPair(document.getElementById('regenMaps'), 1.75)
    const side = document.getElementById('regenChart')
    this.stats = el('div', 'stats')
    this.sGen = stat('Generation')
    this.sLoss = stat('Loss')
    this.sSize = stat('Average |weight|')
    for (const s of [this.sGen, this.sLoss, this.sSize]) this.stats.appendChild(s)
    side.appendChild(this.stats)
    this.chart = lineChart(side, {
      height: 290, yLog: true, xDomain: [0, 10], xName: 'generation', xLabel: 'generation', yLabel: 'loss, log scale',
      margin: { right: 124 }
    })
    const foot = document.getElementById('regenFoot')
    this.controls = el('div', 'controls')
    this.regenBtn = button('Regenerate', 'bolt', () => this.regen(0))
    this.trainBtn = button('Train 1 epoch, then regenerate', 'play', () => this.regen(1), true)
    this.resetBtn = button('Reset', 'reset', () => this.reset(), true)
    for (const b of [this.regenBtn, this.trainBtn, this.resetBtn]) this.controls.appendChild(b)
    foot.appendChild(this.controls)
    this.loop = makeLoop(() => this.frame())
    this.reset()
  },

  reset() {
    this.loop.stop()
    this.busy = false
    this.net = paperQuine()
    this.trainer = makeTrainer(this.net, 'adamax')
    this.measurer = makeMeasurer(this.net)
    this.pred = predictAll(this.net)
    this.history = [[0, metrics(this.net.theta, this.pred), 'start']]
    this.refresh()
  },

  // T = 0: regenerate now. T = 1: one epoch of Adamax first
  regen(T) {
    if (this.busy) return
    this.busy = true
    this.mode = T
    this.setButtons()
    if (T === 1) {
      this.loop.start()
    } else {
      this.replace()
    }
  },

  frame() {
    if (this.measurer.busy) {
      this.measurer.work(14)
      return
    }
    if (runFor(14, () => trainStep(this.trainer))) {
      this.maps.show(this.net.theta)
      this.measurer.start(this.net.theta, (m, pred) => {
        this.pred = pred
        this.replace()
      })
    } else if (this.trainer.pos % 400 < 10) {
      this.maps.show(this.net.theta)
    }
  },

  // the guesses fly into the weights, then new guesses are made from the new weights
  replace() {
    this.loop.stop()
    flyUp(this.maps)
    setTimeout(() => {
      this.net.theta.set(this.pred)
      this.maps.show(this.net.theta)
      this.measurer.start(this.net.theta, (m, pred) => {
        this.pred = pred
        this.history.push([this.history.length, m, this.mode === 1 ? 'T = 1' : 'T = 0'])
        this.busy = false
        this.loop.stop()
        this.refresh()
      })
      this.loop.start()
    }, 650)
  },

  setButtons() {
    this.regenBtn.disabled = this.busy
    this.trainBtn.disabled = this.busy
  },

  refresh() {
    this.setButtons()
    const v = this.view
    const caption = document.getElementById('regenCaption')
    let series = []
    let notes = []
    let yDomain = [0.1, 1e4]
    this.controls.style.visibility = v === 'live' ? 'visible' : 'hidden'
    if (v === 'live') {
      caption.innerHTML = '<span class="live-tag">Live</span>The paper\'s network in this page. Each press makes one generation.'
      const last = this.history[this.history.length - 1]
      this.maps.show(this.net.theta, this.pred)
      this.sGen.set(String(last[0]))
      this.sLoss.set(fmtNum(last[1].loss, 2))
      this.sSize.set(last[1].mean_abs_w < 1e4 ? last[1].mean_abs_w.toFixed(4) : last[1].mean_abs_w.toExponential(1))
      series = [
        { id: 't1', label: 'T = 1, PyTorch', color: '#c7c7cc', values: points(RUNS.regen_T1, 'loss'), faint: true },
        { id: 't0', label: 'T = 0, PyTorch', color: '#c7c7cc', values: points(RUNS.regen_T0, 'loss'), faint: true },
        { id: 'live', label: 'Live', color: '#1d1d1f', values: this.history.map(h => [h[0], h[1].loss]), dots: true }
      ]
      yDomain = [0.1, 1e30]
    } else {
      const saved = this.savedState()
      this.maps.show(saved.theta, saved.pred)
      const run = v === 't0' ? RUNS.regen_T0 : RUNS.regen_T1
      const last = run.loss.filter(x => x !== null).length - 1
      this.sGen.set(String(v === 't0' ? last : 10))
      this.sLoss.set(fmtNum(run.loss[v === 't0' ? last : 10], 2))
      this.sSize.set(v === 't0' ? run.mean_abs_w[last].toExponential(1) : run.mean_abs_w[10].toFixed(4))
      if (v === 't0') {
        caption.innerHTML = 'Our saved run, T = 0. The maps show the T = 1 network for comparison.'
        series = [{ id: 't0', label: 'T = 0', color: '#dc3c3d', values: points(RUNS.regen_T0, 'loss'), dots: true }]
        notes = [{ x: 4, y: RUNS.regen_T0.loss[4], text: '10²⁷, then it overflows', dx: 40, dy: 30, anchor: 'start' }]
        yDomain = [1, 1e30]
      } else if (v === 'size') {
        caption.innerHTML = '<span class="live-tag">Live</span>Our saved T = 1 network after 10 generations. The guesses are made in this page.'
        series = [{ id: 'size', label: 'T = 1', color: '#257de0', values: points(RUNS.regen_T1, 'mean_abs_w'), dots: true }]
        notes = [{ x: 10, y: RUNS.regen_T1.mean_abs_w[10], text: '9× smaller', dx: -40, dy: -50, anchor: 'end' }]
        yDomain = [0.001, 0.1]
      } else {
        caption.innerHTML = '<span class="live-tag">Live</span>Our saved T = 1 network after 10 generations. The guesses are made in this page.'
        series = [{ id: 't1', label: 'T = 1', color: '#257de0', values: points(RUNS.regen_T1, 'loss'), dots: true }]
        notes = [{ x: 10, y: RUNS.regen_T1.loss[10], text: 'ours 1.01, paper 0.86', dx: -30, dy: -60, anchor: 'end' }]
        yDomain = [0.5, 300]
      }
    }
    this.chart.opts.yDomain = yDomain
    this.chart.opts.yLabel = v === 'size' ? 'average |weight|, log scale' : 'loss, log scale'
    this.chart.update(series, { notes })
  },

  savedState() {
    if (!this.saved) {
      const theta = decodeFloats(WEIGHTS.regen_T1)
      this.saved = { theta, pred: predictAll(this.net, theta) }
    }
    return this.saved
  },

  step(n) {
    showScene(this.stage, 'regen')
    this.view = ['live', 't1', 't0', 'size'][n - 1]
    this.refresh()
  },

  leave() {
    this.loop.stop()
    if (this.busy) {
      this.busy = false
      this.measurer.busy = false
      this.refresh()
    }
  }
})

// animation: a copy of the guess map moves up onto the weight map
function flyUp(maps) {
  const from = maps.bottom.canvas
  const to = maps.top.canvas
  const a = from.getBoundingClientRect()
  const b = to.getBoundingClientRect()
  const ghost = document.createElement('canvas')
  ghost.width = from.width
  ghost.height = from.height
  ghost.getContext('2d').drawImage(from, 0, 0)
  ghost.style.cssText = 'position:fixed;z-index:60;image-rendering:pixelated;pointer-events:none;left:' + a.left + 'px;top:' + a.top +
    'px;width:' + a.width + 'px;height:' + a.height + 'px;transition:transform .6s var(--ease), opacity .6s var(--ease);' +
    'box-shadow:0 12px 40px rgba(0,0,0,.18);border-radius:2px'
  document.body.appendChild(ghost)
  requestAnimationFrame(() => {
    ghost.style.transform = 'translateY(' + (b.top - a.top) + 'px)'
  })
  setTimeout(() => {
    ghost.style.opacity = '0'
  }, 600)
  setTimeout(() => ghost.remove(), 1000)
}
