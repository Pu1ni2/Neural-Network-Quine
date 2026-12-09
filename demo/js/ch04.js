// Chapter 4: hill-climbing, random nudges that are kept only if they help (paper Figure 5).

chapter(4, {
  init(stage) {
    this.stage = stage
    this.start = 'scratch'
    this.sigma = 3e-5
    const live = document.getElementById('hillLive')
    live.className = 'hill-live'
    this.map = weightMap(live, { scale: 1.75, title: 'Weights θ' })
    this.counter = el('div', 'counter')
    live.appendChild(this.counter)
    const side = document.getElementById('hillChart')
    this.stats = el('div', 'stats')
    this.sEpoch = stat('Epoch')
    this.sLoss = stat('Loss')
    this.sKept = stat('Nudges kept')
    for (const s of [this.sEpoch, this.sLoss, this.sKept]) this.stats.appendChild(s)
    side.appendChild(this.stats)
    this.chart = lineChart(side, {
      height: 290, xName: 'epoch', xLabel: 'epoch', yLabel: 'loss', margin: { right: 150 }
    })
    const foot = document.getElementById('hillFoot')
    this.controls = el('div', 'controls')
    this.startSeg = segmented([['scratch', 'From the start'], ['adamax', 'From Adamax, 30 epochs']], this.start, v => {
      this.start = v
      this.reset()
    })
    this.playBtn = button('Play', 'play', () => this.toggle())
    this.resetBtn = button('Reset', 'reset', () => this.reset(), true)
    const steps = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    this.sigmaSlider = slider('σ', 0, 4, 1, 1, v => steps[v].toExponential(0).replace('e-', '×10⁻').replace('⁻5', '⁻⁵').replace('⁻4', '⁻⁴').replace('⁻3', '⁻³'), v => {
      this.sigma = steps[v]
      this.trainer.sigma = this.sigma
    })
    for (const c of [this.startSeg, this.playBtn, this.resetBtn, this.sigmaSlider]) this.controls.appendChild(c)
    foot.appendChild(this.controls)
    this.loop = makeLoop(() => this.frame())
    this.reset()
  },

  reset() {
    this.loop.stop()
    this.net = paperQuine()
    if (this.start === 'adamax') this.net.theta.set(decodeFloats(WEIGHTS.adamax30))
    this.trainer = makeTrainer(this.net, 'adamax', { sigma: this.sigma })
    this.measurer = makeMeasurer(this.net)
    const pred = savedGuesses(this.start === 'adamax' ? 'adamax30' : 'start')
    this.history = [[0, metrics(this.net.theta, pred).loss]]
    this.refresh()
  },

  toggle() {
    if (this.loop.running) this.loop.stop()
    else this.loop.start()
    this.refresh()
  },

  frame() {
    const t0 = performance.now()
    if (this.measurer.busy) this.measurer.work(5)
    const ended = runFor(14 - (performance.now() - t0), () => hillStep(this.trainer))
    if (ended) {
      const epoch = this.trainer.epoch
      while (this.measurer.busy) this.measurer.work(50)
      this.measurer.start(this.net.theta, m => {
        this.history.push([epoch, m.loss])
        this.refresh()
      })
    }
    const now = performance.now()
    if (!this.lastDraw || now - this.lastDraw > 150) {
      this.lastDraw = now
      this.map.draw(this.net.theta, 0.1)
      this.showCounter()
    }
  },

  showCounter() {
    const t = this.trainer
    const share = t.tried ? t.kept / t.tried : 0
    this.counter.innerHTML = '<div class="counter-big">' + t.kept.toLocaleString() + '<span> of ' + t.tried.toLocaleString() + '</span></div>' +
      '<div class="counter-sub">random nudges kept (' + (share * 100).toFixed(0) + '%)</div>' +
      '<div class="counter-bar"><div style="width:' + (share * 100).toFixed(1) + '%"></div></div>'
    this.sKept.set((share * 100).toFixed(0) + '%')
    this.sEpoch.set(String(t.epoch))
  },

  refresh() {
    const v = this.view
    const running = this.loop.running
    setButton(this.playBtn, running ? 'Pause' : 'Play', running ? 'pause' : 'play')
    this.controls.style.visibility = v === 'live' ? 'visible' : 'hidden'
    // the saved runs have no weights to show, so the chart gets the whole width
    document.getElementById('hillLive').style.display = v === 'live' ? '' : 'none'
    this.stage.querySelector('.hill-body').classList.toggle('wide', v !== 'live')
    const caption = document.getElementById('hillCaption')
    let series
    let notes = []
    if (v === 'live') {
      caption.innerHTML = '<span class="live-tag' + (running ? ' running' : '') + '">Live</span>Hill-climbing in this page, ' +
        (this.start === 'adamax' ? 'starting from our saved Adamax network' : 'from the same start as our PyTorch runs')
      this.map.draw(this.net.theta, 0.1)
      this.showCounter()
      const last = this.history[this.history.length - 1]
      this.sLoss.set(fmtNum(last[1], 2))
      const saved = this.start === 'adamax' ? RUNS.hill_from_adamax : RUNS.hill_scratch
      series = [
        { id: 'saved', label: 'PyTorch', color: '#86868b', dashed: true, values: points(saved, 'loss').filter(p => p[0] <= Math.max(30, last[0] + 10)) },
        { id: 'live', label: 'Live', color: '#1d1d1f', dots: true, values: this.history.slice() }
      ]
      this.chart.opts.xDomain = [0, Math.max(30, last[0] + 10)]
      this.chart.opts.yDomain = null
    } else if (v === 'long') {
      caption.innerHTML = 'Our saved PyTorch run: 1,000 epochs of hill-climbing from the start, σ = 3×10⁻⁵'
      series = [{ id: 'h', label: 'Hill-climbing', color: '#257de0', values: points(RUNS.hill_scratch, 'loss') }]
      notes = [{ x: 130, y: RUNS.hill_scratch.loss[13], text: 'best: 72.8 at epoch 130', dx: 60, dy: -50, anchor: 'start' }]
      this.chart.opts.xDomain = [0, 1000]
      this.chart.opts.yDomain = [0, 130]
      this.sEpoch.set('1,000')
      this.sLoss.set(fmtNum(RUNS.hill_scratch.loss[100], 2))
      this.sKept.set('&ndash;')
    } else {
      caption.innerHTML = 'Our saved PyTorch runs: 100 epochs of hill-climbing from a trained network'
      series = [
        { id: 's', label: 'from SGD', color: '#257de0', values: points(RUNS.hill_from_sgd, 'loss') },
        { id: 'a', label: 'from Adamax', color: '#ee7fac', values: points(RUNS.hill_from_adamax, 'loss') }
      ]
      notes = [{ x: 0, y: RUNS.hill_from_sgd.loss[0], text: 'both end higher than they started', dx: 40, dy: 34, anchor: 'start' }]
      this.chart.opts.xDomain = [0, 100]
      this.chart.opts.yDomain = [0, 80]
      this.sEpoch.set('100')
      this.sLoss.set(fmtNum(RUNS.hill_from_sgd.loss[10], 2) + '<small>from SGD</small>')
      this.sKept.set('&ndash;')
    }
    this.chart.update(series, { notes })
  },

  step(n) {
    showScene(this.stage, 'hill')
    this.view = ['live', 'long', 'trained'][n - 1]
    if (this.view !== 'live' && this.loop.running) this.loop.stop()
    this.refresh()
  },

  leave() {
    if (this.loop.running) {
      this.loop.stop()
      this.refresh()
    }
  }
})
