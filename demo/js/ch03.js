// Chapter 3: training with gradients, live and from our saved runs (paper Figure 4).

const OPT_NAMES = ['sgd', 'momentum', 'adam', 'adagrad', 'adamax', 'rmsprop']

chapter(3, {
  init(stage) {
    this.stage = stage
    this.optName = 'adamax'
    this.view = 'live'
    this.maps = mapPair(document.getElementById('trainMaps'), 1.75)
    const side = document.getElementById('trainChart')
    this.formula = el('div', 'formula', 'L = &Sigma;<sub>c</sub> ( f(c) &minus; &theta;<sub>c</sub> )&sup2;' +
      '<div class="formula-sub">added up over all 20,100 weights. &theta; is frozen during each epoch.</div>' +
      '<div class="formula-now">Untrained network: <b id="lossNow"></b></div>')
    side.appendChild(this.formula)
    this.stats = el('div', 'stats')
    this.sEpoch = stat('Epoch')
    this.sLoss = stat('Loss')
    this.sTorch = stat('PyTorch, same epoch')
    this.sQ = stat('Score Q')
    for (const s of [this.sEpoch, this.sLoss, this.sTorch, this.sQ]) this.stats.appendChild(s)
    side.appendChild(this.stats)
    this.chart = lineChart(side, {
      height: 290, yLog: true, yDomain: [10, 1000], xDomain: [0, 30], xName: 'epoch', xLabel: 'epoch',
      yLabel: 'loss, log scale', margin: { right: 124 }
    })

    this.controls = el('div', 'controls')
    this.seg = segmented(OPT_NAMES.map(n => [n, SERIES[n].label, SERIES[n].color]), this.optName, n => {
      this.optName = n
      this.reset()
    })
    this.playBtn = button('Play', 'play', () => this.toggle())
    this.stepBtn = button('One epoch', 'step', () => this.oneEpoch(), true)
    this.resetBtn = button('Reset', 'reset', () => this.reset(), true)
    this.lrText = el('span', 'field')
    for (const c of [this.seg, this.playBtn, this.stepBtn, this.resetBtn, this.lrText]) this.controls.appendChild(c)
    document.getElementById('trainFoot').appendChild(this.controls)

    this.loop = makeLoop(() => this.frame())
    this.reset()
  },

  reset() {
    this.loop.stop()
    this.net = paperQuine()
    this.trainer = makeTrainer(this.net, this.optName)
    this.measurer = makeMeasurer(this.net)
    this.history = []
    this.stopAt = null
    this.lrText.innerHTML = 'learning rate <output>' + DEFAULT_LR[this.optName] + '</output>'
    const pred = predictAll(this.net)
    this.measured(0, metrics(this.net.theta, pred), pred)
  },

  measured(epoch, m, pred) {
    this.history.push([epoch, m.loss, m])
    this.lastPred = pred
    this.refresh()
  },

  toggle() {
    if (this.loop.running) {
      this.loop.stop()
    } else {
      this.stopAt = null
      this.loop.start()
    }
    this.refresh()
  },

  oneEpoch() {
    this.stopAt = this.trainer.epoch + 1
    this.loop.start()
    this.refresh()
  },

  frame() {
    const t0 = performance.now()
    if (this.measurer.busy) this.measurer.work(5)
    if (this.stopAt === null || this.trainer.epoch < this.stopAt) {
      const ended = runFor(14 - (performance.now() - t0), () => trainStep(this.trainer))
      if (ended) {
        const epoch = this.trainer.epoch
        while (this.measurer.busy) this.measurer.work(50)
        this.measurer.start(this.net.theta, (m, pred) => this.measured(epoch, m, pred))
      }
    }
    const now = performance.now()
    if (!this.lastDraw || now - this.lastDraw > 120) {
      this.lastDraw = now
      if (this.view !== 'saved100') this.maps.show(this.net.theta)
      if (this.view !== 'saved100') this.sEpoch.set(String(this.trainer.epoch))
    }
    const diverged = !isFinite(this.net.theta[0])
    if (diverged || (this.stopAt !== null && this.trainer.epoch >= this.stopAt && !this.measurer.busy)) {
      this.loop.stop()
      this.refresh()
      return false
    }
  },

  refresh() {
    const v = this.view
    const running = this.loop.running
    setButton(this.playBtn, running ? 'Pause' : 'Play', running ? 'pause' : 'play')
    document.getElementById('trainCaption').innerHTML = '<span class="live-tag' + (running ? ' running' : '') + '">Live</span>' +
      (v === 'saved100' ? 'Our saved PyTorch run: Adamax, 100 epochs. The guesses are made in this page.' :
        SERIES[this.optName].label + ' training in this page, from the same start as our PyTorch runs')
    this.formula.style.display = v === 'formula' ? '' : 'none'
    this.chart.box.style.display = v === 'formula' ? 'none' : ''
    this.stats.style.display = v === 'formula' ? 'none' : ''
    this.controls.style.visibility = v === 'formula' || v === 'saved100' ? 'hidden' : 'visible'
    document.getElementById('lossNow').textContent = fmtNum(this.history[0][1], 2)

    const last = this.history[this.history.length - 1]
    if (v === 'saved100') {
      if (!this.saved) {
        const theta = decodeFloats(WEIGHTS.adamax100)
        const pred = predictAll(this.net, theta)
        this.saved = { theta, pred, m: metrics(theta, pred) }
      }
      this.maps.show(this.saved.theta, this.saved.pred)
      this.sEpoch.set('100')
      this.sLoss.set(fmtNum(this.saved.m.loss, 2) + '<small>this page</small>')
      this.sTorch.set(fmtNum(RUNS.adamax_long.loss[100], 2))
      this.sQ.set(this.saved.m.quotient.toFixed(2))
    } else {
      this.maps.show(this.net.theta, this.lastPred)
      if (!running) this.sEpoch.set(String(last[0]))
      this.sLoss.set(fmtNum(last[1], 2))
      this.sQ.set(last[2].quotient.toFixed(2))
      const torch = RUNS.opt[this.optName].loss
      this.sTorch.set(last[0] < torch.length && torch[last[0]] !== null ? fmtNum(torch[last[0]], 2) : '&ndash;')
    }

    const live = {
      id: 'live', label: 'Live', color: SERIES[this.optName].color, dots: true,
      values: this.history.map(h => [h[0], Math.min(h[1], 1e6)])
    }
    let series
    let notes = []
    let xMax = Math.max(30, last[0])
    if (v === 'six') {
      series = OPT_NAMES.map(n => ({ id: n, label: SERIES[n].label, color: SERIES[n].color, values: points(RUNS.opt[n], 'loss') }))
      if (this.history.length > 1) series.push(Object.assign(live, { label: 'Live', color: '#1d1d1f', dashed: true, dots: false }))
      notes = [{ x: 7, y: RUNS.opt.adagrad.loss[7], text: 'Adagrad turns back up', dx: 40, dy: -54, anchor: 'start' }]
    } else if (v === 'saved100') {
      series = [{ id: 'a100', label: 'Adamax', color: SERIES.adamax.color, values: points(RUNS.adamax_long, 'loss') }]
      notes = [{ x: 0, y: RUNS.adamax_long.loss[0], text: 'start 124.7 (paper: 90.16)', dx: 30, dy: -6, anchor: 'start' }]
      xMax = 100
    } else {
      series = [{ id: 'torch', label: 'PyTorch', color: '#86868b', values: points(RUNS.opt[this.optName], 'loss'), dashed: true }, live]
    }
    this.chart.opts.xDomain = [0, xMax]
    this.chart.opts.yDomain = v === 'saved100' ? [20, 200] : [10, 1000]
    this.chart.update(series, { notes })
  },

  step(n) {
    showScene(this.stage, 'train')
    this.view = ['formula', 'live', 'six', 'saved100'][n - 1]
    if (this.view === 'saved100' && this.loop.running) this.loop.stop()
    this.refresh()
  },

  leave() {
    if (this.loop.running) {
      this.loop.stop()
      this.refresh()
    }
  }
})
