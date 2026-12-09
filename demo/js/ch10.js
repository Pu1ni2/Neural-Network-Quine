// Chapter 10: network A learns to output the weights of network B (replicate-other/).

chapter(10, {
  init(stage) {
    this.stage = stage
    this.target = decodeFloats(COPIER.target)
    this.copies = {}
    for (const lr of ['0.002', '0.0005']) {
      const c = COPIER.copies[lr]
      const all = decodeHalfs(c.pred)
      c.vectors = c.epochs.map((e, k) => all.subarray(k * 19885, (k + 1) * 19885))
      this.copies[lr] = c
    }
    this.sharp = this.copies['0.0005'].vectors[this.copies['0.0005'].vectors.length - 1]
    this.blurry = this.copies['0.002'].vectors[this.copies['0.002'].vectors.length - 1]
    this.buildDraw()
    this.buildUnits()
    this.buildCopy()
    this.buildTest()
    this.buildNoise()
  },

  step(n) {
    const scenes = ['draw', 'units', 'copy', 'copy', 'test', 'draw', 'noise']
    showScene(this.stage, scenes[n - 1])
    if (n === 1 || n === 6) this.setDrawMode(n === 6)
    if (n === 3) this.setCopyMode('slider')
    if (n === 4) this.setCopyMode('final')
  },

  // ---------- draw a digit ----------
  buildDraw() {
    const area = document.getElementById('drawArea')
    area.className = 'draw-area'
    const left = el('div', 'draw-left')
    area.appendChild(left)
    this.pad = drawPad(left, pixels => this.classify(pixels))
    const seen = el('div', 'seen')
    seen.innerHTML = '<div class="seen-label">What B sees, 28 &times; 28</div>'
    this.seen = cellCanvas(seen, 28, 28, 3)
    left.appendChild(seen)
    this.bars = el('div', 'bars-wrap')
    area.appendChild(this.bars)
    const foot = document.getElementById('drawFoot')
    foot.appendChild(button('Clear', 'reset', () => this.pad.clear(), true))
    foot.appendChild(button('Use a real test digit', 'bolt', () => this.randomDigit(), true))
    this.bOriginal = unpackB(this.target)
    this.bRebuilt = unpackB(this.sharp)
    this.classify(new Float32Array(784))
  },

  setDrawMode(both) {
    this.both = both
    document.getElementById('drawCaption').innerHTML = '<span class="live-tag">Live</span>' + (both
      ? 'The original B and the B rebuilt from A\'s copy (lr 0.0005, 300 epochs), on your digit'
      : 'Network B with its real weights, running in this page')
    this.classify(this.pad.digit())
  },

  async randomDigit() {
    const data = await loadMnist()
    const i = Math.floor(Math.random() * data.count)
    const pixels = new Float32Array(784)
    for (let k = 0; k < 784; k++) pixels[k] = data.images[i * 784 + k] / 255
    this.pad.show(pixels)
  },

  classify(pixels) {
    this.seen.draw(Array.from(pixels, v => -v), 1)
    const empty = pixels.every(v => v === 0)
    const nets = this.both ? [['Original B', this.bOriginal], ['B rebuilt from A\'s copy', this.bRebuilt]] : [['Network B', this.bOriginal]]
    let html = ''
    for (const [name, b] of nets) {
      const p = empty ? new Array(10).fill(0) : softmax(bForward(b, pixels, 0, 1))
      const best = empty ? -1 : argmax(p)
      html += '<div class="bars"><div class="bars-title">' + name + (best >= 0 ? ' says <b>' + best + '</b>' : '') + '</div>'
      for (let d = 0; d < 10; d++) {
        html += '<div class="bar-row' + (d === best ? ' best' : '') + '"><span>' + d + '</span><div class="bar-track"><div class="bar-fill" style="width:' +
          (p[d] * 100).toFixed(1) + '%"></div></div><span class="bar-num">' + (p[d] * 100).toFixed(0) + '%</span></div>'
      }
      html += '</div>'
    }
    this.bars.innerHTML = html
  },

  // ---------- B's hidden units as pictures ----------
  buildUnits() {
    const box = document.getElementById('unitsB')
    this.unitGrid(box, this.target, 3.4, 'B')
  },

  unitGrid(container, vector, scale, title) {
    const wrap = el('div', 'unit-wrap')
    if (title) wrap.appendChild(el('div', 'unit-title', title))
    const grid = el('div', 'unit-grid')
    wrap.appendChild(grid)
    container.appendChild(wrap)
    const tiles = []
    for (let u = 0; u < 25; u++) {
      const tile = cellCanvas(grid, 28, 28, scale)
      tile.addEventListener('mousemove', e => {
        const k = tile.cellAt(e)
        if (k < 0) return
        showCard(cardRows('Hidden unit ' + u + ', pixel (' + (k % 28) + ', ' + Math.floor(k / 28) + ')', [
          ['weight', fmt(wrap.vector[u * 784 + k], 4)], ['B\'s real weight', fmt(this.target[u * 784 + k], 4)]
        ], 'weight number ' + (u * 784 + k).toLocaleString() + ' of 19,885'), e)
      })
      tile.addEventListener('mouseleave', hideCard)
      tiles.push(tile)
    }
    wrap.show = v => {
      wrap.vector = v
      for (let u = 0; u < 25; u++) tiles[u].draw(v.subarray(u * 784, (u + 1) * 784), 0.25)
    }
    wrap.setTitle = t => { wrap.querySelector('.unit-title').innerHTML = t }
    wrap.show(vector)
    return wrap
  },

  // ---------- A's copy, epoch by epoch ----------
  buildCopy() {
    const view = document.getElementById('copyView')
    view.className = 'copy-view'
    this.gridB = this.unitGrid(view, this.target, 2.1, 'B, the target')
    this.gridA = this.unitGrid(view, this.blurry, 2.1, 'A\'s copy')
    this.gridC = this.unitGrid(view, this.sharp, 2.1, 'A\'s copy')
    const foot = document.getElementById('copyFoot')
    this.lr = '0.0005'
    this.copySeg = segmented([['0.002', 'lr 0.002 (paper)'], ['0.0005', 'lr 0.0005']], this.lr, lr => {
      this.lr = lr
      const c = this.copies[lr]
      this.epochSlider.input.max = c.epochs[c.epochs.length - 1]
      this.epochSlider.input.value = Math.min(Number(this.epochSlider.input.value), c.epochs[c.epochs.length - 1])
      this.epochSlider.update()
      this.showEpoch()
    })
    this.epochSlider = slider('epoch', 0, 300, 10, 300, v => String(v), () => this.showEpoch())
    this.copyStats = el('div', 'stats')
    this.sRel = stat('relative error')
    this.sAcc = stat('rebuilt B gets')
    this.copyStats.appendChild(this.sRel)
    this.copyStats.appendChild(this.sAcc)
    foot.appendChild(this.copySeg)
    foot.appendChild(this.epochSlider)
    foot.appendChild(el('div', 'spacer'))
    foot.appendChild(this.copyStats)
  },

  setCopyMode(mode) {
    this.copyMode = mode
    const foot = document.getElementById('copyFoot')
    if (mode === 'slider') {
      foot.style.visibility = 'visible'
      this.gridC.style.display = 'none'
      this.showEpoch()
    } else {
      foot.style.visibility = 'hidden'
      this.gridC.style.display = ''
      const a = this.copies['0.002']
      const b = this.copies['0.0005']
      this.gridA.show(this.blurry)
      this.gridA.setTitle('lr 0.002, 100 epochs <span class="soft">error ' + a.relative_error[a.relative_error.length - 1].toFixed(3) + '</span>')
      this.gridC.setTitle('lr 0.0005, 300 epochs <span class="soft">error ' + b.relative_error[b.relative_error.length - 1].toFixed(3) + '</span>')
      document.getElementById('copyCaption').innerHTML = 'B\'s 25 hidden units, and A\'s final copies at each learning rate'
    }
  },

  showEpoch() {
    const c = this.copies[this.lr]
    const e = Number(this.epochSlider.input.value)
    const k = c.epochs.indexOf(e)
    this.gridA.show(c.vectors[k])
    this.gridA.setTitle('A\'s copy, epoch ' + e)
    this.sRel.set(c.relative_error[k].toFixed(3))
    this.sAcc.set((c.accuracy[k] * 100).toFixed(1) + '%')
    document.getElementById('copyCaption').innerHTML = 'Our saved run, width 200, learning rate ' + this.lr +
      '. 1.0 relative error = no better than predicting 0'
  },

  // ---------- rebuild B and test it on 10,000 digits ----------
  buildTest() {
    const view = document.getElementById('testView')
    view.className = 'test-view'
    this.tests = [
      ['B, its real weights', this.target, COPIER.b.accuracy],
      ['B rebuilt from A\'s copy, lr 0.002 (paper), 100 epochs', this.blurry, this.copies['0.002'].accuracy.slice(-1)[0]],
      ['B rebuilt from A\'s copy, lr 0.0005, 300 epochs', this.sharp, this.copies['0.0005'].accuracy.slice(-1)[0]]
    ]
    this.testRows = this.tests.map(([name]) => {
      const row = el('div', 'test-row', '<div class="test-name">' + name + '</div><div class="test-track"><div class="test-fill"></div>' +
        '<span class="test-num">not tested yet</span></div><div class="test-status"></div>')
      view.appendChild(row)
      return row
    })
    view.appendChild(el('div', 'test-note', 'Guessing at random gets 10%. B with all weights set to 0 gets 9.8%.'))
    this.testBtn = button('Test all three on 10,000 digits', 'play', () => this.runTests())
    document.getElementById('testFoot').appendChild(this.testBtn)
  },

  async runTests() {
    this.testBtn.disabled = true
    for (let t = 0; t < this.tests.length; t++) {
      const row = this.testRows[t]
      const fill = row.querySelector('.test-fill')
      const num = row.querySelector('.test-num')
      const acc = await testB(this.tests[t][1], (done, correct) => {
        fill.style.width = (correct / 10000 * 100) + '%'
        num.textContent = done.toLocaleString() + ' digits, ' + correct.toLocaleString() + ' right'
      })
      num.innerHTML = '<b>' + (acc * 100).toFixed(1) + '%</b> right'
      fill.style.width = (acc * 100) + '%'
      row.querySelector('.test-status').innerHTML = status(acc > 0.9, acc > 0.9 ? 'works' : 'broken')
      row.classList.add(acc > 0.9 ? 'ok' : 'bad')
    }
    this.testBtn.disabled = false
  },

  // ---------- how much error B can take ----------
  buildNoise() {
    const chart = lineChart(document.getElementById('noiseChart'), {
      height: 420, xLog: true, xDomain: [0.001, 30], yDomain: [0, 1], xName: 'relative error',
      xLabel: 'relative error of the copy (log scale), 1.0 = no better than predicting 0', yLabel: 'accuracy on 10,000 test digits',
      yFormat: d3.format('.0%'), valueFormat: d3.format('.1%'), xFormat: '~g', margin: { right: 150 }
    })
    const noise = COPIER.noise.map(p => [p.level, p.accuracy])
    const a = this.copies['0.002']
    const b = this.copies['0.0005']
    const dotsA = a.epochs.map((e, k) => [a.relative_error[k], a.accuracy[k]]).filter(p => p[0] < 30).sort((x, y) => x[0] - y[0])
    const dotsB = b.epochs.map((e, k) => [b.relative_error[k], b.accuracy[k]]).filter(p => p[0] < 30).sort((x, y) => x[0] - y[0])
    chart.update([
      { id: 'noise', label: 'B + random noise', color: '#86868b', values: noise, width: 2.5 },
      { id: 'a', label: 'A\'s copies, lr 0.002', color: '#f47230', values: dotsA, dots: true, width: 0.01, end: false },
      { id: 'b', label: 'A\'s copies, lr 0.0005', color: '#257de0', values: dotsB, dots: true, width: 0.01, end: false }
    ], {
      notes: [
        { x: dotsA[0][0], y: dotsA[0][1], text: 'lr 0.002: far below the noise curve,\nB\'s signal is missing', dx: -30, dy: -110, anchor: 'end' },
        { x: dotsB[0][0], y: dotsB[0][1], text: 'lr 0.0005, 300 epochs: 92.7%', dx: 20, dy: 60, anchor: 'start' }
      ]
    })
    const keys = el('div', 'keys-row', '<span class="key"><i style="background:#86868b"></i>B with random noise</span>' +
      '<span class="key"><i class="dot-mark" style="background:#f47230"></i>A\'s copies, lr 0.002 (every 10 epochs)</span>' +
      '<span class="key"><i class="dot-mark" style="background:#257de0"></i>A\'s copies, lr 0.0005</span>')
    document.getElementById('noiseChart').appendChild(keys)
  }
})
