// Chapter 9 (new): a real quine repairs itself. Each damaged weight is replaced by the
// network's own guess for it, round after round. The healthy weights stay as they are.

chapter(9, {
  init(stage) {
    this.stage = stage
    const lq = makeLinearQuine(100, 0.1)
    const alpha = exactAlpha(lq.P, 100)
    // S in full float64 at the exact alpha, so S v = v holds to ~1e-20
    for (let i = 0; i < lq.S.length; i++) lq.S[i] = selu(alpha * lq.P[i])
    lq.alpha = alpha
    this.lq = lq
    this.v = exactQuine(lq, decodeFloats(WEIGHTS.onelayer_100_exact_relative))
    this.vv = 0
    for (const x of this.v) this.vv += x * x
    this.sd = Math.sqrt(this.vv / 100)
    this.seed = 1
    this.k = 0
    this.buildRepair()
    this.buildRate()
    this.buildPaper()
    this.newPattern()
  },

  step(n) {
    showScene(this.stage, ['repair', 'repair', 'repair', 'rate', 'paper'][n - 1])
    if (n <= 3) {
      this.controls.style.visibility = n === 1 ? 'hidden' : 'visible'
      if (n === 1 && this.k !== 0) this.setK(0)
      if (n > 1 && this.k === 0) this.setK(8)
    }
    if (n === 4) this.startRate()
    if (n === 5 && !this.paperDone) this.paperRepair()
  },

  leave() {
    clearInterval(this.timer)
    if (this.state === 'running') this.state = 'damaged'
  },

  // ---------- the 10 x 10 grid of weights ----------
  buildRepair() {
    const grid = document.getElementById('repairGrid')
    grid.className = 'cells'
    this.cells = []
    for (let c = 0; c < 100; c++) {
      const cell = el('div', 'cell')
      cell.addEventListener('mousemove', e => {
        const guess = linearPredict(this.lq, this.w, c)
        showCard(cardRows('Weight ' + c, [
          ['now', fmt(this.w[c], 4)],
          ['original', fmt(this.v[c], 4)],
          ['network\'s guess', fmt(guess, 4)]
        ], 'guess = (S w)<sub>' + c + '</sub>'), e)
      })
      cell.addEventListener('mouseleave', hideCard)
      grid.appendChild(cell)
      this.cells.push(cell)
    }
    const side = document.getElementById('repairChart')
    this.stats = el('div', 'stats')
    this.sK = stat('Damaged weights')
    this.sRound = stat('Repair round')
    this.sErr = stat('Error vs. original')
    this.stats.append(this.sK, this.sRound, this.sErr)
    side.appendChild(this.stats)
    this.chart = lineChart(side, {
      height: 280, yLog: true, xDomain: [0, 30], yDomain: [1e-16, 1e4], xName: 'round', xLabel: 'repair round',
      yLabel: 'error ‖w − original‖² / ‖original‖²', margin: { right: 40 }, numbers: false
    })
    this.result = el('div', 'repair-result')
    side.appendChild(this.result)
    const foot = document.getElementById('repairFoot')
    this.controls = el('div', 'controls')
    this.kSlider = slider('Damage', 0, 50, 1, 0, v => v + ' of 100', v => this.setK(v))
    this.repairBtn = button('Repair', 'repair', () => this.repair())
    this.newBtn = button('New damage', 'reset', () => {
      this.seed += 1
      this.newPattern()
    }, true)
    this.controls.append(this.kSlider, this.repairBtn, this.newBtn)
    foot.appendChild(this.controls)
  },

  setK(k) {
    this.k = k
    this.kSlider.input.value = k
    this.kSlider.update()
    this.damage()
  },

  // which weights get damaged first, and the random numbers they get
  newPattern() {
    const rnd = makeRandom(this.seed * 7919)
    this.order = []
    for (let i = 0; i < 100; i++) this.order.push(i)
    for (let i = 99; i > 0; i--) {
      const j = Math.floor(rnd.next() * (i + 1))
      const t = this.order[i]
      this.order[i] = this.order[j]
      this.order[j] = t
    }
    this.noise = new Float64Array(100)
    for (let i = 0; i < 100; i++) this.noise[i] = rnd.normal() * this.sd
    this.damage()
  },

  damage() {
    clearInterval(this.timer)
    this.w = Float64Array.from(this.v)
    this.D = this.order.slice(0, this.k)
    for (const c of this.D) this.w[c] = this.noise[c]
    this.round = 0
    this.log = [[0, Math.max(this.error(), 1e-30)]]
    this.state = 'damaged'
    this.draw()
  },

  error() {
    let e = 0
    for (let c = 0; c < 100; c++) e += (this.w[c] - this.v[c]) ** 2
    return e / this.vv
  },

  // one round: every damaged weight becomes the network's guess for it (all at once)
  repairRound() {
    const guess = this.D.map(c => linearPredict(this.lq, this.w, c))
    this.D.forEach((c, i) => { this.w[c] = guess[i] })
    this.round += 1
    this.log.push([this.round, Math.max(this.error(), 1e-30)])
  },

  repair() {
    if (this.state !== 'damaged') this.damage()
    if (!this.k) return
    this.state = 'running'
    clearInterval(this.timer)
    this.timer = setInterval(() => {
      const count = this.round < 12 ? 1 : 3
      for (let i = 0; i < count; i++) this.repairRound()
      const e = this.error()
      if (e < 1e-16 || e > 1e4 || this.round >= 150) {
        this.state = e < 1e-10 ? 'healed' : 'broken'
        clearInterval(this.timer)
      }
      this.draw()
    }, 80)
  },

  draw() {
    const hurt = new Set(this.D)
    for (let c = 0; c < 100; c++) {
      const cell = this.cells[c]
      cell.style.background = divergingColor(this.w[c], 0.4)
      cell.classList.toggle('hurt', hurt.has(c))
      cell.classList.toggle('healed', hurt.has(c) && this.state === 'healed')
      cell.classList.toggle('broken', hurt.has(c) && this.state === 'broken')
    }
    const e = this.error()
    this.sK.set(this.k + '<small>of 100</small>')
    this.sRound.set(String(this.round))
    this.sErr.set(this.k ? (e < 1e-16 ? '&lt; 10⁻¹⁶' : e.toExponential(1)) : '0')
    this.chart.opts.xDomain = [0, Math.max(30, this.round)]
    const color = this.state === 'healed' ? '#0aac23' : this.state === 'broken' ? '#dc3c3d' : '#1d1d1f'
    this.chart.update(this.k ? [{ id: 'e', label: 'error', color, values: this.log, dots: this.log.length < 40, end: false }] : [])
    if (this.state === 'healed') this.result.innerHTML = status(true, 'Healed: every damaged weight is back, in ' + this.round + ' rounds.')
    else if (this.state === 'broken') this.result.innerHTML = status(false, 'The error grows each round. This much damage can\'t heal.')
    else if (this.k) this.result.innerHTML = '<span class="soft">' + this.k + ' weights overwritten with random numbers. Press Repair.</span>'
    else this.result.innerHTML = '<span class="soft">No damage: the output equals the weights.</span>'
    document.getElementById('repairCaption').innerHTML = '<span class="live-tag' + (this.state === 'running' ? ' running' : '') + '">Live</span>' +
      'The exact one-layer quine, n = 100, &alpha; = ' + this.lq.alpha.toFixed(4) + '. Each square is one weight.'
  },

  // ---------- how often does it heal? ----------
  buildRate() {
    this.rateChart = lineChart(document.getElementById('repairRate'), {
      height: 360, xDomain: [0, 50], yDomain: [0, 100], xName: 'k', xLabel: 'damaged weights k, of 100',
      yLabel: 'damage patterns that healed', yFormat: v => v + '%', valueFormat: v => v.toFixed(0) + '%', margin: { right: 60 }
    })
  },

  // a fresh damage pattern of k weights. returns true if repair brings it back
  trialHeals(k, rnd) {
    const order = []
    for (let i = 0; i < 100; i++) order.push(i)
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(rnd.next() * (100 - i))
      const t = order[i]
      order[i] = order[j]
      order[j] = t
    }
    const D = order.slice(0, k)
    const w = Float64Array.from(this.v)
    for (const c of D) w[c] = rnd.normal() * this.sd
    const guess = new Float64Array(k)
    let e = 0
    for (let round = 0; round < 300; round++) {
      for (let i = 0; i < k; i++) guess[i] = linearPredict(this.lq, w, D[i])
      e = 0
      for (let i = 0; i < k; i++) {
        w[D[i]] = guess[i]
        e += (guess[i] - this.v[D[i]]) ** 2
      }
      e /= this.vv
      if (e < 1e-16) return true
      if (e > 1e6) return false
    }
    return e < 1e-12
  },

  startRate() {
    if (this.rateStarted) return
    this.rateStarted = true
    const ks = []
    for (let k = 0; k <= 50; k += 2) ks.push(k)
    const results = []
    const rnd = makeRandom(2024)
    let ki = 0
    let tries = 0
    let healed = 0
    const loop = makeLoop(() => {
      const t0 = performance.now()
      while (ki < ks.length && performance.now() - t0 < 12) {
        if (this.trialHeals(ks[ki], rnd)) healed += 1
        tries += 1
        if (tries === 200) {
          results.push([ks[ki], healed / 2])
          ki += 1
          tries = 0
          healed = 0
        }
      }
      this.drawRate(results, ki >= ks.length)
      if (ki >= ks.length) return false
    })
    loop.start()
  },

  drawRate(results, done) {
    let notes = []
    if (done) {
      // where half of the patterns heal
      for (let i = 1; i < results.length; i++) {
        const [k0, r0] = results[i - 1]
        const [k1, r1] = results[i]
        if (r0 >= 50 && r1 < 50) {
          const half = k0 + (r0 - 50) / (r0 - r1) * (k1 - k0)
          notes = [{ x: half, y: 50, text: 'half heal at k ≈ ' + half.toFixed(0), dx: 40, dy: -40, anchor: 'start' }]
          break
        }
      }
      let all = 0
      while (all + 1 < results.length && results[all + 1][1] === 100) all += 1
      let none = results.length - 1
      while (none - 1 >= 0 && results[none - 1][1] === 0) none -= 1
      document.getElementById('repairText').innerHTML = 'In this page, up to <b>' + results[all][0] + '</b> damaged weights healed in all 200 tries, and from <b>' +
        results[none][0] + '</b> on, none did. Each round multiplies the error by the damaged part of S. If that part shrinks vectors, the error goes to 0. If not, it grows.'
    }
    this.rateChart.update([{ id: 'r', label: 'healed', color: '#1d1d1f', values: results, dots: true, end: false }], { notes })
  },

  // ---------- the paper's network, damaged the same way ----------
  buildPaper() {
    const box = document.getElementById('paperRepair')
    box.className = 'paper-body'
    const maps = el('div', 'map-stack')
    box.appendChild(maps)
    this.block = []
    for (let r = 30; r < 70; r++) for (let c = 25; c < 75; c++) this.block.push(r * 100 + c)
    this.pMaps = ['Damaged: 2,000 weights of W1 overwritten', 'After repair'].map(title => {
      const map = weightMap(maps, {
        scale: 1.9, title, hover: c => cardRows('Weight ' + c, [['now', fmt(map.values[c], 4)], ['before damage', fmt(this.pOriginal[c], 4)]])
      })
      const ring = el('div', 'block-ring')
      ring.style.left = 25 * 1.9 - 3 + 'px'
      ring.style.top = 30 * 1.9 - 3 + 'px'
      ring.style.width = 50 * 1.9 + 6 + 'px'
      ring.style.height = 40 * 1.9 + 6 + 'px'
      map.canvas.parentNode.appendChild(ring)
      return map
    })
    const side = el('div', 'paper-side')
    box.appendChild(side)
    this.pErr = stat('Block vs. before damage, relative error')
    this.pSize = stat('Average size in the block')
    this.pRound = stat('Repair round')
    this.pResult = el('div', 'repair-result')
    side.append(this.pRound, this.pErr, this.pSize, this.pResult)
    document.getElementById('paperRepairFoot').appendChild(button('Damage and repair again', 'repair', () => {
      this.paperSeed = (this.paperSeed || 3) + 1
      this.paperRepair()
    }, true))
    document.getElementById('paperRepairCaption').innerHTML = '<span class="live-tag">Live</span>' +
      'Our saved Adamax network (paper design, 100 epochs), repaired in this page'
  },

  paperRepair() {
    this.paperDone = true
    if (!this.pNet) {
      this.pNet = paperQuine()
      this.pOriginal = decodeFloats(WEIGHTS.adamax100)
    }
    const theta = this.pOriginal.slice()
    const rnd = makeRandom(this.paperSeed || 3)
    const sd = std(this.pOriginal)
    for (const c of this.block) theta[c] = rnd.normal() * sd
    this.pMaps[0].draw(theta.slice(), 0.1)
    this.pMaps[1].draw(theta, 0.1)
    let before = 0
    for (const c of this.block) before += Math.abs(this.pOriginal[c])
    before /= this.block.length
    const cache = makeCache(100)
    let round = 0
    const show = () => {
      let e = 0
      let o = 0
      let size = 0
      for (const c of this.block) {
        e += (theta[c] - this.pOriginal[c]) ** 2
        o += this.pOriginal[c] ** 2
        size += Math.abs(theta[c])
      }
      this.pRound.set(String(round))
      this.pErr.set((e / o).toFixed(3) + '<small>1 = same as all 0</small>')
      this.pSize.set((size / this.block.length).toFixed(4) + '<small>was ' + before.toFixed(4) + '</small>')
      this.pResult.innerHTML = round ? status(false, 'The holes fill with about 0, not with the old weights.') :
        '<span class="soft">Repairing&hellip;</span>'
    }
    show()
    clearInterval(this.timer)
    this.timer = setInterval(() => {
      const guess = this.block.map(c => forward(this.pNet, theta, c, cache))
      this.block.forEach((c, i) => { theta[c] = guess[i] })
      round += 1
      this.pMaps[1].draw(theta, 0.1)
      show()
      if (round >= 5) clearInterval(this.timer)
    }, 220)
  }
})
