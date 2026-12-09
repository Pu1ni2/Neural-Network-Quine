// Chapter 8: the math of a one-layer quine, f = S w with S = SELU(alpha P).

// a 2 x 2 example for the picture
const P2 = [1.2, 0.5, 0.9, -0.4]

function s2(alpha) {
  return P2.map(p => selu(alpha * p))
}

// smallest singular value squared of [[a, b], [c, d]]: the best relative error a 2 x 2 S allows
function minSingular2(a, b, c, d) {
  const t = a * a + b * b + c * c + d * d
  const det = a * d - b * c
  return (t - Math.sqrt(Math.max(0, t * t - 4 * det * det))) / 2
}

// det values go from 1e-1 to 1e35, so the chart uses sign * log10(1 + |det|)
function signedLog(sign, log) {
  const v = log > 15 ? log : Math.log10(1 + Math.pow(10, log))
  return sign * v
}

// average in log space over the last k points, so the noisy curves are easier to read
function smoothLog(values, k) {
  const out = []
  for (let i = 0; i < values.length; i++) {
    let sum = 0
    let count = 0
    for (let j = Math.max(0, i - k + 1); j <= i; j++) {
      sum += Math.log10(Math.max(values[j][1], 1e-12))
      count += 1
    }
    out.push([values[i][0], Math.pow(10, sum / count)])
  }
  return out
}

function powerText(v) {
  if (v === 0) return '0'
  const sup = '⁰¹²³⁴⁵⁶⁷⁸⁹'
  const digits = String(Math.abs(v)).split('').map(d => sup[Number(d)]).join('')
  return (v > 0 ? '+' : '−') + '10' + digits
}

chapter(8, {
  init(stage) {
    this.stage = stage
    this.alpha30 = exactAlpha(makeLinearQuine(30, 0.1).P, 30)
    this.buildMatrix()
    this.buildPlane()
    this.buildAlpha()
    this.buildRace()
    this.buildSizes()
  },

  step(n) {
    showScene(this.stage, ['matrix', 'plane', 'alpha', 'race', 'sizes'][n - 1])
    if (n === 3 && !this.scanned) this.scan()
    if (n !== 4 && this.loop.running) this.toggleRace()
  },

  leave() {
    if (this.loop.running) this.toggleRace()
  },

  // ---------- S w = w, drawn ----------
  buildMatrix() {
    const lq = makeLinearQuine(30, this.alpha30)
    const w = decodeFloats(WEIGHTS.onelayer_30_exact_relative)
    const f = new Float64Array(30)
    for (let c = 0; c < 30; c++) f[c] = linearPredict(lq, w, c)
    const box = document.getElementById('matrixEq')
    box.className = 'matrix-eq'
    const part = (title, sub, cols, values) => {
      const p = el('div', 'mx-part')
      const c = cellCanvas(p, cols, 30, 10)
      if (cols === 1) c.style.width = '26px'
      c.draw(values, 0.3)
      c.addEventListener('mousemove', e => {
        const k = c.cellAt(e)
        if (k < 0) return hideCard()
        const where = cols > 1 ? 'row ' + Math.floor(k / cols) + ', column ' + (k % cols) : 'number ' + k
        showCard(cardRows(title, [[where, fmt(values[k], 4)]]), e)
      })
      c.addEventListener('mouseleave', hideCard)
      p.appendChild(el('div', 'mx-title', title))
      p.appendChild(el('div', 'mx-sub', sub))
      box.appendChild(p)
    }
    part('S', 'SELU(&alpha;P), fixed', 30, lq.S)
    box.appendChild(el('div', 'mx-op', '&times;'))
    part('w', 'the weights', 1, w)
    box.appendChild(el('div', 'mx-op', '='))
    part('S w', 'the output', 1, f)
    box.appendChild(el('div', 'mx-op', '='))
    part('w', 'the weights', 1, w)
    const rel = linearRelError(lq, w)
    box.parentNode.appendChild(el('div', 'mx-note', 'Weights from our PyTorch run with the relative loss, &alpha; = ' +
      this.alpha30.toFixed(4) + '. The output misses the weights by a relative error of <b>' + rel.toExponential(1) + '</b>.'))
  },

  // ---------- the two-weight picture ----------
  buildPlane() {
    const size = 440
    const lim = 1.25
    const box = document.getElementById('plane')
    box.className = 'plane-wrap'
    const svg = d3.select(box).append('svg').attr('width', size + 50).attr('height', size + 66)
    svg.append('defs').html(
      '<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">' +
      '<path d="M0 0L10 5L0 10z" fill="#1d1d1f"/></marker>' +
      '<marker id="ahs" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">' +
      '<path d="M0 0L10 5L0 10z" fill="#aeaeb2"/></marker>')
    const g = svg.append('g').attr('transform', 'translate(42,26)')
    const x = d3.scaleLinear().domain([-lim, lim]).range([0, size])
    const y = d3.scaleLinear().domain([-lim, lim]).range([size, 0])
    const back = g.append('rect').attr('width', size).attr('height', size).attr('fill', 'transparent')
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-size).tickFormat(''))
    g.append('g').attr('class', 'grid').attr('transform', 'translate(0,' + size + ')').call(d3.axisBottom(x).ticks(5).tickSize(-size).tickFormat(''))
    g.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + size + ')').call(d3.axisBottom(x).ticks(5).tickSizeOuter(0))
    g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5).tickSize(0).tickPadding(8)).call(a => a.select('.domain').remove())
    g.append('text').attr('class', 'axis-label').attr('x', size).attr('y', size + 34).attr('text-anchor', 'end').text('weight w₁')
    g.append('text').attr('class', 'axis-label').attr('x', -34).attr('y', -12).text('weight w₂')
    const field = g.append('g').style('pointer-events', 'none')
    const eigen = g.append('line').attr('stroke', '#257de0').attr('stroke-width', 2.5).attr('stroke-dasharray', '7 5')
      .style('pointer-events', 'none')
    const eigenText = g.append('text').attr('class', 'note-label')
    const arrow = g.append('line').attr('stroke', '#1d1d1f').attr('stroke-width', 2).attr('marker-end', 'url(#ah)')
      .style('pointer-events', 'none')
    const out = g.append('circle').attr('r', 6).attr('fill', '#fff').attr('stroke', '#1d1d1f').attr('stroke-width', 2)
      .style('pointer-events', 'none')
    const outText = g.append('text').attr('class', 'end-label')
    const dot = g.append('circle').attr('r', 9).attr('fill', '#1d1d1f').attr('stroke', '#fff').attr('stroke-width', 2.5)
      .style('cursor', 'grab')
    const dotText = g.append('text').attr('class', 'end-label').style('pointer-events', 'none')
    const side = el('div', 'plane-side')
    box.appendChild(side)
    const lamStat = stat('On the blue line, S w = &lambda; w')
    const relStat = stat('This w, relative error')
    const bestStat = stat('Best possible at this &alpha;')
    const note = el('div', 'plane-note')
    side.append(lamStat, relStat, bestStat, note)

    let w = [0.8, 0.45]
    let alpha = 0.3
    const exact = exactAlpha(Float64Array.from(P2), 2)
    const spacing = lim / 5.5

    const draw = () => {
      const S = s2(alpha)
      const move = p => [S[0] * p[0] + S[1] * p[1] - p[0], S[2] * p[0] + S[3] * p[1] - p[1]]
      // gray arrows: which way S pushes each point, scaled so they don't overlap
      const grid = []
      let longest = 0
      for (let i = -5; i <= 5; i++) {
        for (let j = -5; j <= 5; j++) {
          const p = [i * spacing, j * spacing]
          const d = move(p)
          longest = Math.max(longest, Math.hypot(d[0], d[1]))
          grid.push([p, d])
        }
      }
      const k = 0.8 * spacing / longest
      field.selectAll('*').remove()
      for (const [p, d] of grid) {
        const px = Math.hypot(d[0], d[1]) * k * size / (2 * lim)
        if (px < 5) {
          field.append('circle').attr('cx', x(p[0])).attr('cy', y(p[1])).attr('r', 1.6).attr('fill', '#aeaeb2')
          continue
        }
        field.append('line').attr('x1', x(p[0])).attr('y1', y(p[1])).attr('x2', x(p[0] + d[0] * k)).attr('y2', y(p[1] + d[1] * k))
          .attr('stroke', '#aeaeb2').attr('stroke-width', 1.2).attr('marker-end', 'url(#ahs)')
      }
      // the eigenvector of S whose eigenvalue is closest to 1
      const tr = S[0] + S[3]
      const det = S[0] * S[3] - S[1] * S[2]
      const disc = tr * tr / 4 - det
      if (disc >= 0) {
        const l1 = tr / 2 + Math.sqrt(disc)
        const l2 = tr / 2 - Math.sqrt(disc)
        const lam = Math.abs(l1 - 1) < Math.abs(l2 - 1) ? l1 : l2
        let v = Math.abs(S[1]) > 1e-12 ? [S[1], lam - S[0]] : [lam - S[3], S[2]]
        const len = Math.hypot(v[0], v[1])
        v = [v[0] / len, v[1] / len]
        if (v[0] < 0) v = [-v[0], -v[1]]
        const t = 2 * lim
        eigen.attr('x1', x(-v[0] * t)).attr('y1', y(-v[1] * t)).attr('x2', x(v[0] * t)).attr('y2', y(v[1] * t)).style('display', null)
        // label near the lower-left end of the line, away from the starting dot
        const reach = 0.92 * lim / Math.max(Math.abs(v[0]), Math.abs(v[1]))
        eigenText.attr('x', x(-v[0] * reach) + 4).attr('y', y(-v[1] * reach) + (v[1] > 0 ? 24 : -14)).attr('text-anchor', 'start')
          .text(Math.abs(lam - 1) < 1e-9 ? 'S w = w on this whole line' : 'S w = ' + lam.toFixed(2) + ' × w here')
        lamStat.set(lam.toFixed(4))
      } else {
        eigen.style('display', 'none')
        eigenText.text('')
        lamStat.set('none')
      }
      const sw = [w[0] + move(w)[0], w[1] + move(w)[1]]
      arrow.attr('x1', x(w[0])).attr('y1', y(w[1])).attr('x2', x(sw[0])).attr('y2', y(sw[1]))
      const gap = Math.hypot(sw[0] - w[0], sw[1] - w[1]) * size / (2 * lim)
      arrow.style('display', gap > 14 ? null : 'none')
      out.attr('cx', x(sw[0])).attr('cy', y(sw[1]))
      outText.attr('x', x(sw[0]) + 12).attr('y', y(sw[1]) + 18).text('S w')
      dot.attr('cx', x(w[0])).attr('cy', y(w[1]))
      dotText.attr('x', x(w[0]) + 14).attr('y', y(w[1]) - 12).text('w')
      const rel = ((sw[0] - w[0]) ** 2 + (sw[1] - w[1]) ** 2) / (w[0] ** 2 + w[1] ** 2)
      const best = minSingular2(S[0] - 1, S[1], S[2], S[3] - 1)
      relStat.set(rel.toFixed(4))
      bestStat.set(best < 1e-12 ? '0' : best.toFixed(4))
      note.innerHTML = best < 1e-9 ? status(true, 'Every point on the blue line is an exact quine.') :
        'Exact quines appear at &alpha; = ' + exact.toFixed(4) + '.'
    }
    dot.call(d3.drag().on('drag', event => {
      w = [Math.max(-lim, Math.min(lim, x.invert(event.x))), Math.max(-lim, Math.min(lim, y.invert(event.y)))]
      draw()
    }))
    back.on('click', event => {
      const [mx, my] = d3.pointer(event)
      w = [x.invert(mx), y.invert(my)]
      draw()
    })
    const foot = document.getElementById('planeFoot')
    const sl = slider('&alpha;', 0.05, 1, 0.001, alpha, v => v.toFixed(3), v => {
      alpha = v
      draw()
    })
    const setTo = a => {
      alpha = a
      sl.input.value = a
      sl.update()
      draw()
    }
    foot.appendChild(sl)
    foot.appendChild(button('Exact &alpha;', 'bolt', () => setTo(exact), true))
    foot.appendChild(button('Paper, &alpha; = 0.1', 'reset', () => setTo(0.1), true))
    document.getElementById('planeCaption').innerHTML = '<span class="live-tag">Live</span>' +
      'Two weights. Gray arrows: where S sends each point. Drag the black dot.'
    draw()
  },

  // ---------- finding the exact alpha for n = 100 ----------
  buildAlpha() {
    this.lq100 = makeLinearQuine(100, 0.1)
    const box = document.getElementById('alphaScan')
    this.detChart = lineChart(box, {
      height: 330, xDomain: [0.02, 0.3], yDomain: [-38, 18], yTicks: [-30, -15, 0, 15], yFormat: powerText,
      xName: 'α', xFormat: '.3f', xLabel: 'α, the scale of P', yLabel: 'det(S − I), signed log scale',
      margin: { right: 40 }, valueFormat: v => (v >= 0 ? '+' : '−') + '10^' + Math.abs(v).toFixed(1)
    })
    box.appendChild(el('div', 'keys-row', '<span class="key"><i class="dot-mark" style="background:#257de0"></i>det &gt; 0</span>' +
      '<span class="key"><i class="dot-mark" style="background:#dc3c3d"></i>det &lt; 0</span>'))
    this.bisect = el('div', 'bisect')
    box.appendChild(this.bisect)
    document.getElementById('alphaFoot').appendChild(button('Search again', 'play', () => this.scan(), true))
    document.getElementById('alphaCaption').innerHTML = '<span class="live-tag">Live</span>' +
      'Our n = 100 network, the same P as in the PyTorch run, searched in this page'
  },

  scan() {
    this.scanned = true
    const lq = this.lq100
    const pts = []
    for (let k = 0; k <= 70; k++) {
      const a = Number((0.02 + k * 0.004).toFixed(3))
      const d = detLogAt(lq.P, 100, a)
      pts.push([a, signedLog(d.sign, d.log), d.sign])
    }
    const steps = []
    const alpha = exactAlpha(lq.P, 100, (kind, lo, hi) => { if (kind === 'bisect') steps.push([lo, hi]) })
    const torch = RUNS.onelayer['100_exact_relative'].alpha
    const others = [10, 30].map(n => exactAlpha(makeLinearQuine(n, 0.1).P, n).toFixed(4))
    const drawUpTo = k => {
      const shown = pts.slice(0, k)
      const series = [
        { id: 'pos', label: 'det > 0', color: '#257de0', values: shown.filter(p => p[2] > 0).map(p => [p[0], p[1]]), dots: true, end: false },
        { id: 'neg', label: 'det < 0', color: '#dc3c3d', values: shown.filter(p => p[2] < 0).map(p => [p[0], p[1]]), dots: true, end: false }
      ]
      const notes = k >= pts.length ? [{ x: alpha, y: 0, text: 'det(S − I) = 0 here,\nso S w = w has a solution', dx: 34, dy: -70, anchor: 'start' }] : []
      this.detChart.update(series, { lines: [{ y: 0, color: '#c7c7cc' }], notes })
    }
    let k = 0
    clearInterval(this.timer)
    this.timer = setInterval(() => {
      if (k <= pts.length) {
        drawUpTo(k)
        const a = k ? pts[k - 1][0] : 0.02
        this.bisect.innerHTML = '<div class="bisect-row"><span class="label">Stepping &alpha; and checking the sign of det(S &minus; I)</span>' +
          '<span class="bisect-num">&alpha; = ' + a.toFixed(3) + '</span></div>'
      } else {
        const b = Math.min(k - pts.length - 1, steps.length - 1)
        const [lo, hi] = steps[b]
        const digits = Math.max(3, Math.min(10, Math.floor(-Math.log10(hi - lo))))
        let html = '<div class="bisect-row"><span class="label">Halving the gap, step ' + (b + 1) + ' of ' + steps.length + '</span>' +
          '<span class="bisect-num">&alpha; = ' + ((lo + hi) / 2).toFixed(digits) + '</span></div>'
        if (b === steps.length - 1) {
          html += '<div class="bisect-done">' + status(true, 'Exact &alpha; = ' + alpha.toFixed(10) + '. PyTorch found ' + torch + '.') +
            '<span class="soft">The same search for n = 10 and 30: ' + others.join(' and ') + '</span></div>'
          clearInterval(this.timer)
        }
        this.bisect.innerHTML = html
      }
      k += 1
    }, 28)
  },

  // ---------- paper loss against relative loss, live ----------
  buildRace() {
    const box = document.getElementById('race')
    this.raceChart = lineChart(box, {
      height: 320, yLog: true, xDomain: [0, 67000], yDomain: [1e-8, 10], xName: 'epoch', xFormat: '~s',
      xLabel: 'epoch', yLabel: 'relative error ‖f − w‖² / ‖w‖², averaged over 2,500 epochs', margin: { right: 130 }
    })
    this.raceStats = el('div', 'race-stats')
    box.appendChild(this.raceStats)
    const foot = document.getElementById('raceFoot')
    this.raceBtn = button('Play', 'play', () => this.toggleRace())
    foot.appendChild(this.raceBtn)
    foot.appendChild(button('Reset', 'reset', () => this.resetRace(), true))
    this.loop = makeLoop(() => this.raceFrame())
    this.resetRace()
  },

  resetRace() {
    this.loop.stop()
    this.racers = ['paper', 'relative'].map(type => {
      const lq = makeLinearQuine(30, this.alpha30)
      return { type, lq, tr: makeLinearTrainer(lq, type), log: [[0, linearRelError(lq)]] }
    })
    this.exact30 = exactQuine(this.racers[0].lq, this.racers[0].lq.w)
    this.drawRace()
  },

  raceDone() {
    return this.racers.every(r => r.tr.epoch >= 67000)
  },

  toggleRace() {
    if (this.loop.running) {
      this.loop.stop()
    } else {
      if (this.raceDone()) this.resetRace()
      this.loop.start()
    }
    this.drawRace()
  },

  raceFrame() {
    for (const r of this.racers) {
      for (let k = 0; k < 900 && r.tr.epoch < 67000; k++) {
        linearStep(r.tr)
        if (r.tr.steps % 600 === 0) r.log.push([r.tr.epoch, linearRelError(r.lq)])
      }
    }
    if (this.raceDone()) {
      this.loop.stop()
      this.drawRace()
      return false
    }
    this.drawRace()
  },

  drawRace() {
    setButton(this.raceBtn, this.loop.running ? 'Pause' : 'Play', this.loop.running ? 'pause' : 'play')
    const saved = RUNS.onelayer
    const colors = { paper: '#f47230', relative: '#257de0' }
    const names = { paper: 'Paper loss', relative: 'Relative loss' }
    const series = [
      { id: 'tp', label: 'PyTorch, paper loss', color: '#c7c7cc', values: smoothLog(points(saved['30_exact_paper'], 'rel_loss'), 5), faint: true },
      { id: 'tr', label: 'PyTorch, relative loss', color: '#c7c7cc', values: smoothLog(points(saved['30_exact_relative'], 'rel_loss'), 5), faint: true }
    ]
    for (const r of this.racers) {
      series.push({ id: r.type, label: names[r.type], color: colors[r.type], values: smoothLog(r.log, 12) })
    }
    this.raceChart.update(series)
    let html = ''
    for (const r of this.racers) {
      const w = r.lq.w
      let dot = 0
      let ww = 0
      let vv = 0
      for (let i = 0; i < 30; i++) {
        dot += w[i] * this.exact30[i]
        ww += w[i] * w[i]
        vv += this.exact30[i] * this.exact30[i]
      }
      const cos = Math.abs(dot) / Math.sqrt(ww * vv)
      html += '<div class="race-col"><div class="race-name"><i style="background:' + colors[r.type] + '"></i>' + names[r.type] + '</div>' +
        '<div class="stats">' +
        '<div class="stat"><div class="label">Relative error now</div><div class="value">' + defaultFormat(linearRelError(r.lq)) + '</div></div>' +
        '<div class="stat"><div class="label">Weights grew</div><div class="value">' + (meanAbs(w) / meanAbs(r.lq.start)).toFixed(1) + '&times;</div></div>' +
        '<div class="stat"><div class="label">Angle to exact quine</div><div class="value">' + (Math.acos(Math.min(1, cos)) * 180 / Math.PI).toFixed(1) + '&deg;</div></div>' +
        '</div></div>'
    }
    this.raceStats.innerHTML = html
    document.getElementById('raceCaption').innerHTML = '<span class="live-tag' + (this.loop.running ? ' running' : '') + '">Live</span>' +
      'n = 30 at the exact &alpha;, Adamax, epoch ' + fmtNum(this.racers[0].tr.epoch) + ' of 67,000. Gray: our PyTorch runs.'
  },

  // ---------- bigger networks at alpha = 0.1 ----------
  buildSizes() {
    const saved = RUNS.onelayer
    const last = (h, k) => h[k][h[k].length - 1]
    const rows = []
    for (const n of [10, 30, 100]) {
      const rel = saved[n + '_control_relative']
      const pap = saved[n + '_control_paper']
      rows.push({
        label: 'n = ' + n,
        marks: [
          { v: last(rel, 'min_rel_loss'), kind: 'tick', name: 'best possible' },
          { v: last(rel, 'rel_loss'), kind: 'dot', color: '#257de0', name: 'relative loss' },
          { v: last(pap, 'rel_loss'), kind: 'dot', color: '#f47230', name: 'paper loss' }
        ],
        text: 'best ' + defaultFormat(last(rel, 'min_rel_loss'))
      })
    }
    const box = document.getElementById('sizes')
    dotRows(box, rows, {
      title: 'The relative loss lands on the best possible value. The paper loss does not.', log: true, domain: [1e-4, 2],
      xLabel: 'final relative error, log scale', width: 860, left: 110, right: 130, rowHeight: 70, line: 1, lineLabel: 'answer 0'
    })
    box.appendChild(el('div', 'keys-row',
      '<span class="key"><i style="background:#1d1d1f;width:2px;height:14px;border-radius:0"></i><span>best possible, &sigma;<sub>min</sub>(S &minus; I)&sup2;</span></span>' +
      '<span class="key"><i class="dot-mark" style="background:#257de0"></i>relative loss</span>' +
      '<span class="key"><i class="dot-mark" style="background:#f47230"></i>paper loss</span>'))
  }
})
