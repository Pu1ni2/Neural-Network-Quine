// The auxiliary quine on two moons: chapter 3 of the demo (the network picture, then three networks
// trained live) and its own playground after the main one, where frozen targets, relative loss and a
// plain classifier train side by side, with a network browser. The training itself is in aux-engine.js.
// Uses epochText from playground.js.

const AUX_NETS = {
  fz: { name: 'Frozen targets', sub: 'Auxiliary quine trained the paper’s way: targets copied once per epoch.', mode: 'quine', sr: 'frozen', color: '#ee7fac' },
  rl: { name: 'Relative loss', sub: 'Auxiliary quine with our loss: the gradient also reaches the targets.', mode: 'quine', sr: 'relative', color: '#00b894' },
  cl: { name: 'Classifier only', sub: 'The same network trained on the moons alone.', mode: 'task', sr: 'relative', color: '#86868b' }
}
const AUX_KEYS = ['fz', 'rl', 'cl']
const MOON = ['#257de0', '#f47230'] // top moon, bottom moon
const GROUPS = [
  { name: 'only the quine pass uses it', color: '#7d5cf5' },
  { name: 'only the task pass uses it', color: '#0aa3a3' },
  { name: 'shared W₂', color: '#aeaeb2' }
]
const XR = [-1.9, 1.9]
const YR = [-1.48, 1.48]
// ac and ax: std of the fixed coordinate and point projections (the original page's 1 and 1.5)
const AUX_DEFAULTS = { lam: 0.1, lr: 0.003, spd: 1, noise: 0.12, dseed: 3, wseed: 1, ac: 1, ax: 1.5 }
// the playground starts with small projections instead. Chapter 3 keeps AUX_DEFAULTS, since its text quotes those runs
const AUX_PLAY_DEFAULTS = Object.assign({}, AUX_DEFAULTS, { ac: 0.1, ax: 0.05 })

// ---------- numbers ----------

function auxNum(x) {
  if (!isFinite(x)) return '∞'
  if (x === 0) return '0'
  const a = Math.abs(x)
  if (a >= 1e-3 && a < 1e4) return x.toPrecision(3).replace('-', '−')
  const [m, e] = x.toExponential(1).split('e')
  return m.replace('-', '−') + '×10' + superscript(Number(e))
}

function auxPct(a) {
  return (a * 100).toFixed(1) + '%'
}

function auxNice(v) {
  if (!(v > 0) || !isFinite(v)) return 1
  const p = Math.pow(10, Math.floor(Math.log10(v)))
  for (const m of [1, 2, 5]) if (v <= m * p * 1.0001) return m * p
  return 10 * p
}

// ---------- three networks from the same start ----------

function makeTrio(settings) {
  const trio = { settings, epoch: 0, state: {}, f: {}, q: {}, t: {} }
  trio.build = function () {
    Object.assign(trio, AUX.setup(settings))
    trio.groups = AUX.groups(trio.net)
    trio.reset()
  }
  trio.reset = function () {
    trio.epoch = 0
    for (const k of AUX_KEYS) {
      trio.state[k] = AUX.newState(trio.net, trio.th0, AUX_NETS[k].mode, 99)
      trio.f[k] = new Float64Array(trio.net.N)
    }
    trio.measure()
  }
  // new projection scales: same random numbers, rescaled. The weights stay, so training can go on
  trio.setScale = function () {
    trio.net = AUX.scaledNet(settings.ac, settings.ax)
    for (const d of [trio.tr, trio.te]) d.Z = d.X.map(x => AUX.zx(trio.net, x))
    trio.measure()
  }
  trio.train = function (n) {
    for (let i = 0; i < n; i++) {
      trio.epoch++
      for (const k of AUX_KEYS) {
        AUX.epoch(trio.net, trio.state[k], trio.tr, { B: 10, srLoss: AUX_NETS[k].sr, lr: settings.lr, lam: settings.lam })
      }
    }
  }
  trio.measure = function () {
    for (const k of AUX_KEYS) {
      trio.q[k] = AUX.srStats(trio.net, trio.state[k].th, trio.f[k])
      trio.t[k] = AUX.taskStats(trio.net, trio.state[k].th, trio.te)
    }
  }
  // a short verdict, like the original page's
  trio.verdict = function (k) {
    if (trio.epoch === 0) return ['mid', 'Untrained']
    const q = trio.q[k].rel, a = trio.t[k].acc
    if (AUX_NETS[k].mode === 'task') return a > 0.97 ? ['mid', 'Solves the task, not a quine'] : ['mid', 'Learning the task']
    if (q < 0.02 && a > 0.97) return ['good', 'Does both jobs']
    if (a > 0.97 && q > 0.2) return ['bad', 'Task wins, quine lags']
    if (q < 0.05 && a < 0.9) return ['mid', 'Quine first, task lagging']
    return ['mid', 'Training']
  }
  trio.build()
  return trio
}

// ---------- the moons map: shading is the predicted class, dots are the training points ----------

function moonMap(container, onProbe) {
  const box = el('div', 'aux-map')
  const canvas = el('canvas')
  box.appendChild(canvas)
  container.appendChild(box)
  canvas.addEventListener('click', e => {
    const b = canvas.getBoundingClientRect()
    onProbe([XR[0] + (e.clientX - b.left) / b.width * (XR[1] - XR[0]), YR[1] - (e.clientY - b.top) / b.height * (YR[1] - YR[0])])
  })
  const map = { box }
  // returns P(bottom moon) at the probe
  map.draw = function (trio, th, probe) {
    const W = canvas.clientWidth, H = canvas.clientHeight
    if (!W) return null
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (canvas.width !== Math.round(W * dpr)) {
      canvas.width = Math.round(W * dpr)
      canvas.height = Math.round(H * dpr)
    }
    const g = canvas.getContext('2d')
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    const net = trio.net, b = AUX.mkBuf(net), p = [0, 0]
    const nx = Math.max(24, Math.round(W / 9)), ny = Math.round(nx * H / W), cw = W / nx, chh = H / ny
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const x = XR[0] + (ix + 0.5) / nx * (XR[1] - XR[0]), y = YR[1] - (iy + 0.5) / ny * (YR[1] - YR[0])
        AUX.predX(net, th, AUX.zx(net, [x, y]), b, p)
        const q = p[1], s = Math.min(1, Math.abs(q - 0.5) * 2.4)
        // white near the boundary, light blue for the top moon, light orange for the bottom one
        g.fillStyle = q < 0.5
          ? 'rgb(' + Math.round(255 - 46 * s) + ',' + Math.round(255 - 28 * s) + ',' + Math.round(255 - 6 * s) + ')'
          : 'rgb(' + Math.round(255 - 4 * s) + ',' + Math.round(255 - 36 * s) + ',' + Math.round(255 - 58 * s) + ')'
        g.fillRect(ix * cw, iy * chh, cw + 0.6, chh + 0.6)
      }
    }
    const X = x => (x - XR[0]) / (XR[1] - XR[0]) * W, Y = y => (YR[1] - y) / (YR[1] - YR[0]) * H
    const r = Math.max(3, Math.min(5, W / 80))
    for (let n = 0; n < trio.tr.X.length; n++) {
      g.beginPath()
      g.arc(X(trio.tr.X[n][0]), Y(trio.tr.X[n][1]), r, 0, 7)
      g.fillStyle = MOON[trio.tr.Y[n]]
      g.fill()
      g.lineWidth = 1.2
      g.strokeStyle = '#fff'
      g.stroke()
    }
    if (!probe) return null
    const px = X(probe[0]), py = Y(probe[1])
    g.lineWidth = 2.5
    g.strokeStyle = '#1d1d1f'
    g.beginPath()
    g.arc(px, py, r * 2.6, 0, 7)
    g.stroke()
    g.fillStyle = '#1d1d1f'
    g.beginPath()
    g.arc(px, py, 2.2, 0, 7)
    g.fill()
    AUX.predX(net, th, AUX.zx(net, probe), b, p)
    return p[1]
  }
  return map
}

function probeText(probe, q) {
  return 'Probe (' + probe[0].toFixed(2) + ', ' + probe[1].toFixed(2) + '): <b>' + (q >= 0.5 ? 'bottom' : 'top') +
    ' moon</b>, P(bottom) = ' + q.toFixed(3)
}

// ---------- guess against real weight, colored by which part of the network the weight is in ----------

function weightScatter(container, maxSize) {
  const box = el('div', 'aux-scatter')
  container.appendChild(box)
  const svg = d3.select(box).append('svg')
  const plot = {}
  plot.draw = function (th, f, groups) {
    const m = { l: 40, r: 58, t: 22, b: 34 }
    const size = Math.max(120, Math.min(maxSize || 240, (box.clientWidth || 300) - m.l - m.r))
    svg.attr('width', size + m.l + m.r).attr('height', size + m.t + m.b)
    svg.selectAll('*').remove()
    const g = svg.append('g').attr('transform', 'translate(' + m.l + ',' + m.t + ')')
    let big = 0
    for (let k = 0; k < th.length; k++) big = Math.max(big, Math.abs(th[k]))
    const lim = auxNice(big * 1.05)
    const x = d3.scaleLinear().domain([-lim, lim]).range([0, size])
    const y = d3.scaleLinear().domain([-lim, lim]).range([size, 0]).clamp(true)
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(4).tickSize(-size).tickFormat(''))
    g.append('g').attr('class', 'grid').attr('transform', 'translate(0,' + size + ')')
      .call(d3.axisBottom(x).ticks(4).tickSize(-size).tickFormat(''))
    const short = v => v === 0 ? '0' : (v < 0 ? '−' : '') + Math.abs(v)
    g.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + size + ')')
      .call(d3.axisBottom(x).tickValues([-lim, 0, lim]).tickSizeOuter(0).tickFormat(short))
    g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues([-lim, 0, lim]).tickSize(0).tickPadding(6).tickFormat(short))
      .call(a => a.select('.domain').remove())
    g.append('line').attr('x1', 0).attr('y1', size).attr('x2', size).attr('y2', 0)
      .attr('stroke', '#1d1d1f').attr('stroke-width', 1.2).attr('stroke-dasharray', '4 3')
    g.append('text').attr('class', 'note-label').attr('x', size + 6).attr('y', 4).text('perfect')
    g.append('line').attr('x1', 0).attr('x2', size).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', '#86868b')
    g.append('text').attr('class', 'note-label').attr('x', size + 6).attr('y', y(0) + 4).text('answer 0')
    g.append('text').attr('class', 'axis-label').attr('x', size / 2).attr('y', size + 30).attr('text-anchor', 'middle').text('real weight θ →')
    g.append('text').attr('class', 'axis-label').attr('x', -m.l + 2).attr('y', -10).text('↑ its guess f(c)')
    const idx = []
    for (let k = 0; k < th.length; k++) idx.push(k)
    g.append('g').selectAll('circle').data(idx).join('circle')
      .attr('cx', k => x(th[k])).attr('cy', k => y(f[k])).attr('r', 2.6)
      .attr('fill', k => GROUPS[groups[k]].color)
      .on('mouseenter', (event, k) => showCard(cardRows('Weight #' + k, [
        ['real value', fmt(th[k], 4)], ['its guess', fmt(f[k], 4)], ['part', GROUPS[groups[k]].name]
      ]), event))
      .on('mouseleave', hideCard)
  }
  return plot
}

function groupLegend() {
  return GROUPS.map(gr => '<span class="key"><i style="background:' + gr.color + '"></i>' + gr.name + '</span>').join('')
}

function moonLegend() {
  return '<span class="key"><i style="background:' + MOON[0] + '"></i>top moon</span>' +
    '<span class="key"><i style="background:' + MOON[1] + '"></i>bottom moon</span>'
}

// ---------- chapter 3, steps 1 to 4: the network, one wire per weight ----------

const PART_NAMES = {
  w1q: 'W₁, coordinate rows (quine pass only)',
  w1t: 'W₁, input rows (task pass only)',
  w2: 'W₂ (shared by both passes)',
  v: 'weight head (quine pass only)',
  u: 'class head (task pass only)'
}

function auxNetView(container) {
  const svg = d3.select(container).append('svg').attr('class', 'aux-net-svg')
  const view = { colorBy: 'value' }

  view.build = function (net, th, f) {
    view.net = net
    view.th = th
    view.f = f
    const W = Math.min(820, container.clientWidth || 700)
    const H = Math.min(470, Math.max(360, container.clientHeight || 420))
    svg.attr('width', W).attr('height', H)
    svg.selectAll('*').remove()
    const { dc, dx, h1, h2, d, o2, oV, oU } = net
    // top leaves room for the column titles, the W labels and the unit labels, one row each
    const top = 66, bottom = H - 18
    const sp = (bottom - top) / (d - 1 + 1.5)
    const y0 = i => top + (i < dc ? i : i + 1.5) * sp
    const span = (n, a, b) => i => a + (b - a) * (n === 1 ? 0.5 : i / (n - 1))
    const yh = span(h1, top + sp, bottom - sp)
    const yq = (y0(0) + y0(dc - 1)) / 2
    const yt = (y0(dc) + y0(d - 1)) / 2
    const xs = [86, W * 0.33, W * 0.55, W * 0.75, W - 78]
    const yOut = [yq, yt - sp * 1.2, yt + sp * 1.2]

    // column titles
    const titles = ['input', 'fixed projection', 'hidden 1', 'hidden 2', 'output']
    titles.forEach((t, i) => svg.append('text').attr('class', 'aux-col').attr('x', xs[i]).attr('y', 18).attr('text-anchor', 'middle').text(t))
    svg.append('text').attr('class', 'aux-wlabel').attr('x', (xs[1] + xs[2]) / 2).attr('y', 34).attr('text-anchor', 'middle').text('W₁')
    svg.append('text').attr('class', 'aux-wlabel').attr('x', (xs[2] + xs[3]) / 2).attr('y', 34).attr('text-anchor', 'middle').text('W₂ shared')

    // fixed projections: dashed, not weights
    const proj = svg.append('g').attr('data-part', 'proj')
    for (let i = 0; i < d; i++) {
      proj.append('line').attr('class', 'pwire').attr('x1', xs[0] + 56).attr('y1', i < dc ? yq : yt).attr('x2', xs[1]).attr('y2', y0(i))
    }

    // every weight is a wire
    let big1 = 0, big2 = 0, bigH = 0
    for (let k = 0; k < o2; k++) big1 = Math.max(big1, Math.abs(th[k]))
    for (let k = o2; k < oV; k++) big2 = Math.max(big2, Math.abs(th[k]))
    for (let k = oV; k < net.N; k++) bigH = Math.max(bigH, Math.abs(th[k]))
    const wires = []
    for (let i = 0; i < d; i++) for (let j = 0; j < h1; j++) {
      wires.push({ k: i * h1 + j, part: i < dc ? 'w1q' : 'w1t', x1: xs[1], y1: y0(i), x2: xs[2], y2: yh(j), max: auxNice(big1) })
    }
    for (let j = 0; j < h1; j++) for (let k = 0; k < h2; k++) {
      wires.push({ k: o2 + j * h2 + k, part: 'w2', x1: xs[2], y1: yh(j), x2: xs[3], y2: yh(k), max: auxNice(big2) })
    }
    for (let k = 0; k < h2; k++) {
      wires.push({ k: oV + k, part: 'v', x1: xs[3], y1: yh(k), x2: xs[4], y2: yOut[0], max: auxNice(bigH) })
      for (let cls = 0; cls < 2; cls++) {
        wires.push({ k: oU + 2 * k + cls, part: 'u', x1: xs[3], y1: yh(k), x2: xs[4], y2: yOut[1 + cls], max: auxNice(bigH) })
      }
    }
    view.wires = svg.append('g').selectAll('line').data(wires).join('line')
      .attr('class', 'aux-wire').attr('data-part', w => w.part)
      .attr('x1', w => w.x1).attr('y1', w => w.y1).attr('x2', w => w.x2).attr('y2', w => w.y2)
      .on('mouseenter', (event, w) => {
        d3.select(event.currentTarget).classed('hot', true)
        showCard(cardRows('Weight #' + w.k, [
          ['part', PART_NAMES[w.part]], ['value', fmt(view.th[w.k], 4)], ['its guess f(c)', fmt(view.f[w.k], 4)]
        ]), event)
      })
      .on('mouseleave', event => {
        d3.select(event.currentTarget).classed('hot', false)
        hideCard()
      })
    view.paint()

    // neurons
    const nodes = svg.append('g')
    for (let i = 0; i < d; i++) {
      nodes.append('circle').attr('class', 'aux-node fixed').attr('data-part', 'proj').attr('cx', xs[1]).attr('cy', y0(i)).attr('r', Math.min(7, sp * 0.42))
    }
    for (let j = 0; j < h1; j++) nodes.append('circle').attr('class', 'aux-node').attr('data-part', 'h1').attr('cx', xs[2]).attr('cy', yh(j)).attr('r', 8)
    for (let k = 0; k < h2; k++) nodes.append('circle').attr('class', 'aux-node').attr('data-part', 'h2').attr('cx', xs[3]).attr('cy', yh(k)).attr('r', 8)
    const outs = [['outq', 'f(c)'], ['outt', 'top'], ['outt', 'bottom']]
    outs.forEach(([part, label], i) => {
      nodes.append('circle').attr('class', 'aux-node out').attr('data-part', part).attr('cx', xs[4]).attr('cy', yOut[i]).attr('r', 10)
      nodes.append('text').attr('class', 'aux-out-label').attr('data-part', part).attr('x', xs[4] + 16).attr('y', yOut[i] + 4).text(label)
    })

    // the two entrances
    const pills = [['weight c', yq, 'one-hot, 1 of 420'], ['point (x, y)', yt, 'a 2-d point']]
    for (const [label, y, small] of pills) {
      const p = svg.append('g').attr('data-part', 'proj')
      p.append('rect').attr('class', 'aux-pill').attr('x', xs[0] - 58).attr('y', y - 20).attr('width', 116).attr('height', 40).attr('rx', 12)
      p.append('text').attr('class', 'aux-pill-text').attr('x', xs[0]).attr('y', y - 2).attr('text-anchor', 'middle').text(label)
      p.append('text').attr('class', 'aux-pill-small').attr('x', xs[0]).attr('y', y + 13).attr('text-anchor', 'middle').text(small)
    }
    svg.append('text').attr('class', 'aux-band').attr('x', xs[1]).attr('y', y0(0) - 12).attr('text-anchor', 'middle').text(dc + ' coordinate units')
    svg.append('text').attr('class', 'aux-band').attr('x', xs[1]).attr('y', y0(dc) - 12).attr('text-anchor', 'middle').text(dx + ' input units')
    view.focus(view.parts)
  }

  view.paint = function () {
    const groupOf = { w1q: 0, v: 0, w1t: 1, u: 1, w2: 2 }
    view.wires
      .attr('stroke', w => view.colorBy === 'group' ? GROUPS[groupOf[w.part]].color : divergingColor(view.th[w.k], w.max))
      .attr('stroke-width', w => view.colorBy === 'group' ? 1.3 : 0.5 + 2.6 * Math.min(1, Math.abs(view.th[w.k]) / w.max))
  }

  // parts: the list of parts to show strongly, or null for everything
  view.focus = function (parts) {
    view.parts = parts
    svg.selectAll('[data-part]').classed('dim', function () {
      return parts ? !parts.includes(this.getAttribute('data-part')) : false
    })
  }

  view.setColor = function (mode) {
    view.colorBy = mode
    if (view.wires) view.paint()
  }
  return view
}

// Chapter 3 of the main demo: steps 1 to 4 show the network (scene "net"),
// steps 5 to 7 the three networks trained live (scene "trained")

const NET_STEPS = 4

chapter(3, {
  init(stage) {
    this.stage = stage
    auxNetPart.init()
    auxTrainPart.init()
  },

  step(n) {
    if (n <= NET_STEPS) {
      auxTrainPart.leave()
      showScene(this.stage, 'net')
      auxNetPart.step(n)
    } else {
      showScene(this.stage, 'trained')
      auxTrainPart.step(n - NET_STEPS)
    }
  },

  leave() {
    auxTrainPart.leave()
  }
})

const auxNetPart = {
  init() {
    const trio = makeTrio(Object.assign({}, AUX_DEFAULTS))
    this.trio = trio
    this.view = auxNetView(document.getElementById('auxNet'))
    this.view.build(trio.net, trio.th0, trio.f.fz)
    document.getElementById('netCaption').innerHTML = '<span class="live-tag">Live</span>The untrained network: <b>' +
      trio.net.N + ' weights</b>, one wire each. Blue is positive, red is negative. Hover a wire.'
    window.addEventListener('resize', () => this.view.build(trio.net, trio.th0, trio.f.fz))
  },

  step(n) {
    const all = null
    const focus = [all, ['proj', 'w1q', 'w1t', 'h1'], ['h1', 'w2', 'h2', 'v', 'u', 'outq', 'outt'], all][n - 1]
    this.view.setColor(n === 4 ? 'group' : 'value')
    this.view.focus(focus)
    const foot = document.getElementById('netFoot')
    if (n === 4) foot.innerHTML = '<div class="aux-keys">' + groupLegend() + '</div>'
    else foot.innerHTML = '<div class="legend">' + legendHtml(1) + '</div><span class="key">dashed: fixed, not trained</span>'
  }
}

function legendHtml(max) {
  const stops = []
  for (let i = 0; i <= 10; i++) stops.push(divergingColor((i / 10) * 2 - 1, 1))
  return '<span>negative</span><span class="bar" style="background:linear-gradient(to right,' + stops.join(',') +
    ')"></span><span>positive</span>'
}

// ---------- the three networks after 300 epochs, trained live ----------

const CH2_EPOCHS = 300

const auxTrainPart = {
  init() {
    this.k = 'fz'
    this.probe = [-0.55, 0.12]
    this.trio = makeTrio(Object.assign({}, AUX_DEFAULTS))
    const root = document.getElementById('auxTrained')
    const top = el('div', 'aux-tr-top')
    root.appendChild(top)
    this.title = el('div', 'aux-tr-title')
    top.appendChild(this.title)
    this.sAcc = stat('Test accuracy')
    this.sQ = stat('Quine error')
    top.appendChild(this.sAcc)
    top.appendChild(this.sQ)
    this.verdict = el('div', 'aux-status')
    top.appendChild(this.verdict)
    const body = el('div', 'aux-tr-body')
    root.appendChild(body)
    const left = el('div', 'aux-tr-map')
    body.appendChild(left)
    this.map = moonMap(left, p => { this.probe = p; this.draw() })
    this.probeLine = el('div', 'pg-small aux-probe')
    left.appendChild(this.probeLine)
    const right = el('div', 'aux-tr-scatter')
    body.appendChild(right)
    this.scatter = weightScatter(right, 260)
    document.getElementById('trainFoot').innerHTML = '<div class="aux-keys">' + moonLegend() + groupLegend() + '</div>'
    this.loop = makeLoop(() => {
      this.trio.train(Math.min(4, CH2_EPOCHS - this.trio.epoch))
      this.trio.measure()
      this.draw()
      return this.trio.epoch < CH2_EPOCHS
    })
    window.addEventListener('resize', () => this.draw())
    this.draw()
  },

  step(n) {
    this.k = AUX_KEYS[n - 1]
    if (this.trio.epoch < CH2_EPOCHS) this.loop.start()
    this.draw()
  },

  leave() {
    this.loop.stop()
  },

  draw() {
    const trio = this.trio, k = this.k, th = trio.state[k].th
    const done = trio.epoch >= CH2_EPOCHS
    document.getElementById('trainCaption').innerHTML = '<span class="live-tag' + (done ? '' : ' running') + '">Live</span>' +
      (done ? 'All three trained for ' + CH2_EPOCHS + ' epochs from the same start (λ = 0.1).'
        : 'Training all three from the same start: epoch <b>' + trio.epoch + '</b> of ' + CH2_EPOCHS + '.')
    this.title.innerHTML = '<span class="aux-dot" style="background:' + AUX_NETS[k].color + '"></span>' + AUX_NETS[k].name
    this.sAcc.set(auxPct(trio.t[k].acc))
    this.sQ.set(auxNum(trio.q[k].rel))
    const [kind, text] = trio.verdict(k)
    this.verdict.className = 'aux-status ' + kind
    this.verdict.textContent = text
    const q = this.map.draw(trio, th, this.probe)
    if (q !== null) this.probeLine.innerHTML = probeText(this.probe, q)
    this.scatter.draw(th, trio.f[k], trio.groups)
  }
}

// ---------- the network browser: what every neuron does, for either kind of input ----------
// Like the main demo's playground picture (and TensorFlow Playground): every weight is a wire, and every
// neuron shows a small picture of its value for every input of the current mode. In weight mode the input
// is a one-hot coordinate c and the picture has one square per weight (#0 top left). In point mode the input
// is a point (x, y) and the picture is a map of the plane. The half of the network a mode doesn't use is dimmed.

const PIC_COLS = { weight: 21, point: 26 }
const PIC_ROWS = 20

function auxBrowser(container, opts) {
  const view = { mode: 'weight', k: 'rl', c: 210 }
  const box = el('div', 'aux-br')
  container.appendChild(box)
  const thumbs = el('canvas', 'aux-br-thumbs')
  box.appendChild(thumbs)
  const tctx = thumbs.getContext('2d')
  const svg = d3.select(box).append('svg').attr('class', 'aux-br-svg')
  const small = el('canvas')
  const sctx = small.getContext('2d')
  const plane = el('canvas', 'aux-br-plane')
  box.appendChild(plane)
  plane.addEventListener('click', e => {
    const b = plane.getBoundingClientRect()
    opts.onProbe([XR[0] + (e.clientX - b.left) / b.width * (XR[1] - XR[0]), YR[1] - (e.clientY - b.top) / b.height * (YR[1] - YR[0])])
  })

  // where everything goes. Layer 0: dc coordinate units, then dx input units. Outputs: f(c), top, bottom
  view.build = function (trio) {
    view.trio = trio
    const net = trio.net
    const { dc, dx, h1, h2, d, o2, oV, oU } = net
    const W = Math.max(900, box.clientWidth || 1100)
    const H = 600
    view.W = W
    view.H = H
    svg.attr('width', W).attr('height', H)
    const dpr = window.devicePixelRatio || 1
    thumbs.width = Math.round(W * dpr)
    thumbs.height = Math.round(H * dpr)
    thumbs.style.width = W + 'px'
    thumbs.style.height = H + 'px'
    tctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    svg.selectAll('*').remove()

    const top = 78, bottom = H - 30
    const sp = (bottom - top) / (d - 1 + 1.5)
    const y0 = i => top + (i < dc ? i : i + 1.5) * sp
    const yq = (y0(0) + y0(dc - 1)) / 2
    const yt = (y0(dc) + y0(d - 1)) / 2
    const gapH = (bottom - top) / h1
    // small enough that each neuron's number fits in the gap under it
    const hn = Math.min(30, Math.floor(gapH - 16))
    const yh = i => top + gapH * (i + 0.5)
    const xIn = 18, inW = 168
    const x0 = xIn + inW + 110
    const xOut = W - 210
    const xs = [x0, x0 + (xOut - x0) / 3, x0 + (xOut - x0) * 2 / 3, xOut]
    const xT = W - 70
    const n0 = Math.min(20, Math.floor(sp * 0.82))
    const yOut = [yq, yt - hn * 0.9, yt + hn * 0.9]
    Object.assign(view, { xs, xT, yq, yt, y0, yh, hn, n0, yOut, xIn, inW })

    // column titles
    const titles = [[xIn + inW / 2, 'Input'], [xs[0], 'Fixed projection'], [xs[1], 'Hidden 1'], [xs[2], 'Hidden 2'], [xs[3], 'Output']]
    for (const [x, t] of titles) svg.append('text').attr('class', 'aux-col').attr('x', x).attr('y', 22).attr('text-anchor', 'middle').text(t)
    svg.append('text').attr('class', 'aux-col').attr('x', xT).attr('y', 22).attr('text-anchor', 'middle').text('Target')
    svg.append('text').attr('class', 'aux-wlabel').attr('x', (xs[0] + xs[1]) / 2).attr('y', 42).attr('text-anchor', 'middle').text('W₁')
    svg.append('text').attr('class', 'aux-wlabel').attr('x', (xs[1] + xs[2]) / 2).attr('y', 42).attr('text-anchor', 'middle').text('W₂ shared')
    svg.append('text').attr('class', 'aux-band').attr('x', xs[0]).attr('y', y0(0) - n0 / 2 - 6).attr('text-anchor', 'middle').text(dc + ' coordinate units')
    svg.append('text').attr('class', 'aux-band').attr('x', xs[0]).attr('y', y0(dc) - n0 / 2 - 6).attr('text-anchor', 'middle').text(dx + ' input units')

    // the inputs: one-hot squares for c (21 x 20), and a small plane for the point
    const cell = 8
    const gx = xIn + (inW - 21 * cell) / 2, gy = yq - 10 * cell
    view.cellAt = c => ({ x: gx + (c % 21) * cell, y: gy + Math.floor(c / 21) * cell })
    const gIn = svg.append('g').attr('data-mode', 'weight')
    view.cells = gIn.selectAll('rect').data(d3.range(net.N)).join('rect')
      .attr('class', 'onehot').attr('x', c => view.cellAt(c).x).attr('y', c => view.cellAt(c).y)
      .attr('width', cell - 1.5).attr('height', cell - 1.5).attr('rx', 1)
      .on('mouseenter', (event, c) => showCard(cardRows('Input number ' + c, [['value', c === view.c ? '1' : '0'], ['click', 'ask for weight #' + c]]), event))
      .on('mouseleave', hideCard)
      .on('click', (event, c) => view.pick(c))
    gIn.append('text').attr('class', 'aux-pill-small').attr('x', xIn + inW / 2).attr('y', gy - 8).attr('text-anchor', 'middle').text('weight c, one-hot: click one')
    const pw = inW, ph = Math.round(inW / 1.28)
    Object.assign(plane.style, { left: xIn + 'px', top: (yt - ph / 2) + 'px', width: pw + 'px', height: ph + 'px' })
    svg.append('text').attr('class', 'aux-pill-small').attr('data-mode', 'point').attr('x', xIn + inW / 2).attr('y', yt - ph / 2 - 8)
      .attr('text-anchor', 'middle').text('point (x, y): click the plane')
    view.planeBox = { x: xIn, y: yt - ph / 2, w: pw, h: ph }

    // fixed projections (dashed) from each input to its own units
    view.fans = svg.append('g')

    // every weight is a wire
    const wires = []
    for (let i = 0; i < d; i++) for (let j = 0; j < h1; j++) {
      wires.push({ k: i * h1 + j, part: i < dc ? 'w1q' : 'w1t', x1: xs[0] + n0 / 2, y1: y0(i), x2: xs[1] - hn / 2, y2: yh(j) })
    }
    for (let j = 0; j < h1; j++) for (let k = 0; k < h2; k++) {
      wires.push({ k: o2 + j * h2 + k, part: 'w2', x1: xs[1] + hn / 2, y1: yh(j), x2: xs[2] - hn / 2, y2: yh(k) })
    }
    for (let k = 0; k < h2; k++) {
      wires.push({ k: oV + k, part: 'v', x1: xs[2] + hn / 2, y1: yh(k), x2: xs[3] - hn / 2, y2: yOut[0] })
      for (let cls = 0; cls < 2; cls++) wires.push({ k: oU + 2 * k + cls, part: 'u', x1: xs[2] + hn / 2, y1: yh(k), x2: xs[3] - hn / 2, y2: yOut[1 + cls] })
    }
    view.sel = svg.append('g')
    view.wires = svg.append('g').selectAll('path').data(wires).join('path')
      .attr('class', 'aux-wire').attr('d', w => wirePathAux(w.x1, w.y1, w.x2, w.y2))
      .on('mouseenter', (event, w) => {
        d3.select(event.currentTarget).classed('hot', true)
        showCard(cardRows('Weight #' + w.k, [
          ['part', PART_NAMES[w.part]], ['value θ', fmt(view.th()[w.k], 4)], ['its guess f(' + w.k + ')', fmt(view.f()[w.k], 4)]
        ], 'click to ask the network for this weight'), event)
      })
      .on('mouseleave', event => {
        d3.select(event.currentTarget).classed('hot', false)
        hideCard()
      })
      .on('click', (event, w) => view.pick(w.k))

    // neurons as squares, each with a picture drawn on the canvas underneath
    const nodes = []
    for (let i = 0; i < d; i++) nodes.push({ l: 0, i, x: xs[0], y: y0(i), s: n0, use: i < dc ? 'weight' : 'point' })
    for (let j = 0; j < h1; j++) nodes.push({ l: 1, i: j, x: xs[1], y: yh(j), s: hn })
    for (let k = 0; k < h2; k++) nodes.push({ l: 2, i: k, x: xs[2], y: yh(k), s: hn })
    nodes.push({ l: 3, i: 0, x: xs[3], y: yOut[0], s: hn, use: 'weight', label: 'f(c)' })
    nodes.push({ l: 3, i: 1, x: xs[3], y: yOut[1], s: hn, use: 'point', label: 'top' })
    nodes.push({ l: 3, i: 2, x: xs[3], y: yOut[2], s: hn, use: 'point', label: 'bottom' })
    nodes.push({ l: 4, i: 0, x: xT, y: yOut[0], s: hn, use: 'weight', label: 'θ_c' })
    view.nodes = nodes
    view.nodeRects = svg.append('g').selectAll('rect').data(nodes).join('rect')
      .attr('class', d => 'aux-br-node' + (d.l === 3 || d.l === 4 ? ' out' : ''))
      .attr('x', d => d.x - d.s / 2).attr('y', d => d.y - d.s / 2).attr('width', d => d.s).attr('height', d => d.s).attr('rx', d => d.l === 0 ? 3 : 6)
      .on('mouseenter', (event, d) => showCard(nodeCard(d, event), event))
      .on('mousemove', (event, d) => showCard(nodeCard(d, event), event))
      .on('mouseleave', hideCard)
    view.nums = svg.append('g').selectAll('text').data(nodes.filter(d => d.l > 0)).join('text')
      .attr('class', 'node-num').attr('x', d => d.x).attr('y', d => d.y + d.s / 2 + 11).attr('text-anchor', 'middle')
    svg.append('g').selectAll('text').data(nodes.filter(d => d.label)).join('text')
      .attr('class', 'aux-out-label').attr('x', d => d.x + d.s / 2 + 8).attr('y', d => d.y + 4)
      .text(d => d.label === 'θ_c' ? '' : d.label)
    svg.append('path').attr('class', 'compare-line').attr('data-use', 'weight')
      .attr('d', 'M' + (xs[3] + hn / 2 + 44) + ',' + yOut[0] + 'L' + (xT - hn / 2 - 6) + ',' + yOut[0])
    svg.append('text').attr('class', 'compare-label').attr('data-use', 'weight')
      .attr('x', (xs[3] + hn / 2 + 44 + xT - hn / 2) / 2).attr('y', yOut[0] - 8).attr('text-anchor', 'middle').text('match?')
    svg.selectAll('.aux-band').raise()
    view.update()
  }

  view.th = () => view.trio.state[view.k].th
  view.f = () => view.trio.f[view.k]

  // every neuron's value for every input of the current mode: vals[node index][input index]
  function pictures() {
    const trio = view.trio, net = trio.net, th = view.th(), b = AUX.mkBuf(net), p = [0, 0]
    const nodes = view.nodes, cols = PIC_COLS[view.mode]
    const count = view.mode === 'weight' ? net.N : cols * PIC_ROWS
    const vals = nodes.map(() => new Float64Array(count))
    for (let s = 0; s < count; s++) {
      let z0, out
      if (view.mode === 'weight') {
        const f = AUX.predW(net, th, s, b)
        z0 = net.Zc[s]
        out = [f, NaN, NaN, th[s]]
      } else {
        const x = XR[0] + ((s % cols) + 0.5) / cols * (XR[1] - XR[0])
        const y = YR[1] - (Math.floor(s / cols) + 0.5) / PIC_ROWS * (YR[1] - YR[0])
        z0 = AUX.zx(net, [x, y])
        AUX.predX(net, th, z0, b, p)
        out = [NaN, p[0], p[1], NaN]
      }
      nodes.forEach((d, n) => {
        let v
        if (d.l === 0) v = view.mode === 'weight' ? (d.i < net.dc ? z0[d.i] : 0) : (d.i < net.dc ? 0 : z0[d.i - net.dc])
        else if (d.l === 1) v = b.a1[d.i]
        else if (d.l === 2) v = b.a2[d.i]
        else if (d.l === 3) v = out[d.i]
        else v = out[3]
        vals[n][s] = v
      })
    }
    return vals
  }

  // the values for the one chosen input (weight c, or the probe point)
  function current() {
    const trio = view.trio, net = trio.net, th = view.th(), b = AUX.mkBuf(net), p = [0, 0]
    let z0, out
    if (view.mode === 'weight') {
      out = [AUX.predW(net, th, view.c, b), NaN, NaN, th[view.c]]
      z0 = net.Zc[view.c]
    } else {
      z0 = AUX.zx(net, opts.probe())
      AUX.predX(net, th, z0, b, p)
      out = [NaN, p[0], p[1], NaN]
    }
    return view.nodes.map(d => {
      if (d.l === 0) return view.mode === 'weight' ? (d.i < net.dc ? z0[d.i] : 0) : (d.i < net.dc ? 0 : z0[d.i - net.dc])
      if (d.l === 1) return b.a1[d.i]
      if (d.l === 2) return b.a2[d.i]
      if (d.l === 3) return out[d.i]
      return out[3]
    })
  }

  function paint(values, d, max, isProb) {
    const cols = PIC_COLS[view.mode]
    const rows = view.mode === 'weight' ? Math.ceil(values.length / cols) : PIC_ROWS
    if (small.width !== cols || small.height !== rows) {
      small.width = cols
      small.height = rows
    }
    const img = sctx.createImageData(cols, rows)
    for (let s = 0; s < cols * rows; s++) {
      let rgb = [245, 245, 247]
      if (s < values.length) {
        if (isProb) {
          // a class output: white at 0, its moon's color at 1
          const m = d3.rgb(MOON[d.i - 1]), q = Math.max(0, Math.min(1, values[s]))
          rgb = [255 + (m.r - 255) * q, 255 + (m.g - 255) * q, 255 + (m.b - 255) * q]
        } else rgb = colorFor(values[s], max)
      }
      img.data.set([rgb[0], rgb[1], rgb[2], 255], s * 4)
    }
    sctx.putImageData(img, 0, 0)
    const left = d.x - d.s / 2, top = d.y - d.s / 2
    tctx.save()
    tctx.beginPath()
    tctx.roundRect(left, top, d.s, d.s, d.l === 0 ? 3 : 6)
    tctx.clip()
    tctx.imageSmoothingEnabled = false
    tctx.drawImage(small, left, top, d.s, d.s)
    // mark the chosen input inside the picture
    if (d.s >= 14) {
      tctx.strokeStyle = '#1d1d1f'
      tctx.lineWidth = 1.2
      if (view.mode === 'weight') {
        const cw = d.s / cols, chh = d.s / rows
        tctx.strokeRect(left + (view.c % cols) * cw, top + Math.floor(view.c / cols) * chh, cw, chh)
      } else {
        const pr = opts.probe()
        const px = left + (pr[0] - XR[0]) / (XR[1] - XR[0]) * d.s, py = top + (YR[1] - pr[1]) / (YR[1] - YR[0]) * d.s
        tctx.beginPath()
        tctx.arc(px, py, 2, 0, 7)
        tctx.stroke()
      }
    }
    tctx.restore()
  }

  // the input square or plane point under the mouse inside a neuron's picture
  function pictureAt(event, d) {
    const [mx, my] = d3.pointer(event, svg.node())
    const u = (mx - (d.x - d.s / 2)) / d.s, v = (my - (d.y - d.s / 2)) / d.s
    if (u < 0 || u >= 1 || v < 0 || v >= 1) return null
    if (view.mode === 'weight') {
      const c = Math.floor(v * Math.ceil(view.trio.net.N / 21)) * 21 + Math.floor(u * 21)
      return c < view.trio.net.N ? { s: c, text: 'weight #' + c } : null
    }
    const col = Math.floor(u * PIC_COLS.point), row = Math.floor(v * PIC_ROWS)
    const x = XR[0] + (col + 0.5) / PIC_COLS.point * (XR[1] - XR[0]), y = YR[1] - (row + 0.5) / PIC_ROWS * (YR[1] - YR[0])
    return { s: row * PIC_COLS.point + col, text: 'point (' + x.toFixed(2) + ', ' + y.toFixed(2) + ')' }
  }

  function nodeName(d) {
    const net = view.trio.net
    if (d.l === 0) return d.i < net.dc ? 'Coordinate unit ' + (d.i + 1) : 'Input unit ' + (d.i - net.dc + 1)
    if (d.l === 1 || d.l === 2) return 'Neuron ' + (d.i + 1) + ' of hidden ' + d.l
    if (d.l === 4) return 'The real weight θ'
    return ['The weight guess f(c)', 'P(top moon)', 'P(bottom moon)'][d.i]
  }

  function nodeCard(d, event) {
    const n = view.nodes.indexOf(d)
    const sq = view.pics ? pictureAt(event, d) : null
    const input = view.mode === 'weight' ? 'weight #' + view.c : 'the probe point'
    const rows = [['for ' + input, fmt(view.now[n], 4)]]
    if (sq) rows.push(['for ' + sq.text, fmt(view.pics[n][sq.s], 4)])
    const unused = d.use && d.use !== view.mode
    return cardRows(nodeName(d), rows, unused ? 'not used in this mode' :
      view.mode === 'weight' ? 'the picture has one square per weight, #0 at the top left' : 'the picture is this neuron over the whole plane')
  }

  view.pick = function (c) {
    view.c = c
    if (view.mode !== 'weight') return view.setMode('weight')
    view.update()
  }

  view.setMode = function (m) {
    view.mode = m
    if (opts.onMode) opts.onMode(m)
    view.update()
  }

  view.setNet = function (k) {
    view.k = k
    view.update()
  }

  view.update = function () {
    if (!view.trio) return
    const trio = view.trio, net = trio.net, th = view.th(), mode = view.mode
    const { o2, oV, oU, N } = net
    let big = 0
    for (let k = 0; k < N; k++) big = Math.max(big, Math.abs(th[k]))
    const wmax = auxNice(big)
    const usedBy = w => (w.part === 'w1q' || w.part === 'v') ? 'weight' : (w.part === 'w1t' || w.part === 'u') ? 'point' : 'both'
    view.wires.attr('stroke', w => divergingColor(th[w.k], wmax))
      .attr('stroke-width', w => 0.5 + 2.6 * Math.min(1, Math.abs(th[w.k]) / wmax))
      .classed('off', w => usedBy(w) !== 'both' && usedBy(w) !== mode)

    // pictures
    view.pics = pictures()
    view.now = current()
    tctx.clearRect(0, 0, view.W, view.H)
    const layerMax = l => {
      let m = 0
      view.nodes.forEach((d, n) => { if (d.l === l) for (const v of view.pics[n]) if (isFinite(v)) m = Math.max(m, Math.abs(v)) })
      return auxNice(m)
    }
    const maxes = [layerMax(0), layerMax(1), layerMax(2)]
    view.nodes.forEach((d, n) => {
      if (d.use && d.use !== mode) return
      if (d.l <= 2) paint(view.pics[n], d, maxes[d.l], false)
      else if (d.l === 3 && d.i > 0) paint(view.pics[n], d, 1, true)
      else paint(view.pics[n], d, wmax, false)
    })
    view.nodeRects.classed('off', d => d.use && d.use !== mode)
    view.nums.text(d => {
      const v = view.now[view.nodes.indexOf(d)]
      return (d.use && d.use !== mode) || !isFinite(v) ? '' : fmt(v, 2)
    })
    svg.selectAll('[data-mode]').classed('off', function () { return this.getAttribute('data-mode') !== mode })
    svg.selectAll('[data-use]').classed('off', function () { return this.getAttribute('data-use') !== mode })
    view.cells.classed('on', c => mode === 'weight' && c === view.c)

    // dashed fixed projections from the active input to its units
    view.fans.selectAll('*').remove()
    const dc = net.dc
    const from = mode === 'weight' ? view.cellAt(view.c) : null
    const pr = opts.probe(), pb = view.planeBox
    const sx = mode === 'weight' ? from.x + 7 : pb.x + (pr[0] - XR[0]) / (XR[1] - XR[0]) * pb.w
    const sy = mode === 'weight' ? from.y + 3 : pb.y + (YR[1] - pr[1]) / (YR[1] - YR[0]) * pb.h
    for (let i = 0; i < net.d; i++) {
      if ((mode === 'weight') !== (i < dc)) continue
      view.fans.append('path').attr('class', 'pwire').attr('d', wirePathAux(sx, sy, view.xs[0] - view.n0 / 2, view.y0(i)))
    }

    // weight mode: outline the chosen weight's own wire
    view.sel.selectAll('*').remove()
    if (mode === 'weight') {
      const w = view.wires.data().find(x => x.k === view.c)
      if (w) view.sel.append('path').attr('class', 'wire-sel').attr('d', wirePathAux(w.x1, w.y1, w.x2, w.y2))
        .attr('stroke-width', 0.5 + 2.6 * Math.min(1, Math.abs(th[w.k]) / wmax) + 5)
    }
    drawPlane()
    if (opts.onUpdate) opts.onUpdate(view)
  }

  // the small input plane: moons and the probe
  function drawPlane() {
    const pb = view.planeBox, dpr = window.devicePixelRatio || 1
    plane.width = Math.round(pb.w * dpr)
    plane.height = Math.round(pb.h * dpr)
    const g = plane.getContext('2d')
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.fillStyle = '#fff'
    g.fillRect(0, 0, pb.w, pb.h)
    const tr = view.trio.tr
    const X = x => (x - XR[0]) / (XR[1] - XR[0]) * pb.w, Y = y => (YR[1] - y) / (YR[1] - YR[0]) * pb.h
    for (let n = 0; n < tr.X.length; n++) {
      g.beginPath()
      g.arc(X(tr.X[n][0]), Y(tr.X[n][1]), 2.4, 0, 7)
      g.fillStyle = MOON[tr.Y[n]]
      g.fill()
    }
    const pr = opts.probe()
    g.lineWidth = 2
    g.strokeStyle = '#1d1d1f'
    g.beginPath()
    g.arc(X(pr[0]), Y(pr[1]), 6, 0, 7)
    g.stroke()
    plane.classList.toggle('off', view.mode !== 'point')
  }

  return view
}

function wirePathAux(x1, y1, x2, y2) {
  const mx = (x1 + x2) / 2
  return 'M' + x1 + ',' + y1 + 'C' + mx + ',' + y1 + ' ' + mx + ',' + y2 + ' ' + x2 + ',' + y2
}

// ---------- the playground ----------

const aux = { ui: {}, probe: [-0.55, 0.12], acc: 0, lastDraw: 0 }

function auxChoice(label, options, value, onChange) {
  const box = el('label', 'pg-opt')
  box.appendChild(el('span', 'pg-label', label))
  const sel = el('select')
  for (const [v, text] of options) {
    const o = el('option', '', text)
    o.value = String(v)
    sel.appendChild(o)
  }
  sel.value = String(value)
  sel.addEventListener('change', () => {
    const picked = options.find(p => String(p[0]) === sel.value)
    sel.blur()
    onChange(picked[0])
  })
  box.appendChild(sel)
  return box
}

function startAuxPlayground() {
  const root = document.getElementById('auxplay')
  const ui = aux.ui
  aux.settings = Object.assign({}, AUX_PLAY_DEFAULTS)
  aux.trio = makeTrio(aux.settings)

  const bar = el('div', 'pg-bar')
  root.appendChild(bar)
  const run = el('div', 'pg-run')
  bar.appendChild(run)
  ui.reset = el('button', 'pg-round small', icon('reset'))
  ui.reset.setAttribute('aria-label', 'Reset the weights')
  ui.reset.addEventListener('click', () => { auxPause(); aux.trio.reset(); auxDraw(true) })
  ui.play = el('button', 'pg-round big', icon('play'))
  ui.play.setAttribute('aria-label', 'Train or pause')
  ui.play.addEventListener('click', () => aux.loop.running ? auxPause() : auxRun())
  ui.step = el('button', 'pg-round small', icon('step'))
  ui.step.setAttribute('aria-label', 'One epoch')
  ui.step.addEventListener('click', () => {
    auxPause()
    aux.trio.train(1)
    aux.trio.measure()
    auxDraw(true)
  })
  ui.epoch = el('div', 'pg-epoch', '<span class="pg-label">Epoch</span><b>000,000</b>')
  for (const b of [ui.reset, ui.play, ui.step, ui.epoch]) run.appendChild(b)

  const opts = el('div', 'pg-opts')
  bar.appendChild(opts)
  opts.appendChild(auxChoice('Task weight <i class="gr">λ</i>', [0.01, 0.1, 1, 10].map(v => [v, String(v)]), aux.settings.lam, v => {
    aux.settings.lam = v
    auxNote()
  }))
  opts.appendChild(auxChoice('Learning rate (Adam)', [0.001, 0.003, 0.01].map(v => [v, String(v)]), aux.settings.lr, v => {
    aux.settings.lr = v
  }))
  opts.appendChild(auxChoice('Epochs per frame', [0.5, 1, 2, 5].map(v => [v, String(v)]), aux.settings.spd, v => {
    aux.settings.spd = v
  }))
  opts.appendChild(auxChoice('Moon noise', [[0.06, 'low'], [0.12, 'medium'], [0.2, 'high']], aux.settings.noise, v => {
    aux.settings.noise = v
    auxRebuild()
  }))
  const scales = el('div', 'aux-sliders')
  const scaleSlider = (label, key, max) => {
    const s = slider(label, 0.05, max, 0.01, aux.settings[key], v => v.toFixed(2), v => {
      aux.settings[key] = v
      aux.trio.setScale()
      auxDraw(true)
    })
    s.classList.add('pg-slider')
    return s
  }
  scales.appendChild(scaleSlider('Coordinate scale <i class="gr">α</i>', 'ac', 3))
  scales.appendChild(scaleSlider('Point scale <i class="gr">α</i><sub>x</sub>', 'ax', 4))
  opts.appendChild(scales)
  const fresh = el('div', 'aux-bar-btns')
  fresh.appendChild(button('New moons', 'reset', () => { aux.settings.dseed++; auxRebuild() }, true))
  fresh.appendChild(button('New start weights', 'reset', () => { aux.settings.wseed++; auxRebuild() }, true))
  opts.appendChild(fresh)

  const noteRow = el('div', 'pg-note-row')
  root.appendChild(noteRow)
  ui.note = el('div', 'pg-note')
  noteRow.appendChild(ui.note)

  const cols = el('div', 'pg-cols aux-cols')
  root.appendChild(cols)
  ui.cols = {}
  for (const k of AUX_KEYS) {
    const c = {}
    const col = el('div', 'pg-col aux-col')
    cols.appendChild(col)
    col.appendChild(el('div', 'pg-head aux-head', '<span class="aux-dot" style="background:' + AUX_NETS[k].color + '"></span>' + AUX_NETS[k].name))
    col.appendChild(el('p', 'pg-text', AUX_NETS[k].sub))
    const stats = el('div', 'pg-stats')
    col.appendChild(stats)
    c.acc = stat('Test accuracy')
    c.q = stat('Quine error')
    stats.appendChild(c.acc)
    stats.appendChild(c.q)
    c.verdict = el('div', 'aux-status')
    col.appendChild(c.verdict)
    c.map = moonMap(col, p => { aux.probe = p; auxDraw(true) })
    c.probe = el('div', 'pg-small aux-probe')
    col.appendChild(c.probe)
    col.appendChild(el('div', 'pg-label aux-sc-label', 'Its guess for every weight'))
    c.scatter = weightScatter(col, 250)
    ui.cols[k] = c
  }
  const legend = el('div', 'aux-keys aux-pg-legend', moonLegend() + groupLegend() +
    '<span class="key">Shading is the predicted moon. Click a map to move the probe.</span>')
  root.appendChild(legend)

  // the network browser under the three columns
  const br = el('div', 'aux-br-wrap')
  root.appendChild(br)
  const brHead = el('div', 'aux-br-head')
  br.appendChild(brHead)
  brHead.appendChild(el('div', 'pg-head', 'Network browser'))
  const pickNet = el('div', 'aux-br-pick')
  pickNet.appendChild(el('span', 'pg-label', 'Network'))
  pickNet.appendChild(segmented(AUX_KEYS.map(k => [k, AUX_NETS[k].name, AUX_NETS[k].color]), 'rl', k => aux.browser.setNet(k)))
  brHead.appendChild(pickNet)
  const pickMode = el('div', 'aux-br-pick')
  pickMode.appendChild(el('span', 'pg-label', 'Ask it about'))
  ui.modeSeg = segmented([['weight', 'a weight c'], ['point', 'a point (x, y)']], 'weight', m => aux.browser.setMode(m))
  pickMode.appendChild(ui.modeSeg)
  brHead.appendChild(pickMode)
  ui.brText = el('p', 'pg-text aux-br-text')
  br.appendChild(ui.brText)
  aux.browser = auxBrowser(br, {
    probe: () => aux.probe,
    onProbe: p => {
      aux.probe = p
      if (aux.browser.mode !== 'point') {
        aux.browser.mode = 'point'
        syncModeSeg()
      }
      auxDraw(true)
    },
    onMode: () => syncModeSeg(),
    onUpdate: v => {
      ui.brText.innerHTML = v.mode === 'weight'
        ? 'Asking for <b>weight #' + v.c + '</b>: the 1 in the one-hot input picks its row of the fixed projection, which fills the ' +
          '8 coordinate units only. Each neuron’s picture is its value for <b>every</b> weight c, one square each. The input units, ' +
          'their wires and the class head are dimmed: this question never uses them. Click a wire or a square to ask for another weight.'
        : 'Asking about <b>a point</b>: its projection fills the 12 input units only. Each neuron’s picture is its value over the ' +
          '<b>whole plane</b>. The coordinate units, their wires and the weight head are dimmed: this question never uses them. ' +
          'Click the small plane, or any map above, to move the point.'
    }
  })
  aux.browser.build(aux.trio)

  aux.loop = makeLoop(auxFrame)
  const watcher = new IntersectionObserver(entries => {
    for (const e of entries) if (!e.isIntersecting) auxPause()
  }, { threshold: 0.25 })
  watcher.observe(root)
  window.addEventListener('resize', () => {
    aux.browser.build(aux.trio)
    auxDraw(true)
  })
  auxNote()
  auxDraw(true)
}

// keep the mode buttons in step when the browser switches mode by itself (clicking a wire or the plane)
function syncModeSeg() {
  const want = aux.browser.mode === 'weight' ? 0 : 1
  Array.from(aux.ui.modeSeg.children).forEach((b, i) => b.classList.toggle('on', i === want))
}

function auxRebuild() {
  auxPause()
  aux.trio.build()
  auxDraw(true)
}

function auxRun() {
  aux.acc = 0
  aux.loop.start()
  setButtonIcon(aux.ui.play, 'pause')
  auxDraw(false)
}

function auxPause() {
  aux.loop.stop()
  setButtonIcon(aux.ui.play, 'play')
}

function setButtonIcon(b, name) {
  b.innerHTML = icon(name)
}

function auxFrame() {
  aux.acc += aux.settings.spd
  const n = Math.floor(aux.acc + 1e-9)
  aux.acc -= n
  if (n) {
    aux.trio.train(n)
    aux.trio.measure()
    auxDraw(false)
  }
  if (aux.trio.epoch >= 20000) {
    auxPause()
    auxDraw(true)
    return false
  }
}

function auxNote() {
  aux.ui.note.innerHTML = 'All three start from the <b>same weights</b> and see the <b>same points</b>. The quines minimise ' +
    '<b>L<sub>SR</sub> + ' + aux.settings.lam + '&middot;L<sub>task</sub></b>; the classifier only L<sub>task</sub>.'
}

function auxDraw(full) {
  const trio = aux.trio
  aux.ui.epoch.querySelector('b').textContent = epochText(trio.epoch)
  for (const k of AUX_KEYS) {
    const c = aux.ui.cols[k]
    c.acc.set(auxPct(trio.t[k].acc))
    c.q.set(auxNum(trio.q[k].rel))
    const [kind, text] = trio.verdict(k)
    c.verdict.className = 'aux-status ' + kind
    c.verdict.textContent = text
  }
  // the maps and scatters are the slow part: redraw them a few times a second while training
  const now = performance.now()
  if (!full && now - aux.lastDraw < 150) return
  aux.lastDraw = now
  for (const k of AUX_KEYS) {
    const c = aux.ui.cols[k], th = trio.state[k].th
    const q = c.map.draw(trio, th, aux.probe)
    if (q !== null) c.probe.innerHTML = probeText(aux.probe, q)
    c.scatter.draw(th, trio.f[k], trio.groups)
  }
  if (aux.browser) aux.browser.update()
}
