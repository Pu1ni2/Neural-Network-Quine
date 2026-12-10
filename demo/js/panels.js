// The experiment panels. The Experiment menu calls PANELS[name](container) with an empty div,
// and the panel builds one experiment there, at the paper's size, with its key graphs side by side.
// Each panel returns { leave() }, which stops every loop and timer it started.

const PANEL_GAP = 30
const PANEL_OPTS = ['sgd', 'momentum', 'adam', 'adagrad', 'adamax', 'rmsprop']

// what the paper reports (Chang & Lipson 2018)
const PANEL_PAPER = { adamaxStart: 90.16, adamaxEnd: 32.10, q: 6.44, regenT1: 0.86, regenQ: 10.06 }

// worked out once in this page, then kept for the next time a panel is opened
let panelAlpha100 = null
let panelHealRates = null
let panelCopies = null

// ---------- pieces every panel uses ----------

function panelHead(container, eyebrow, title, text) {
  const head = el('div', 'panel-head')
  head.appendChild(el('p', 'panel-eyebrow', eyebrow))
  head.appendChild(el('h3', 'panel-title', title))
  const p = el('p', 'panel-text', text)
  head.appendChild(p)
  container.appendChild(head)
  return p
}

function panelRow(container) {
  const row = el('div', 'panel-row')
  container.appendChild(row)
  return row
}

// pixel widths for the boxes of one row, from their shares of the row
function panelWidths(container, shares) {
  const free = (container.clientWidth || 1300) - (shares.length - 1) * PANEL_GAP
  let sum = 0
  for (const s of shares) sum += s
  return shares.map(s => Math.floor(free * s / sum))
}

// a box in a row: a title line (with room for buttons on the right), then its visual
function panelBox(row, width, title) {
  const box = el('div', 'panel-box')
  box.style.width = width + 'px'
  box.appendChild(el('div', 'panel-box-head', '<div class="panel-box-title">' + title + '</div>'))
  row.appendChild(box)
  return box
}

function boxHead(box) {
  return box.querySelector('.panel-box-head')
}

function setBoxTitle(box, html) {
  box.querySelector('.panel-box-title').innerHTML = html
}

function boxActions(box, buttons) {
  const actions = el('div', 'actions')
  for (const b of buttons) actions.appendChild(b)
  boxHead(box).appendChild(actions)
}

function liveTag(running) {
  return '<span class="live-tag' + (running ? ' running' : '') + '">Live</span>'
}

// the color key for weights, from -max to +max
function panelLegend(max) {
  const stops = []
  for (let i = 0; i <= 10; i++) stops.push(divergingColor((i / 10) * 2 - 1, 1))
  return el('div', 'legend', '<span>&minus;' + max + '</span><span class="bar" style="background:linear-gradient(to right,' +
    stops.join(',') + ')"></span><span>+' + max + '</span>')
}

function panelKey(color, text, kind) {
  const mark = kind === 'dot' ? '<i class="dot-mark" style="background:' + color + '"></i>' : '<i style="background:' + color + '"></i>'
  return '<span class="key">' + mark + text + '</span>'
}

// calls done(guesses) when the guesses for saved weights are ready. live.js works them out in the
// background; if it has not got to them yet, they are finished here a slice per frame, so nothing freezes
function panelGuesses(name, done) {
  const loop = makeLoop(() => {
    const job = guessJob(name)
    guessSome(job, 8)
    if (!job.done) return
    done(savedGuesses(name))
    return false
  })
  if (guessJob(name).done) done(savedGuesses(name))
  else loop.start()
  return loop
}

// det values go from 1e-1 to 1e35, so the chart uses sign * log10(1 + |det|)
function panelSignedLog(sign, log) {
  const v = log > 15 ? log : Math.log10(1 + Math.pow(10, log))
  return sign * v
}

// average in log space over the last k points, so the noisy curves are easier to read
function panelSmoothLog(values, k) {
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

function panelPowerText(v) {
  if (v === 0) return '0'
  const sup = '⁰¹²³⁴⁵⁶⁷⁸⁹'
  const digits = String(Math.abs(v)).split('').map(d => sup[Number(d)]).join('')
  return (v > 0 ? '+' : '−') + '10' + digits
}

// ---------- the panels ----------

const PANELS = {

  // the paper's real network, with the numbers of the untrained network
  explore(container) {
    const loops = []
    const net = paperQuine()
    const cache = makeCache(100)
    panelHead(container, 'At the paper\'s size &middot; computed in this page', 'The real network has 20,100 weights to print.',
      'The playground above is this same design, made small enough to see every wire. At full size each weight gets an address of ' +
      '100 numbers, the layers are 100 wide, and the loss adds up the errors of all 20,100 weights. Hover a weight in W1, W2 or W3 to send its number through.')
    const row = panelRow(container)
    const box = panelBox(row, panelWidths(container, [1])[0], 'The paper\'s network before training, with its real numbers')
    boxHead(box).appendChild(panelLegend(0.1))
    const grid = el('div', 'pn-net')
    box.appendChild(grid)

    // each stage is a name, a picture and a line below, in one column of the grid
    function stage(name, picture, sub) {
      grid.appendChild(el('div', 'pn-name', name))
      const holder = el('div', 'pn-vis')
      holder.appendChild(picture)
      grid.appendChild(holder)
      const below = el('div', 'pn-sub', sub)
      grid.appendChild(below)
      return below
    }
    function op(text) {
      stage('', el('div', 'pn-op', text), '')
    }
    function matrix(cols, rows, scale, width) {
      const holder = el('div', 'pn-mat')
      const canvas = cellCanvas(holder, cols, rows, scale)
      if (width) canvas.style.width = width + 'px'
      const ring = el('div', 'pn-ring')
      holder.appendChild(ring)
      return { holder, canvas, ring }
    }

    const pill = el('div', 'pn-pill')
    stage('weight number c', pill, 'one of 20,100')
    op('&rarr;')
    const hot = el('div', 'pn-hot')
    const tick = el('div', 'pn-tick')
    hot.appendChild(tick)
    stage('one-hot', hot, '20,100 long,<br>a single 1')
    op('&times;')
    // P has 20,100 rows. The picture shows every 126th of them and marks row c
    const P = matrix(100, 160, 1, 40)
    const sample = new Float32Array(100 * 160)
    for (let r = 0; r < 160; r++) {
      const from = Math.floor(r * net.n / 160) * 100
      for (let j = 0; j < 100; j++) sample[r * 100 + j] = net.proj[from + j]
    }
    P.canvas.draw(sample, 0.1)
    P.ring.className = 'pn-mark'
    stage('P', P.holder, '20,100 &times; 100<br>random, never trained')
    op('=')
    const address = matrix(1, 100, 1.6, 12)
    stage('address', address.holder, 'row c of P<br>100 numbers')
    op('SELU')
    const w1 = matrix(100, 100, 1.6)
    w1.canvas.draw(net.theta.subarray(0, 10000), 0.1)
    stage('W1', w1.holder, '100 &times; 100<br>10,000 weights')
    op('SELU')
    const w2 = matrix(100, 100, 1.6)
    w2.canvas.draw(net.theta.subarray(10000, 20000), 0.1)
    stage('W2', w2.holder, '100 &times; 100<br>10,000 weights')
    op('SELU')
    const w3 = matrix(1, 100, 1.6, 12)
    w3.canvas.draw(net.theta.subarray(20000), 0.1)
    stage('W3', w3.holder, '1 &times; 100<br>100 weights')
    op('=')
    const guess = el('div', 'pn-cell')
    const guessText = stage('guess f(c)', guess, '')
    op('vs')
    const real = el('div', 'pn-cell')
    const realText = stage('weight &theta;<sub>c</sub>', real, '')

    const foot = el('div', 'pn-loss')
    foot.appendChild(el('div', 'pn-formula', 'loss = &Sigma;<sub>c</sub> ( f(c) &minus; &theta;<sub>c</sub> )&sup2;' +
      '<span>added up over all 20,100 weights c</span>'))
    const sOne = stat('This weight, ( f(c) &minus; &theta;<sub>c</sub> )&sup2;')
    const sAll = stat('All 20,100 weights, before training')
    sAll.set('&hellip;')
    foot.append(sOne, sAll)
    box.appendChild(foot)

    // the matrices that hold the weights: where each starts, and how many columns it has
    const parts = [[w1, 0, 100], [w2, 10000, 100], [w3, 20000, 1]]
    function select(c) {
      const f = forward(net, net.theta, c, cache)
      const theta = net.theta[c]
      pill.textContent = c.toLocaleString()
      tick.style.top = (c / net.n * 160 - 1.5) + 'px'
      P.ring.style.top = (c / net.n * 160 - 1) + 'px'
      address.canvas.draw(net.proj.subarray(c * 100, c * 100 + 100), 0.1)
      guess.style.background = divergingColor(f, 0.1)
      real.style.background = divergingColor(theta, 0.1)
      guessText.textContent = fmt(f, 4)
      realText.textContent = fmt(theta, 4)
      sOne.set(defaultFormat((f - theta) * (f - theta)))
      for (const [m, start, cols] of parts) {
        const i = c - start
        const inside = i >= 0 && i < cols * 100
        m.ring.style.display = inside ? 'block' : 'none'
        if (!inside) continue
        const x = cols === 1 ? 0 : i % 100
        const y = cols === 1 ? i : Math.floor(i / 100)
        m.ring.style.left = (x * 1.6 - 4) + 'px'
        m.ring.style.top = (y * 1.6 - 4) + 'px'
        m.ring.style.width = ((cols === 1 ? 12 : 1.6) + 8) + 'px'
        m.ring.style.height = (1.6 + 8) + 'px'
      }
      return f
    }
    for (const [m, start] of parts) {
      m.holder.classList.add('hover')
      m.canvas.addEventListener('mousemove', e => {
        const i = m.canvas.cellAt(e)
        if (i < 0) return hideCard()
        const c = start + i
        const f = select(c)
        const p = weightPlace(c)
        showCard(cardRows('Weight ' + c.toLocaleString(), [
          ['place', p.layer + ' [' + p.row + ', ' + p.col + ']'], ['weight θ', fmt(net.theta[c], 4)], ['guess f(c)', fmt(f, 4)]
        ]), e)
      })
      m.canvas.addEventListener('mouseleave', hideCard)
    }
    select(4321)
    loops.push(panelGuesses('start', pred => sAll.set(fmtNum(metrics(net.theta, pred).loss, 2))))

    return {
      leave() {
        for (const l of loops) l.stop()
        hideCard()
      }
    }
  },

  // paper experiment 1, Figure 4: six optimizers
  gradients(container) {
    const opt = RUNS.opt
    const long = RUNS.adamax_long
    const end = long.loss.length - 1
    const finals = PANEL_OPTS.map(n => opt[n].loss[opt[n].loss.length - 1])
    let best = 0
    for (let i = 1; i < finals.length; i++) if (finals[i] < finals[best]) best = i
    // Adagrad is lowest here, then it turns back up
    let low = 1
    for (let i = 1; i < opt.adagrad.loss.length; i++) if (opt.adagrad.loss[i] < opt.adagrad.loss[low]) low = i
    const rms = finals[PANEL_OPTS.indexOf('rmsprop')]
    const one = v => fmtNum(v, 1)
    panelHead(container, 'At the paper\'s size &middot; our saved PyTorch runs', 'Adamax wins, as in the paper\'s Figure 4.',
      'Six optimizers, all from the same start. After 30 epochs <b>' + SERIES[PANEL_OPTS[best]].label + '</b> is lowest (' + one(finals[best]) +
      '), <b>RMSprop</b> blows up (' + one(rms) + ') and <b>Adagrad</b> turns back up after epoch ' + opt.adagrad.epoch[low] +
      '. Over 100 epochs Adamax goes <b>' + one(long.loss[0]) + ' &rarr; ' + one(long.loss[end]) + '</b>, the paper ' +
      PANEL_PAPER.adamaxStart.toFixed(2) + ' &rarr; ' + PANEL_PAPER.adamaxEnd.toFixed(2) + '.')
    const row = panelRow(container)
    const [w1, w2] = panelWidths(container, [0.6, 0.4])

    const b1 = panelBox(row, w1, 'Six optimizers, 30 epochs each')
    const six = lineChart(b1, {
      width: w1, height: 370, yLog: true, yDomain: [10, 1000], xDomain: [0, 30], xName: 'epoch', xLabel: 'epoch',
      yLabel: 'loss, log scale', margin: { right: 130 }, valueFormat: one
    })
    six.update(PANEL_OPTS.map(n => ({ id: n, label: SERIES[n].label, color: SERIES[n].color, values: points(opt[n], 'loss') })), {
      notes: [{ x: opt.adagrad.epoch[low], y: opt.adagrad.loss[low], text: 'Adagrad turns back up', dx: 40, dy: -54, anchor: 'start' }]
    })

    const b2 = panelBox(row, w2, 'Adamax for 100 epochs, ours and the paper\'s')
    const chart = lineChart(b2, {
      width: w2, height: 226, yLog: true, yDomain: [20, 200], yTicks: [20, 50, 100, 200], xDomain: [0, 100], xName: 'epoch',
      xLabel: 'epoch', yLabel: 'loss, log scale', margin: { right: 84 }, valueFormat: one
    })
    chart.update([{ id: 'ours', label: 'ours', color: SERIES.adamax.color, values: points(long, 'loss') }], {
      notes: [
        { x: 0, y: PANEL_PAPER.adamaxStart, text: 'paper ' + PANEL_PAPER.adamaxStart.toFixed(2), dx: 44, dy: 6, anchor: 'start' },
        { x: 100, y: PANEL_PAPER.adamaxEnd, text: 'paper ' + PANEL_PAPER.adamaxEnd.toFixed(2), dx: -36, dy: -36, anchor: 'end' }
      ]
    })
    const table = el('table', 'pn-table')
    table.innerHTML = '<tr><th></th><th>Paper</th><th>Ours</th></tr>' +
      '<tr><td>Best optimizer</td><td>Adamax</td><td class="ours">' + SERIES[PANEL_OPTS[best]].label + '</td></tr>' +
      '<tr><td>RMSprop</td><td>blows up</td><td class="ours">blows up, ' + one(rms) + ' at epoch 30</td></tr>' +
      '<tr><td>Adamax, 100 epochs</td><td>' + PANEL_PAPER.adamaxStart.toFixed(2) + ' &rarr; ' + PANEL_PAPER.adamaxEnd.toFixed(2) +
      '</td><td class="ours">' + one(long.loss[0]) + ' &rarr; ' + one(long.loss[end]) + '</td></tr>' +
      '<tr><td>Score Q after 100 epochs</td><td>' + PANEL_PAPER.q.toFixed(2) + '</td><td class="ours">' + long.quotient[end].toFixed(2) + '</td></tr>'
    b2.appendChild(table)
    return { leave() { hideCard() } }
  },

  // paper experiment 2, Figure 5: random nudges
  hill(container) {
    const s = RUNS.hill_scratch
    const sgd = RUNS.hill_from_sgd
    const ada = RUNS.hill_from_adamax
    const last = h => h.loss[h.loss.length - 1]
    let best = 0
    for (let i = 1; i < s.loss.length; i++) if (s.loss[i] < s.loss[best]) best = i
    const one = v => fmtNum(v, 1)
    panelHead(container, 'At the paper\'s size &middot; our saved PyTorch runs', 'Random nudges stall, then make it worse.',
      'Hill-climbing adds tiny random noise (&sigma; = 3&times;10⁻⁵) to all 20,100 weights and keeps it only if 10 guesses get better. ' +
      'From the start the loss falls to <b>' + one(s.loss[best]) + '</b> by epoch ' + s.epoch[best] + ', then drifts back up to ' + one(last(s)) +
      '. The paper says it improves an SGD solution a lot; ours got worse, <b>' + one(sgd.loss[0]) + ' &rarr; ' + one(last(sgd)) + '</b>.')
    const row = panelRow(container)
    const [w1, w2] = panelWidths(container, [0.55, 0.45])

    const b1 = panelBox(row, w1, 'From the start: 1,000 epochs')
    const c1 = lineChart(b1, {
      width: w1, height: 370, xDomain: [0, 1000], yDomain: [0, 130], yFormat: d3.format('d'), xName: 'epoch', xLabel: 'epoch',
      yLabel: 'loss', margin: { right: 130 }, valueFormat: one
    })
    c1.update([{ id: 'h', label: 'from the start', color: '#1d1d1f', values: points(s, 'loss') }], {
      notes: [{ x: s.epoch[best], y: s.loss[best], text: 'best: ' + one(s.loss[best]) + ' at epoch ' + s.epoch[best], dx: 60, dy: -50, anchor: 'start' }]
    })

    const b2 = panelBox(row, w2, 'From a trained network: 100 epochs')
    const c2 = lineChart(b2, {
      width: w2, height: 290, xDomain: [0, 100], yDomain: [0, 130], yFormat: d3.format('d'), xName: 'epoch', xLabel: 'epoch',
      yLabel: 'loss', margin: { right: 130 }, valueFormat: one
    })
    c2.update([
      { id: 'sgd', label: 'from SGD', color: SERIES.sgd.color, values: points(sgd, 'loss') },
      { id: 'adamax', label: 'from Adamax', color: SERIES.adamax.color, values: points(ada, 'loss') }
    ], { notes: [{ x: 0, y: sgd.loss[0], text: 'both end higher than they started', dx: 30, dy: -44, anchor: 'start' }] })
    const claims = el('div', 'pn-claims')
    claims.innerHTML = '<span class="who">Paper</span><span>hill-climbing improves an SGD solution a lot</span>' +
      '<span class="who">Ours</span><span>' + status(false, 'worse: from SGD ' + one(sgd.loss[0]) + ' &rarr; ' + one(last(sgd)) +
      ', from Adamax ' + one(ada.loss[0]) + ' &rarr; ' + one(last(ada))) + '</span>'
    b2.appendChild(claims)
    return { leave() { hideCard() } }
  },

  // paper experiment 3, Figures 6 and 7: the guesses become the weights
  regen(container) {
    const t1 = RUNS.regen_T1
    const t0 = RUNS.regen_T0
    const end = t1.loss.length - 1
    let top = 0
    for (let i = 0; i < t0.loss.length; i++) if (t0.loss[i] !== null) top = i
    const power = '10' + superscript(Math.round(Math.log10(t0.loss[top])))
    const shrink = (t1.mean_abs_w[0] / t1.mean_abs_w[end]).toFixed(0)
    panelHead(container, 'At the paper\'s size &middot; our saved PyTorch runs', 'With training it settles. Without, it explodes.',
      'Every generation, each weight is replaced by the network\'s own guess for it. With one Adamax epoch in between (T = 1) the loss settles at <b>' +
      t1.loss[end].toFixed(2) + '</b> (paper: ' + PANEL_PAPER.regenT1.toFixed(2) + ') and the weights get <b>' + shrink + '&times; smaller</b>. ' +
      'With none (T = 0) it grows to ' + power + ' and overflows at generation ' + (top + 1) + '; the paper saw a collapse to 0.')
    const row = panelRow(container)
    const [w1, w2] = panelWidths(container, [0.55, 0.45])

    const b1 = panelBox(row, w1, 'Loss after each generation')
    const c1 = lineChart(b1, {
      width: w1, height: 350, yLog: true, xDomain: [0, 10], yDomain: [0.5, 1e30], yTicks: [1, 1e6, 1e12, 1e18, 1e24, 1e30],
      xName: 'generation', xLabel: 'generation', yLabel: 'loss, log scale', margin: { right: 110 }
    })
    c1.update([
      { id: 't1', label: 'T = 1', color: '#257de0', values: points(t1, 'loss'), dots: true, showValue: false },
      { id: 't0', label: 'T = 0', color: '#dc3c3d', values: points(t0, 'loss'), dots: true, end: false }
    ], {
      notes: [
        { x: end, y: t1.loss[end], text: 'ours ' + t1.loss[end].toFixed(2) + ', paper ' + PANEL_PAPER.regenT1.toFixed(2), dx: -30, dy: -60, anchor: 'end' },
        { x: top, y: t0.loss[top], text: 'T = 0: ' + power + ', then it overflows', dx: 40, dy: 34, anchor: 'start' }
      ]
    })
    b1.appendChild(el('div', 'pn-note', 'T = 1 also matches the paper\'s score: Q = <b>' + t1.quotient[end].toFixed(2) +
      '</b> after 10 generations (paper: ' + PANEL_PAPER.regenQ.toFixed(2) + ').'))

    const b2 = panelBox(row, w2, 'Average size of a weight, T = 1')
    const c2 = lineChart(b2, {
      width: w2, height: 350, yLog: true, xDomain: [0, 10], yDomain: [0.001, 0.1], yFormat: d3.format('~g'),
      xName: 'generation', xLabel: 'generation', yLabel: 'average |weight|, log scale', margin: { right: 100 },
      valueFormat: v => v.toFixed(4)
    })
    c2.update([{ id: 'size', label: 'T = 1', color: '#257de0', values: points(t1, 'mean_abs_w'), dots: true }], {
      notes: [{ x: end, y: t1.mean_abs_w[end], text: shrink + '× smaller', dx: -40, dy: -50, anchor: 'end' }]
    })
    return { leave() { hideCard() } }
  },

  // ours: the loss is the loss of answering 0
  catch(container) {
    const loops = []
    const h = RUNS.adamax_long
    const zero = h.epoch.map((e, i) => [e, h.loss[i] / h.rel_loss[i]])
    const a30 = RUNS.opt.adamax
    const k30 = a30.loss.length - 1
    const spreadStart = h.w_std[0].toFixed(3)
    const spreadEnd = h.w_std[h.w_std.length - 1].toFixed(3)
    panelHead(container, 'At the paper\'s size &middot; our saved PyTorch runs', 'The loss falls because the weights shrink.',
      'Answering 0 for every weight costs &Sigma; &theta;<sub>c</sub>&sup2;, just the size of the weights. After 30 epochs Adamax scores <b>' +
      a30.loss[k30].toFixed(2) + '</b> against <b>' + (a30.loss[k30] / a30.rel_loss[k30]).toFixed(2) + '</b> for answering 0, only ' +
      ((1 - a30.rel_loss[k30]) * 100).toFixed(1) + '% better. Its guesses hardly follow the weights (correlation <b>' + a30.corr[k30].toFixed(2) +
      '</b>), and the weights shrink: their spread falls from ' + spreadStart + ' to <b>' + spreadEnd + '</b> in 100 epochs.')
    const row = panelRow(container)
    const [w1, w2, w3] = panelWidths(container, [0.335, 0.33, 0.335])

    const b1 = panelBox(row, w1, 'Adamax, 100 epochs, against answering 0')
    const c1 = lineChart(b1, {
      width: w1, height: 350, xDomain: [0, 100], yDomain: [0, 140], yFormat: d3.format('d'), xName: 'epoch', xLabel: 'epoch',
      yLabel: 'loss', margin: { right: 108 }, valueFormat: v => fmtNum(v, 1)
    })
    c1.update([
      { id: 'loss', label: 'the network', color: SERIES.adamax.color, values: points(h, 'loss') },
      { id: 'zero', label: 'answer 0', color: '#1d1d1f', values: zero, dashed: true }
    ], { notes: [{ x: 1, y: zero[1][1], text: 'from epoch 1 on, the\ntwo lines are the same', dx: 60, dy: -66, anchor: 'start' }] })

    const b2 = panelBox(row, w2, liveTag(false) + 'Adamax, 30 epochs: each weight and its guess')
    const size = Math.max(200, Math.min(300, w2 - 176))
    const scatter = scatterPlot(b2, { size })
    scatter.draw([], [], 0.15, { label: 'making the guesses…' })
    const theta30 = decodeFloats(WEIGHTS.adamax30)
    loops.push(panelGuesses('adamax30', pred => {
      const m = metrics(theta30, pred)
      scatter.draw(theta30, pred, 0.15, { label: 'correlation ' + m.corr.toFixed(2) })
    }))
    b2.appendChild(el('div', 'pn-note', 'The 20,100 guesses are made in this page from our saved weights.'))

    const b3 = panelBox(row, w3, 'How big the weights are, before and after')
    const hist = histogram(b3, {
      width: w3, height: 350, xDomain: [-0.12, 0.12], xLabel: 'weight value', yLabel: 'number of weights', margin: { right: 24 }
    })
    // the paper's network before training (live.js keeps it for the saved guesses)
    const start = guessJob('start').theta
    const after = decodeFloats(WEIGHTS.adamax100)
    hist.setData([
      { id: 'start', label: 'start', color: '#86868b', values: start },
      { id: 'end', label: 'after 100 epochs', color: SERIES.adamax.color, values: after }
    ], 0.12, 60)
    for (const s of hist.series) s.end = false
    const peak = hist.series[1].values.reduce((a, b) => (b[1] > a[1] ? b : a))
    const flat = hist.series[0].values.find(p => p[0] >= 0.085)
    hist.update(hist.series, {
      notes: [
        { x: flat[0], y: flat[1], text: 'start: spread ' + spreadStart, dx: -10, dy: -40, anchor: 'end' },
        { x: peak[0], y: peak[1], text: 'after 100 epochs: spread ' + spreadEnd + ',\npiled up near 0', dx: 34, dy: 6, anchor: 'start' }
      ]
    })
    return {
      leave() {
        for (const l of loops) l.stop()
        hideCard()
      }
    }
  },

  // ours: a KL term and the LeCun start
  fixes(container) {
    const loops = []
    const last = (h, k) => h[k][h[k].length - 1]
    const betas = ['0', '0.001', '0.01', '0.1', '1', '10']
    const runs = betas.map(b => b === '0' ? RUNS.adamax_long : RUNS.beta[b].adamax)
    const def = RUNS.adamax_long
    const lec = RUNS.init['lecun_0.1'].adamax
    panelHead(container, 'At the paper\'s size &middot; our saved PyTorch runs', 'Our fixes help a little. Neither makes a copy.',
      'Idea 1 adds &beta; &middot; KL so the guesses must spread like the weights: a small &beta; doubles the correlation (' +
      last(runs[0], 'corr').toFixed(2) + ' &rarr; <b>' + last(runs[1], 'corr').toFixed(2) + '</b>) but the relative loss stays near 1; a large &beta; nearly doubles the error. ' +
      'Idea 2, a LeCun-normal start as SELU expects, is our best quine of the paper\'s design: <b>' + ((1 - last(lec, 'rel_loss')) * 100).toFixed(0) +
      '% better</b> than answering 0, correlation <b>' + last(lec, 'corr').toFixed(2) + '</b>.')
    const row = panelRow(container)
    const [w1, w2, w3] = panelWidths(container, [0.3, 0.37, 0.33])

    // idea 1: one row per beta
    const b1 = panelBox(row, w1, 'Idea 1: a KL term, Adamax for 100 epochs')
    const label = b => 'β = ' + b
    dotRows(b1, betas.map((b, i) => ({
      label: label(b), text: last(runs[i], 'rel_loss').toFixed(2),
      marks: [{ v: last(runs[i], 'rel_loss'), kind: 'dot', color: '#1d1d1f', name: 'relative loss' }]
    })), {
      title: 'Relative loss, 1 = no better than answering 0', width: w1, rowHeight: 17, left: 62, right: 40,
      domain: [0.8, 2], format: d3.format('~g'), line: 1, lineLabel: 'answer 0', cardFormat: v => v.toFixed(3)
    })
    const corrRows = dotRows(b1, betas.map((b, i) => ({
      label: label(b), text: last(runs[i], 'corr').toFixed(2),
      marks: [{ v: last(runs[i], 'corr'), kind: 'dot', color: '#1d1d1f', name: 'correlation' }]
    })), {
      title: 'Correlation of guesses and weights, 1 = a perfect copy', width: w1, rowHeight: 17, left: 62, right: 40,
      domain: [0, 0.3], format: d3.format('~g'), cardFormat: v => v.toFixed(3)
    })
    // this one has no line label on top, so it needs less room there
    corrRows.querySelector('svg').style.marginTop = '-20px'

    // idea 2: the paper's start against LeCun's
    const b2 = panelBox(row, w2, 'Idea 2: the LeCun start, Adamax for 100 epochs')
    const small = { top: 26, right: 110, bottom: 30, left: 44 }
    const rel = lineChart(b2, {
      width: w2, height: 180, yLog: true, xDomain: [0, 100], yDomain: [0.8, 2], yTicks: [0.8, 1, 1.5, 2], yFormat: d3.format('.1f'),
      xName: 'epoch', yLabel: 'relative loss, log scale, 1 = answer 0', margin: small, numbers: false, valueFormat: v => v.toFixed(3)
    })
    rel.update([
      { id: 'paper', label: 'paper start', color: '#86868b', values: points(def, 'rel_loss') },
      { id: 'lecun', label: 'LeCun start', color: '#257de0', values: points(lec, 'rel_loss') }
    ], {
      lines: [{ y: 1, label: '', color: '#c7c7cc' }],
      notes: [{ x: 0, y: lec.rel_loss[0], text: 'LeCun starts at ' + lec.rel_loss[0].toFixed(1), dx: 26, dy: 14, anchor: 'start' }]
    })
    const corrChart = lineChart(b2, {
      width: w2, height: 188, xDomain: [0, 100], yDomain: [-0.05, 0.4], yTicks: [0, 0.1, 0.2, 0.3, 0.4], yFormat: d3.format('.1f'),
      xName: 'epoch', xLabel: 'epoch', yLabel: 'correlation', margin: small, numbers: false, valueFormat: v => v.toFixed(2)
    })
    corrChart.update([
      { id: 'paper', label: 'paper start', color: '#86868b', values: points(def, 'corr') },
      { id: 'lecun', label: 'LeCun start', color: '#257de0', values: points(lec, 'corr') }
    ])

    const b3 = panelBox(row, w3, liveTag(false) + 'LeCun start: each weight and its guess')
    const size = Math.max(200, Math.min(300, w3 - 176))
    const scatter = scatterPlot(b3, { size, color: 'rgba(37, 125, 224, 0.22)' })
    scatter.draw([], [], 0.3, { label: 'making the guesses…' })
    const note = el('div', 'pn-note', 'The 20,100 guesses are made in this page from our saved weights.')
    b3.appendChild(note)
    const theta = decodeFloats(WEIGHTS.lecun100)
    loops.push(panelGuesses('lecun100', pred => {
      const m = metrics(theta, pred)
      scatter.draw(theta, pred, 0.3, { label: 'correlation ' + m.corr.toFixed(2) })
      note.innerHTML = 'Guesses made in this page: relative loss <b>' + m.rel_loss.toFixed(3) + '</b>. The cloud tilts toward the diagonal, but it is wide.'
    }))
    return {
      leave() {
        for (const l of loops) l.stop()
        hideCard()
      }
    }
  },

  // ours: an exact one-layer quine, f = S w with S = SELU(alpha P)
  exact(container) {
    let timer = null
    let first = null
    const alpha30 = exactAlpha(makeLinearQuine(30, 0.1).P, 30)
    const lq100 = makeLinearQuine(100, 0.1)
    const torchAlpha = RUNS.onelayer['100_exact_relative'].alpha
    const paperRun = RUNS.onelayer['30_exact_paper']
    const grew = paperRun.mean_abs_w[paperRun.mean_abs_w.length - 1] / paperRun.mean_abs_w[0]
    panelHead(container, 'One layer, n = 30 and 100 &middot; computed in this page', 'The right &alpha; makes an exact quine.',
      'With one layer the network is f = S w, with S = SELU(&alpha;P) fixed, so a quine needs S w = w. That has a solution exactly where ' +
      'det(S &minus; I) = 0, and the search finds that &alpha;. Even then only a fair loss, &Vert;f &minus; w&Vert;&sup2; / &Vert;w&Vert;&sup2;, ' +
      'gets there: with the paper\'s loss the weights grow ' + grew.toFixed(0) + '&times; instead. Why: each epoch the paper\'s loss ' +
      'freezes a copy of the weights as the targets. Chasing a frozen copy is not going downhill on any one loss, so some ' +
      'directions of the weights keep growing.')
    const row = panelRow(container)
    const [w1, w2] = panelWidths(container, [0.5, 0.5])

    // ---------- finding the exact alpha for n = 100 ----------
    const scanTitle = 'Searching &alpha; for n = 100, with the same P as in PyTorch'
    const b1 = panelBox(row, w1, liveTag(false) + scanTitle)
    boxActions(b1, [button('Search again', 'play', () => scan(), true)])
    const detChart = lineChart(b1, {
      width: w1, height: 250, xDomain: [0.02, 0.3], yDomain: [-38, 18], yTicks: [-30, -15, 0, 15], yFormat: panelPowerText,
      xName: 'α', xFormat: '.3f', xLabel: 'α, the scale of P', yLabel: 'det(S − I), signed log scale',
      margin: { right: 40 }, valueFormat: v => (v >= 0 ? '+' : '−') + '10^' + Math.abs(v).toFixed(1)
    })
    b1.appendChild(el('div', 'pn-keys', panelKey('#257de0', 'det &gt; 0', 'dot') + panelKey('#dc3c3d', 'det &lt; 0', 'dot')))
    const bisect = el('div', 'bisect')
    b1.appendChild(bisect)

    function scan() {
      clearInterval(timer)
      const steps = []
      const alpha = exactAlpha(lq100.P, 100, (kind, lo, hi) => { if (kind === 'bisect') steps.push([lo, hi]) })
      panelAlpha100 = alpha
      const others = [10, 30].map(n => exactAlpha(makeLinearQuine(n, 0.1).P, n).toFixed(4))
      // the det at 71 values of alpha, worked out one per tick as the animation reaches them
      const count = 71
      const pts = []
      const drawUpTo = k => {
        while (pts.length < k) {
          const a = Number((0.02 + pts.length * 0.004).toFixed(3))
          const d = detLogAt(lq100.P, 100, a)
          pts.push([a, panelSignedLog(d.sign, d.log), d.sign])
        }
        const shown = pts.slice(0, k)
        const series = [
          { id: 'pos', label: 'det > 0', color: '#257de0', values: shown.filter(p => p[2] > 0).map(p => [p[0], p[1]]), dots: true, end: false },
          { id: 'neg', label: 'det < 0', color: '#dc3c3d', values: shown.filter(p => p[2] < 0).map(p => [p[0], p[1]]), dots: true, end: false }
        ]
        const notes = k >= count ? [{ x: alpha, y: 0, text: 'det(S − I) = 0 here,\nso S w = w has a solution', dx: 34, dy: -70, anchor: 'start' }] : []
        detChart.update(series, { lines: [{ y: 0, color: '#c7c7cc' }], notes })
      }
      setBoxTitle(b1, liveTag(true) + scanTitle)
      let k = 0
      timer = setInterval(() => {
        if (k <= count) {
          drawUpTo(k)
          const a = k ? pts[k - 1][0] : 0.02
          bisect.innerHTML = '<div class="bisect-row"><span class="label">Stepping &alpha; and checking the sign of det(S &minus; I)</span>' +
            '<span class="bisect-num">&alpha; = ' + a.toFixed(3) + '</span></div>'
        } else {
          const b = Math.min(k - count - 1, steps.length - 1)
          const [lo, hi] = steps[b]
          const digits = Math.max(3, Math.min(10, Math.floor(-Math.log10(hi - lo))))
          let html = '<div class="bisect-row"><span class="label">Halving the gap, step ' + (b + 1) + ' of ' + steps.length + '</span>' +
            '<span class="bisect-num">&alpha; = ' + ((lo + hi) / 2).toFixed(digits) + '</span></div>'
          if (b === steps.length - 1) {
            html += '<div class="bisect-done">' + status(true, 'Exact &alpha; = ' + alpha.toFixed(10) + '. PyTorch found ' + torchAlpha + '.') +
              '<span class="soft">The same search for n = 10 and 30: ' + others.join(' and ') + '</span></div>'
            clearInterval(timer)
            setBoxTitle(b1, liveTag(false) + scanTitle)
          }
          bisect.innerHTML = html
        }
        k += 1
      }, 28)
    }

    // ---------- paper loss against relative loss, n = 30 ----------
    const b2 = panelBox(row, w2, '')
    const raceBtn = button('Play', 'play', () => toggleRace())
    boxActions(b2, [raceBtn, button('Reset', 'reset', () => resetRace(), true)])
    const raceChart = lineChart(b2, {
      width: w2, height: 250, yLog: true, xDomain: [0, 67000], yDomain: [1e-8, 10], xName: 'epoch', xFormat: '~s',
      xLabel: 'epoch', yLabel: 'relative error ‖f − w‖² / ‖w‖², averaged over 2,500 epochs', margin: { right: 140 }
    })
    b2.appendChild(el('div', 'pn-keys', panelKey('#c7c7cc', 'gray: our PyTorch runs of the same two losses')))
    const raceStats = el('table', 'pn-table pn-race')
    b2.appendChild(raceStats)
    const loop = makeLoop(() => raceFrame())
    let racers = []
    let exact30 = null

    function resetRace() {
      loop.stop()
      racers = ['paper', 'relative'].map(type => {
        const lq = makeLinearQuine(30, alpha30)
        return { type, lq, tr: makeLinearTrainer(lq, type), log: [[0, linearRelError(lq)]] }
      })
      exact30 = exactQuine(racers[0].lq, racers[0].lq.w)
      drawRace()
    }

    function raceDone() {
      return racers.every(r => r.tr.epoch >= 67000)
    }

    function toggleRace() {
      if (loop.running) {
        loop.stop()
      } else {
        if (raceDone()) resetRace()
        loop.start()
      }
      drawRace()
    }

    function raceFrame() {
      for (const r of racers) {
        for (let k = 0; k < 900 && r.tr.epoch < 67000; k++) {
          linearStep(r.tr)
          if (r.tr.steps % 600 === 0) r.log.push([r.tr.epoch, linearRelError(r.lq)])
        }
      }
      if (raceDone()) {
        loop.stop()
        drawRace()
        return false
      }
      drawRace()
    }

    function drawRace() {
      setButton(raceBtn, loop.running ? 'Pause' : 'Play', loop.running ? 'pause' : 'play')
      setBoxTitle(b2, liveTag(loop.running) + 'n = 30 at the exact &alpha;, two losses <span class="soft">epoch ' +
        fmtNum(racers[0].tr.epoch) + ' of 67,000</span>')
      const saved = RUNS.onelayer
      const colors = { paper: '#f47230', relative: '#257de0' }
      const names = { paper: 'Paper loss', relative: 'Relative loss' }
      const series = [
        { id: 'tp', label: 'PyTorch, paper loss', color: '#c7c7cc', values: panelSmoothLog(points(saved['30_exact_paper'], 'rel_loss'), 5), faint: true },
        { id: 'tr', label: 'PyTorch, relative loss', color: '#c7c7cc', values: panelSmoothLog(points(saved['30_exact_relative'], 'rel_loss'), 5), faint: true }
      ]
      for (const r of racers) {
        // before Play there is only the start point, and the two labels would sit on top of each other
        const values = r.log.length > 1 ? panelSmoothLog(r.log, 12) : []
        series.push({ id: r.type, label: names[r.type], color: colors[r.type], values })
      }
      raceChart.update(series)
      // one row per loss: the error now, how much the weights grew, and the angle to the exact quine
      let html = '<tr><th></th><th>Relative error now</th><th>Weights grew</th><th>Angle to exact quine</th></tr>'
      for (const r of racers) {
        const w = r.lq.w
        let dot = 0
        let ww = 0
        let vv = 0
        for (let i = 0; i < 30; i++) {
          dot += w[i] * exact30[i]
          ww += w[i] * w[i]
          vv += exact30[i] * exact30[i]
        }
        const cos = Math.abs(dot) / Math.sqrt(ww * vv)
        html += '<tr><td><span class="race-name"><i style="background:' + colors[r.type] + '"></i>' + names[r.type] + '</span></td>' +
          '<td>' + defaultFormat(linearRelError(r.lq)) + '</td>' +
          '<td>' + (meanAbs(w) / meanAbs(r.lq.start)).toFixed(1) + '&times;</td>' +
          '<td>' + (Math.acos(Math.min(1, cos)) * 180 / Math.PI).toFixed(1) + '&deg;</td></tr>'
      }
      raceStats.innerHTML = html
    }

    resetRace()
    // the search takes about 25 ms, so it starts just after the panel is on screen
    first = setTimeout(scan, 60)
    return {
      leave() {
        clearTimeout(first)
        clearInterval(timer)
        loop.stop()
        drawRace()
        hideCard()
      }
    }
  },

  // ours: the exact one-layer quine repairs itself
  repair(container) {
    // finding the exact alpha takes about 25 ms. if the exact panel has not found it yet,
    // find it first and build this panel on the next tick, so neither step freezes the page
    if (panelAlpha100 === null) {
      let inner = null
      let wait = setTimeout(() => {
        panelAlpha100 = exactAlpha(makeLinearQuine(100, 0.1).P, 100)
        wait = setTimeout(() => { inner = PANELS.repair(container) }, 0)
      }, 0)
      return {
        leave() {
          clearTimeout(wait)
          if (inner) inner.leave()
        }
      }
    }
    let timer = null
    let rateLoop = null
    const lq = makeLinearQuine(100, 0.1)
    const alpha = panelAlpha100
    // S in full float64 at the exact alpha, so S v = v holds to ~1e-20
    for (let i = 0; i < lq.S.length; i++) lq.S[i] = selu(alpha * lq.P[i])
    lq.alpha = alpha
    const v = exactQuine(lq, decodeFloats(WEIGHTS.onelayer_100_exact_relative))
    let vv = 0
    for (const x of v) vv += x * x
    const sd = Math.sqrt(vv / 100)
    let seed = 1
    let k = 8
    let order = []
    let noise = null
    let w = null
    let D = []
    let round = 0
    let log = []
    let state = 'damaged'

    const text = panelHead(container, 'One layer, n = 100 &middot; computed in this page', 'A real quine can heal itself.',
      'Overwrite k of the exact quine\'s 100 weights with random numbers, then replace each damaged weight with the network\'s own guess for it, ' +
      'round after round. Small damage heals exactly; too much, and the error grows.')
    const row = panelRow(container)
    const [w1, w2, w3] = panelWidths(container, [0.4, 0.3, 0.3])

    // ---------- the 10 x 10 grid of weights ----------
    const gridTitle = 'The exact quine, n = 100, &alpha; = ' + alpha.toFixed(4)
    const b1 = panelBox(row, w1, liveTag(false) + gridTitle)
    boxActions(b1, [button('New damage', 'reset', () => {
      seed += 1
      newPattern()
    }, true)])
    const wrap = el('div', 'pn-repair')
    const grid = el('div', 'cells')
    wrap.appendChild(grid)
    const side = el('div', 'pn-side')
    const sK = stat('Damaged weights')
    const sRound = stat('Repair round')
    const sErr = stat('Error vs. original')
    side.append(sK, sRound, sErr, panelLegend(0.4), el('div', 'pn-note', 'Each square is one weight. The outlined ones are damaged.'))
    wrap.appendChild(side)
    b1.appendChild(wrap)
    const cells = []
    for (let c = 0; c < 100; c++) {
      const cell = el('div', 'cell')
      cell.addEventListener('mousemove', e => {
        const guess = linearPredict(lq, w, c)
        showCard(cardRows('Weight ' + c, [
          ['now', fmt(w[c], 4)],
          ['original', fmt(v[c], 4)],
          ['network\'s guess', fmt(guess, 4)]
        ], 'guess = (S w)<sub>' + c + '</sub>'), e)
      })
      cell.addEventListener('mouseleave', hideCard)
      grid.appendChild(cell)
      cells.push(cell)
    }
    const controls = el('div', 'controls')
    const kSlider = slider('Damage', 0, 50, 1, k, x => x + ' of 100', x => setK(x))
    const repairBtn = button('Repair', 'repair', () => repair())
    controls.append(kSlider, repairBtn)
    b1.appendChild(controls)

    // ---------- the error, round by round ----------
    const b2 = panelBox(row, w2, 'Error after each repair round')
    const chart = lineChart(b2, {
      width: w2, height: 300, yLog: true, xDomain: [0, 30], yDomain: [1e-16, 1e4], xName: 'round', xLabel: 'repair round',
      yLabel: 'error ‖w − original‖² / ‖original‖²', margin: { right: 24 }, numbers: false
    })
    const result = el('div', 'repair-result')
    b2.appendChild(result)

    // ---------- how often it heals ----------
    const b3 = panelBox(row, w3, liveTag(false) + 'How often it heals')
    const rateChart = lineChart(b3, {
      width: w3, height: 300, xDomain: [0, 50], yDomain: [0, 100], xName: 'k', xLabel: 'damaged weights k, of 100',
      yLabel: 'damage patterns that healed', yFormat: x => x + '%', valueFormat: x => x.toFixed(0) + '%', margin: { right: 24 }
    })
    const rateNote = el('div', 'pn-note', '200 random damage patterns for each k, repaired in this page.')
    b3.appendChild(rateNote)

    function setK(x) {
      k = x
      kSlider.input.value = x
      kSlider.update()
      damage()
    }

    // which weights get damaged first, and the random numbers they get
    function newPattern() {
      const rnd = makeRandom(seed * 7919)
      order = []
      for (let i = 0; i < 100; i++) order.push(i)
      for (let i = 99; i > 0; i--) {
        const j = Math.floor(rnd.next() * (i + 1))
        const t = order[i]
        order[i] = order[j]
        order[j] = t
      }
      noise = new Float64Array(100)
      for (let i = 0; i < 100; i++) noise[i] = rnd.normal() * sd
      damage()
    }

    function damage() {
      clearInterval(timer)
      w = Float64Array.from(v)
      D = order.slice(0, k)
      for (const c of D) w[c] = noise[c]
      round = 0
      log = [[0, Math.max(error(), 1e-30)]]
      state = 'damaged'
      draw()
    }

    function error() {
      let e = 0
      for (let c = 0; c < 100; c++) e += (w[c] - v[c]) ** 2
      return e / vv
    }

    // one round: every damaged weight becomes the network's guess for it (all at once)
    function repairRound() {
      const guess = D.map(c => linearPredict(lq, w, c))
      D.forEach((c, i) => { w[c] = guess[i] })
      round += 1
      log.push([round, Math.max(error(), 1e-30)])
    }

    function repair() {
      if (state !== 'damaged') damage()
      if (!k) return
      state = 'running'
      clearInterval(timer)
      timer = setInterval(() => {
        const count = round < 12 ? 1 : 3
        for (let i = 0; i < count; i++) repairRound()
        const e = error()
        if (e < 1e-16 || e > 1e4 || round >= 150) {
          state = e < 1e-10 ? 'healed' : 'broken'
          clearInterval(timer)
        }
        draw()
      }, 80)
    }

    function draw() {
      const hurt = new Set(D)
      for (let c = 0; c < 100; c++) {
        const cell = cells[c]
        cell.style.background = divergingColor(w[c], 0.4)
        cell.classList.toggle('hurt', hurt.has(c))
        cell.classList.toggle('healed', hurt.has(c) && state === 'healed')
        cell.classList.toggle('broken', hurt.has(c) && state === 'broken')
      }
      const e = error()
      sK.set(k + '<small>of 100</small>')
      sRound.set(String(round))
      sErr.set(k ? (e < 1e-16 ? '&lt; 10⁻¹⁶' : defaultFormat(e)) : '0')
      chart.opts.xDomain = [0, Math.max(30, round)]
      const color = state === 'healed' ? '#0aac23' : state === 'broken' ? '#dc3c3d' : '#1d1d1f'
      chart.update(k ? [{ id: 'e', label: 'error', color, values: log, dots: log.length < 40, end: false }] : [])
      if (state === 'healed') result.innerHTML = status(true, 'Healed: every damaged weight is back, in ' + round + ' rounds.')
      else if (state === 'broken') result.innerHTML = status(false, 'The error grows each round. This much damage can\'t heal.')
      else if (k) result.innerHTML = '<span class="soft">' + k + ' weights overwritten with random numbers. Press Repair.</span>'
      else result.innerHTML = '<span class="soft">No damage: the output equals the weights.</span>'
      setBoxTitle(b1, liveTag(state === 'running') + gridTitle)
    }

    // a fresh damage pattern of k weights. returns true if repair brings it back
    function trialHeals(size, rnd) {
      const pick = []
      for (let i = 0; i < 100; i++) pick.push(i)
      for (let i = 0; i < size; i++) {
        const j = i + Math.floor(rnd.next() * (100 - i))
        const t = pick[i]
        pick[i] = pick[j]
        pick[j] = t
      }
      const hit = pick.slice(0, size)
      const x = Float64Array.from(v)
      for (const c of hit) x[c] = rnd.normal() * sd
      const guess = new Float64Array(size)
      let e = 0
      for (let r = 0; r < 300; r++) {
        for (let i = 0; i < size; i++) guess[i] = linearPredict(lq, x, hit[i])
        e = 0
        for (let i = 0; i < size; i++) {
          x[hit[i]] = guess[i]
          e += (guess[i] - v[hit[i]]) ** 2
        }
        e /= vv
        if (e < 1e-16) return true
        if (e > 1e6) return false
      }
      return e < 1e-12
    }

    function startRate() {
      if (panelHealRates) return drawRate(panelHealRates, true)
      const ks = []
      for (let x = 0; x <= 50; x += 2) ks.push(x)
      const results = []
      const rnd = makeRandom(2024)
      let ki = 0
      let tries = 0
      let healed = 0
      rateLoop = makeLoop(() => {
        const t0 = performance.now()
        while (ki < ks.length && performance.now() - t0 < 12) {
          if (trialHeals(ks[ki], rnd)) healed += 1
          tries += 1
          if (tries === 200) {
            results.push([ks[ki], healed / 2])
            ki += 1
            tries = 0
            healed = 0
          }
        }
        const done = ki >= ks.length
        if (done) panelHealRates = results
        drawRate(results, done)
        if (done) return false
      })
      rateLoop.start()
      drawRate(results, false)
    }

    function drawRate(results, done) {
      let notes = []
      setBoxTitle(b3, liveTag(!done) + 'How often it heals')
      if (done) {
        // where half of the patterns heal
        for (let i = 1; i < results.length; i++) {
          const [k0, r0] = results[i - 1]
          const [k1, r1] = results[i]
          if (r0 >= 50 && r1 < 50) {
            const half = k0 + (r0 - 50) / (r0 - r1) * (k1 - k0)
            notes = [{ x: half, y: 50, text: 'half heal at k ≈ ' + half.toFixed(0), dx: 30, dy: -40, anchor: 'start' }]
            break
          }
        }
        let all = 0
        while (all + 1 < results.length && results[all + 1][1] === 100) all += 1
        let none = results.length - 1
        while (none - 1 >= 0 && results[none - 1][1] === 0) none -= 1
        const found = 'In this page, up to <b>' + results[all][0] + '</b> damaged weights healed in all 200 tries, and from <b>' +
          results[none][0] + '</b> on, none did.'
        text.innerHTML = 'Overwrite k of the exact quine\'s 100 weights with random numbers, then replace each damaged weight with the ' +
          'network\'s own guess for it, round after round. ' + found
        rateNote.innerHTML = '200 random damage patterns for each k, repaired in this page.'
      } else {
        const k1 = results.length ? results[results.length - 1][0] : 0
        rateNote.innerHTML = 'Trying 200 random damage patterns for each k, in this page&hellip; ' +
          (results.length ? 'done up to k = ' + k1 + '.' : '')
      }
      rateChart.update([{ id: 'r', label: 'healed', color: '#1d1d1f', values: results, dots: true, end: false }], { notes })
    }

    newPattern()
    startRate()
    return {
      leave() {
        clearInterval(timer)
        if (rateLoop) rateLoop.stop()
        if (state === 'running') state = 'damaged'
        hideCard()
      }
    }
  },

  // ours: network A learns to output the weights of network B (replicate-other/)
  copy(container) {
    let gone = false
    const loops = []
    const target = decodeFloats(COPIER.target)
    // A's copies every 10 epochs, stored as float16. decoded once, then kept
    if (!panelCopies) {
      panelCopies = {}
      for (const lr of ['0.002', '0.0005']) {
        const c = COPIER.copies[lr]
        const all = decodeHalfs(c.pred)
        panelCopies[lr] = {
          epochs: c.epochs, accuracy: c.accuracy, relative_error: c.relative_error,
          vectors: c.epochs.map((e, k) => all.subarray(k * 19885, (k + 1) * 19885))
        }
      }
    }
    const copies = panelCopies
    const lastOf = a => a[a.length - 1]
    const paperRate = copies['0.002']
    const smallRate = copies['0.0005']
    const blurry = lastOf(paperRate.vectors)
    const sharp = lastOf(smallRate.vectors)
    const pct = x => (x * 100).toFixed(1) + '%'

    panelHead(container, 'Our own experiment &middot; saved PyTorch runs, tested in this page', 'Network A learns to copy network B.',
      'B is a digit reader with ' + COPIER.b.params.toLocaleString() + ' weights. A has the quine\'s design, 200 wide, but prints B: given a weight\'s number, ' +
      'it answers with B\'s weight. At the paper\'s rate, 0.002, the copy stays a blur (relative error <b>' + lastOf(paperRate.relative_error).toFixed(2) +
      '</b>); at 0.0005 it turns sharp (<b>' + lastOf(smallRate.relative_error).toFixed(3) + '</b>), and B rebuilt from it reads <b>' +
      pct(lastOf(smallRate.accuracy)) + '</b> of test digits (B: ' + pct(COPIER.b.accuracy) + ').')
    const row = panelRow(container)
    const [w1, w2, w3] = panelWidths(container, [0.4, 0.25, 0.35])

    // ---------- B's hidden units and A's copy of them ----------
    const b1 = panelBox(row, w1, 'B\'s 25 hidden units, and A\'s copy of them')
    boxHead(b1).appendChild(panelLegend(0.25))
    const units = el('div', 'pn-units')
    b1.appendChild(units)
    const scale = Math.floor(((w1 - 18) / 2 - 16) / 140 * 10) / 10

    function unitGrid(parent, vector, title) {
      const wrap = el('div', 'unit-wrap')
      wrap.appendChild(el('div', 'unit-title', title))
      const grid = el('div', 'unit-grid')
      wrap.appendChild(grid)
      parent.appendChild(wrap)
      const tiles = []
      for (let u = 0; u < 25; u++) {
        const tile = cellCanvas(grid, 28, 28, scale)
        tile.addEventListener('mousemove', e => {
          const p = tile.cellAt(e)
          if (p < 0) return
          showCard(cardRows('Hidden unit ' + u + ', pixel (' + (p % 28) + ', ' + Math.floor(p / 28) + ')', [
            ['weight', fmt(wrap.vector[u * 784 + p], 4)], ['B\'s real weight', fmt(target[u * 784 + p], 4)]
          ], 'weight number ' + (u * 784 + p).toLocaleString() + ' of 19,885'), e)
        })
        tile.addEventListener('mouseleave', hideCard)
        tiles.push(tile)
      }
      wrap.show = x => {
        wrap.vector = x
        for (let u = 0; u < 25; u++) tiles[u].draw(x.subarray(u * 784, (u + 1) * 784), 0.25)
      }
      wrap.setTitle = t => { wrap.querySelector('.unit-title').innerHTML = t }
      wrap.show(vector)
      return wrap
    }
    unitGrid(units, target, 'B, the target')
    const gridA = unitGrid(units, sharp, '')

    let lr = '0.0005'
    const controls = el('div', 'controls')
    const seg = segmented([['0.002', 'lr 0.002 (paper)'], ['0.0005', 'lr 0.0005']], lr, value => {
      lr = value
      const max = lastOf(copies[lr].epochs)
      epochSlider.input.max = max
      epochSlider.input.value = Math.min(Number(epochSlider.input.value), max)
      epochSlider.update()
      showEpoch()
    })
    const epochSlider = slider('epoch', 0, lastOf(smallRate.epochs), 10, lastOf(smallRate.epochs), x => String(x), () => showEpoch())
    controls.append(seg, epochSlider)
    b1.appendChild(controls)
    const copyStats = el('div', 'pn-stats')
    const sRel = stat('Relative error of the copy')
    const sAcc = stat('B rebuilt from it gets')
    copyStats.append(sRel, sAcc)
    copyStats.style.marginTop = '12px'
    b1.appendChild(copyStats)

    function showEpoch() {
      const c = copies[lr]
      const e = Number(epochSlider.input.value)
      const i = c.epochs.indexOf(e)
      // the slider's fill, for the largest epoch of this run
      epochSlider.input.style.setProperty('--fill-to', (e / lastOf(c.epochs) * 100) + '%')
      gridA.show(c.vectors[i])
      gridA.setTitle('A\'s copy, lr ' + lr + ', epoch ' + e)
      sRel.set(c.relative_error[i].toFixed(3) + '<small>1 = no better than 0</small>')
      sAcc.set(pct(c.accuracy[i]) + '<small>of the test digits</small>')
    }
    showEpoch()

    // ---------- rebuild B from the copy and test it on 10,000 digits ----------
    const b2 = panelBox(row, w2, liveTag(false) + 'Rebuilt B on the 10,000 test digits')
    const testView = el('div', 'pn-tests')
    b2.appendChild(testView)
    const tests = [
      ['B itself', target],
      ['Blurry copy <span class="soft">lr 0.002, ' + lastOf(paperRate.epochs) + ' epochs</span>', blurry],
      ['Sharp copy <span class="soft">lr 0.0005, ' + lastOf(smallRate.epochs) + ' epochs</span>', sharp]
    ]
    const testRows = tests.map(([name]) => {
      const r = el('div', 'test-row', '<div class="test-name">' + name + '</div><div class="test-status"></div>' +
        '<div class="test-track"><div class="test-fill"></div><span class="test-num">not tested yet</span></div>')
      testView.appendChild(r)
      return r
    })
    testView.appendChild(el('div', 'test-note', 'Guessing at random gets 10%. B with all weights set to 0 gets ' +
      pct(COPIER.b.all_zero_accuracy) + '.'))
    const testBtn = button('Test all three on 10,000 digits', 'play', () => runTests())
    testView.appendChild(testBtn)

    // test one set of B's weights on all 10,000 digits, a slice per frame (like testB, but it can be stopped)
    function testOne(data, vector, onProgress, done) {
      const b = unpackB(vector)
      const out = new Float64Array(10)
      let i = 0
      let correct = 0
      const loop = makeLoop(() => {
        const end = performance.now() + 12
        while (i < data.count && performance.now() < end) {
          bForward(b, data.images, i * 784, 1 / 255, out)
          if (argmax(out) === data.labels[i]) correct += 1
          i += 1
        }
        onProgress(i, correct)
        if (i < data.count) return
        done(correct / data.count)
        return false
      })
      loops.push(loop)
      loop.start()
    }

    function runTests() {
      testBtn.disabled = true
      setBoxTitle(b2, liveTag(true) + 'Rebuilt B on the 10,000 test digits')
      for (const r of testRows) {
        r.classList.remove('ok', 'bad', 'short')
        r.querySelector('.test-fill').style.width = '0'
        r.querySelector('.test-num').textContent = 'waiting'
        r.querySelector('.test-num').style.left = ''
        r.querySelector('.test-status').innerHTML = ''
      }
      loadMnist().then(data => {
        if (gone) return
        const next = t => {
          if (t >= tests.length) {
            testBtn.disabled = false
            setBoxTitle(b2, liveTag(false) + 'Rebuilt B on the 10,000 test digits')
            return
          }
          const r = testRows[t]
          const fill = r.querySelector('.test-fill')
          const num = r.querySelector('.test-num')
          testOne(data, tests[t][1], (done, correct) => {
            fill.style.width = (correct / data.count * 100) + '%'
            num.textContent = done.toLocaleString() + ' digits, ' + correct.toLocaleString() + ' right'
          }, acc => {
            num.innerHTML = '<b>' + pct(acc) + '</b> right'
            fill.style.width = (acc * 100) + '%'
            r.querySelector('.test-status').innerHTML = status(acc > 0.9, acc > 0.9 ? 'works' : 'broken')
            r.classList.add(acc > 0.9 ? 'ok' : 'bad')
            // a short bar has no room for its number, so the number goes just after it
            if (acc < 0.4) {
              r.classList.add('short')
              num.style.left = 'calc(' + (acc * 100) + '% + 10px)'
            }
            next(t + 1)
          })
        }
        next(0)
      })
    }

    // ---------- draw a digit for both ----------
    const b3 = panelBox(row, w3, liveTag(false) + 'Draw a digit for B and for B rebuilt from the copy')
    const area = el('div', 'pn-draw')
    b3.appendChild(area)
    const padSide = el('div', 'pn-pad-side')
    area.appendChild(padSide)
    const barSide = el('div')
    area.appendChild(barSide)
    const bars = el('div', 'bars-wrap')
    barSide.appendChild(bars)
    barSide.appendChild(el('div', 'pn-note', 'Rebuilt B has the weights of the sharp copy, lr 0.0005, epoch ' + lastOf(smallRate.epochs) + '.'))
    const bOriginal = unpackB(target)
    const bRebuilt = unpackB(sharp)
    const pad = drawPad(padSide, pixels => classify(pixels))
    const seenBox = el('div', 'pn-seen')
    const seen = cellCanvas(seenBox, 28, 28, 2)
    seenBox.appendChild(el('span', '', 'what B sees,<br>28 &times; 28'))
    padSide.appendChild(seenBox)
    const padControls = el('div', 'controls')
    padControls.append(button('Clear', 'reset', () => pad.clear(), true), button('Real digit', 'bolt', () => randomDigit(), true))
    padSide.appendChild(padControls)

    function randomDigit() {
      loadMnist().then(data => {
        if (gone) return
        const i = Math.floor(Math.random() * data.count)
        const pixels = new Float32Array(784)
        for (let p = 0; p < 784; p++) pixels[p] = data.images[i * 784 + p] / 255
        pad.show(pixels)
      })
    }

    function classify(pixels) {
      seen.draw(Array.from(pixels, x => -x), 1)
      const empty = pixels.every(x => x === 0)
      let html = ''
      for (const [name, b] of [['B', bOriginal], ['Rebuilt B', bRebuilt]]) {
        const p = empty ? new Array(10).fill(0) : softmax(bForward(b, pixels, 0, 1))
        const best = empty ? -1 : argmax(p)
        html += '<div class="bars"><div class="bars-title">' + name + (best >= 0 ? ' says <b>' + best + '</b>' : '<br><span class="soft">waiting</span>') + '</div>'
        for (let d = 0; d < 10; d++) {
          html += '<div class="bar-row' + (d === best ? ' best' : '') + '"><span>' + d + '</span><div class="bar-track"><div class="bar-fill" style="width:' +
            (p[d] * 100).toFixed(1) + '%"></div></div><span class="bar-num">' + (p[d] * 100).toFixed(0) + '%</span></div>'
        }
        html += '</div>'
      }
      bars.innerHTML = html
    }
    classify(new Float32Array(784))

    return {
      leave() {
        gone = true
        for (const l of loops) l.stop()
        hideCard()
      }
    }
  }
}
