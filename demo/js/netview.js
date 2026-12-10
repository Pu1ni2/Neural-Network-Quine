// The playground's picture of the network, drawn like TensorFlow Playground.
// Left to right: the one-hot input, the fixed random address, the hidden layers and the output.
// Every trained weight is a wire: blue is positive, red is negative, thicker is bigger.

const NODE = 34
const NET_H = 470

// a 1-2-5 number at or above v, used as the top of a color scale: 0.0734 -> 0.1
function niceMax(v) {
  if (!(v > 0) || !isFinite(v)) return 1
  const p = Math.pow(10, Math.floor(Math.log10(v)))
  for (const m of [1, 2, 5]) if (v <= m * p * 1.0001) return m * p
  return 10 * p
}

function sub(n) {
  return String(n).split('').map(d => '₀₁₂₃₄₅₆₇₈₉'[d]).join('')
}

function actName(act) {
  return { selu: 'SELU', relu: 'ReLU', tanh: 'tanh', linear: '' }[act]
}

function nodeName(t, l, i) {
  if (l === 0) return 'address number ' + (i + 1)
  if (l === t.sizes.length - 1) return 'the output'
  return 'neuron ' + (i + 1) + ' of layer ' + l
}

function blockName(t, l) {
  const last = t.sizes.length - 2
  const from = l === 0 ? 'Address' : 'Layer ' + l
  const to = l === last ? 'output' : 'layer ' + (l + 1)
  return from + ' → ' + to
}

// what neuron i of layer l computes, with the numbers in: SELU(0.12·0.05 + ...) = 0.044
function neuronFormula(t, theta, buf, l, i) {
  const k = t.sizes[l - 1]
  const num = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2)
  let sum = ''
  for (let j = 0; j < Math.min(k, 2); j++) {
    const w = theta[t.offs[l - 1] + i * k + j]
    const a = buf.a[l - 1][j]
    const term = num(Math.abs(w)) + '·' + (a < 0 ? '(' + num(a) + ')' : num(a))
    if (j === 0) sum = (w < 0 ? '−' : '') + term
    else sum += (w < 0 ? ' − ' : ' + ') + term
  }
  if (k > 2) sum += ' + …'
  const act = actName(t.act)
  if (l === t.sizes.length - 1 || !act) return sum + ' = ' + buf.z[l][i].toFixed(3)
  return act + '(' + sum + ') = ' + buf.a[l][i].toFixed(3)
}

function wirePath(x1, y1, x2, y2) {
  const xm = (x1 + x2) / 2
  return 'M' + x1 + ',' + y1 + 'C' + xm + ',' + y1 + ' ' + xm + ',' + y2 + ' ' + x2 + ',' + y2
}

function wireWidth(w, max) {
  return 0.8 + 4.2 * Math.min(1, Math.abs(w) / max)
}

// y of k nodes in a column, centered
function columnYs(k, mid, H, most) {
  const gap = Math.min(most, (H - 90) / Math.max(1, k))
  const out = []
  for (let i = 0; i < k; i++) out.push(mid + (i - (k - 1) / 2) * gap)
  return out
}

// the one-hot input as small squares, in columns of 18 (36 for big networks)
function inputCells(n, mid, H) {
  const cols = n > 72 ? Math.ceil(n / 36) : Math.ceil(n / 18)
  const rows = Math.ceil(n / cols)
  const size = Math.max(5, Math.min(12, Math.floor((H - 90) / rows) - 2))
  const cells = []
  for (let c = 0; c < n; c++) {
    const col = Math.floor(c / rows)
    const row = c % rows
    cells.push({ c, x: col * (size + 3), y: mid + (row - rows / 2) * (size + 2), size })
  }
  return { cells, width: cols * (size + 3), top: mid - rows / 2 * (size + 2) }
}

function netView(container, opts) {
  const view = { t: null, c: 0, stage: 0, theta: null, pred: null, goal: null, buf: null }
  const box = el('div', 'net')
  container.appendChild(box)
  const heads = el('div', 'net-heads')
  box.appendChild(heads)
  // small pictures inside the neurons are drawn on a canvas under the svg
  const thumbs = el('canvas', 'net-thumbs')
  box.appendChild(thumbs)
  const tctx = thumbs.getContext('2d')
  const svg = d3.select(box).append('svg').attr('class', 'net-svg')
  const gFan = svg.append('g')
  const gSel = svg.append('g')
  const gWires = svg.append('g')
  const gInput = svg.append('g')
  const gNodes = svg.append('g')
  const gMarks = svg.append('g')
  let wires = null
  let nodes = null
  let nums = null
  let cells = null

  view.build = function (t, theta, goal) {
    view.t = t
    view.theta = theta
    view.goal = goal || null
    view.buf = makeToyBuffers(t)
    view.pics = null
    view.c = Math.min(view.c, t.n - 1)
    const W = Math.max(640, box.clientWidth || 820)
    const H = opts.height || NET_H
    const mid = H / 2 + 10
    svg.attr('width', W).attr('height', H)
    const dpr = window.devicePixelRatio || 1
    thumbs.width = Math.round(W * dpr)
    thumbs.height = Math.round(H * dpr)
    thumbs.style.width = W + 'px'
    thumbs.style.height = H + 'px'
    tctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    view.W = W
    view.H = H
    const L = t.sizes.length
    const input = inputCells(t.n, mid, H)
    const xInput = 8
    const xAddr = xInput + input.width + 170
    const xOut = W - 160
    const xs = [xAddr]
    for (let l = 1; l < L - 1; l++) xs.push(xAddr + (xOut - xAddr) * l / (L - 1))
    xs.push(xOut)
    view.xs = xs
    view.xTarget = W - 44
    view.ys = t.sizes.map(k => columnYs(k, mid, H, opts.gap || 54))
    // smaller neurons when a layer is crowded, so their numbers still fit under them
    const most = Math.max(...t.sizes)
    view.node = Math.min(NODE, Math.floor(Math.min(opts.gap || 54, (H - 90) / most) * 0.6))
    view.inputX = xInput
    view.cells = input.cells

    // wires: weight c goes from node j of layer l to node i of layer l + 1
    const data = []
    for (let c = 0; c < t.n; c++) {
      const w = weightInfo(t, c)
      const x1 = xs[w.layer] + view.node / 2
      const x2 = xs[w.layer + 1] - view.node / 2
      data.push({ c, l: w.layer, i: w.to, j: w.from, d: wirePath(x1, view.ys[w.layer][w.from], x2, view.ys[w.layer + 1][w.to]) })
    }
    gWires.selectAll('*').remove()
    wires = gWires.selectAll('path').data(data).enter().append('path')
      .attr('class', 'wire').attr('d', d => d.d)
      .attr('data-stage', d => 4 + d.l)
      .on('mouseenter', (event, d) => {
        d3.select(event.currentTarget).classed('hot', true)
        showCard(wireCard(d), event)
        if (opts.onHover) opts.onHover(d.c)
      })
      .on('mousemove', (event, d) => showCard(wireCard(d), event))
      .on('mouseleave', event => {
        d3.select(event.currentTarget).classed('hot', false)
        hideCard()
        if (opts.onHover) opts.onHover(null)
      })
      .on('click', (event, d) => opts.onPick(d.c))

    // the one-hot input
    gInput.selectAll('*').remove()
    cells = gInput.selectAll('rect').data(input.cells).enter().append('rect')
      .attr('class', 'onehot').attr('data-stage', 2)
      .attr('x', d => xInput + d.x).attr('y', d => d.y).attr('width', d => d.size).attr('height', d => d.size).attr('rx', 1.5)
      .on('mouseenter', (event, d) => showCard(cardRows('Input number ' + d.c,
        [['value', d.c === view.c ? '1' : '0'], ['click', 'ask for weight #' + d.c]]), event))
      .on('mouseleave', hideCard)
      .on('click', (event, d) => opts.onPick(d.c))

    // the neurons: layer 0 is the address, the last one is the output
    const nd = []
    for (let l = 0; l < L; l++) for (let i = 0; i < t.sizes[l]; i++) nd.push({ l, i })
    gNodes.selectAll('*').remove()
    nodes = gNodes.selectAll('rect').data(nd).enter().append('rect')
      .attr('class', d => 'node' + (d.l === 0 ? ' addr' : '') + (d.l === L - 1 ? ' out' : ''))
      .attr('data-stage', d => d.l === 0 ? 3 : 3 + d.l)
      .attr('x', d => xs[d.l] - view.node / 2).attr('y', d => view.ys[d.l][d.i] - view.node / 2)
      .attr('width', view.node).attr('height', view.node).attr('rx', 6)
      .on('mouseenter', (event, d) => showCard(nodeCard(d, event), event))
      .on('mousemove', (event, d) => showCard(nodeCard(d, event), event))
      .on('mouseleave', hideCard)
    // the number each neuron sends on, shown during the walk-through
    nums = gNodes.selectAll('text').data(nd.filter(d => d.l < L - 1)).enter().append('text')
      .attr('class', 'node-num').attr('data-stage', d => d.l === 0 ? 3 : 3 + d.l)
      .attr('x', d => xs[d.l]).attr('y', d => view.ys[d.l][d.i] + view.node / 2 + 11)

    // labels in the picture: the fixed P, the guess, and the weight it has to match
    gMarks.selectAll('*').remove()
    const yOut = view.ys[L - 1][0]
    const fanX = (xInput + input.width + xAddr - view.node / 2) / 2
    const fanY = Math.min(input.top, view.ys[0][0] - view.node / 2) - 40
    const note = gMarks.append('text').attr('class', 'fan-note').attr('data-stage', 3).attr('x', fanX).attr('y', fanY)
    note.append('tspan').attr('class', 'strong').text('× P')
    note.append('tspan').attr('x', fanX).attr('dy', 15).text('fixed random')
    note.append('tspan').attr('x', fanX).attr('dy', 15).text('never trained')
    gMarks.append('path').attr('class', 'compare-line').attr('data-stage', L + 3)
      .attr('d', 'M' + (xOut + view.node / 2 + 6) + ',' + yOut + 'L' + (view.xTarget - view.node / 2 - 6) + ',' + yOut)
    gMarks.append('text').attr('class', 'compare-label').attr('data-stage', L + 3)
      .attr('x', (xOut + view.xTarget) / 2).attr('y', yOut - 8).text('match?')
    view.target = gMarks.append('rect').attr('class', 'node target').attr('data-stage', L + 3)
      .attr('x', view.xTarget - view.node / 2).attr('y', yOut - view.node / 2).attr('width', view.node).attr('height', view.node).attr('rx', 6)
      .on('mouseenter', event => showCard(targetCard(event), event))
      .on('mousemove', event => showCard(targetCard(event), event))
      .on('mouseleave', hideCard)
    view.outText = gMarks.append('text').attr('class', 'node-value').attr('x', xOut).attr('y', yOut + view.node / 2 + 18)
    view.targetText = gMarks.append('text').attr('class', 'node-value').attr('x', view.xTarget).attr('y', yOut + view.node / 2 + 18)
    view.badgeWire = badge()
    view.badgeTarget = badge()

    buildHeads(t, W)
    view.update(theta, view.pred, view.goal)
  }

  function badge() {
    const g = gMarks.append('g').attr('class', 'badge')
    g.append('rect').attr('rx', 9).attr('height', 18)
    g.append('text')
    return g
  }

  function placeBadge(g, text, x, y) {
    const w = text.length * 7 + 14
    g.select('rect').attr('x', x - w / 2).attr('y', y).attr('width', w)
    g.select('text').text(text).attr('x', x).attr('y', y + 13).attr('text-anchor', 'middle')
  }

  // the column titles and the + and - buttons above the picture, like TensorFlow Playground
  function buildHeads(t, W) {
    heads.innerHTML = ''
    heads.style.width = W + 'px'
    const L = t.sizes.length
    const put = (x, html, cls) => {
      const h = el('div', 'net-head' + (cls ? ' ' + cls : ''), html)
      h.style.left = x + 'px'
      heads.appendChild(h)
      return h
    }
    put(view.inputX, '<b>Input</b><span>c, one-hot</span>', 'left')
    put(view.xs[0], '').appendChild(headRow('addr', 'Address', t.addr + ' numbers'))
    const mid = L > 2 ? (view.xs[1] + view.xs[L - 2]) / 2 : (view.xs[0] + view.xs[1]) / 2
    const hidden = put(mid, '', 'hidden')
    hidden.appendChild(headRow('layers', L > 2 ? (L - 2) + ' hidden layer' + (L > 3 ? 's' : '') : 'No hidden layers',
      L > 2 ? '' : 'f = S w'))
    if (L > 2) hidden.appendChild(headRow('width', '', t.width + ' neuron' + (t.width > 1 ? 's' : '') + ' each'))
    put(view.xs[L - 1], '<b>Output</b><span>its guess f(c)</span>')
    put(view.xTarget, view.goal ? '<b>Target</b><span>B’s weight</span>' : '<b>Target</b><span>its own θ<sub>c</sub></span>', 'right')
  }

  function headRow(what, title, text) {
    const row = el('div', 'pm-row')
    const minus = el('button', 'pm', '&minus;')
    const plus = el('button', 'pm', '+')
    minus.setAttribute('aria-label', 'fewer')
    plus.setAttribute('aria-label', 'more')
    minus.addEventListener('click', () => opts.onShape(what, -1))
    plus.addEventListener('click', () => opts.onShape(what, 1))
    // the picture in the intro only shows the network, without the buttons
    if (!opts.fixed) {
      row.appendChild(minus)
      row.appendChild(plus)
    }
    row.appendChild(el('div', 'pm-text', (title ? '<b>' + title + '</b>' : '') + (text ? '<span>' + text + '</span>' : '')))
    return row
  }

  function targetValue(c) {
    return view.goal ? view.goal[c] : view.theta[c]
  }

  function wireCard(d) {
    const t = view.t
    return cardRows('Weight #' + d.c, [
      ['wire', nodeName(t, d.l, d.j) + ' → ' + nodeName(t, d.l + 1, d.i)],
      ['value θ' + sub(d.c), fmt(view.theta[d.c], 4)],
      ['its guess f(' + d.c + ')', view.pred ? fmt(view.pred[d.c], 4) : 'n/a']
    ], 'click to follow this weight')
  }

  // which square of a neuron's picture is under the mouse (the square of weight #c), or null
  function pictureCell(event, x, y) {
    if (view.stage !== 0 || opts.fixed || !view.pics) return null
    const [mx, my] = d3.pointer(event, svg.node())
    const n = view.t.n
    const cols = Math.ceil(Math.sqrt(n))
    const rows = Math.ceil(n / cols)
    const col = Math.floor((mx - x + view.node / 2) / view.node * cols)
    const row = Math.floor((my - y + view.node / 2) / view.node * rows)
    const c = row * cols + col
    if (col < 0 || col >= cols || row < 0 || row >= rows || c >= n) return null
    return c
  }

  const PICTURE_NOTE = 'The picture has one square per weight, #0 at the top left. Blue +, red −.'

  function targetCard(event) {
    const L = view.t.sizes.length
    const square = pictureCell(event, view.xTarget, view.ys[L - 1][0])
    const c = square === null ? view.c : square
    const name = view.goal ? 'B’s weight #' + c : 'The real weight θ' + sub(c)
    const guess = square === null ? view.f : (view.pred ? view.pred[c] : NaN)
    return cardRows(name, [['value', fmt(targetValue(c), 4)], ['guess f(' + c + ')', fmt(guess, 4)]],
      square !== null ? PICTURE_NOTE : view.goal ? 'network B is our MNIST digit classifier' : 'the network has to print its own wire')
  }

  function nodeCard(d, event) {
    const t = view.t
    const buf = view.buf
    const act = actName(t.act)
    const last = d.l === t.sizes.length - 1
    // outside the walk-through the mouse is over the neuron's picture, so tell which weight that square is
    const c = pictureCell(event, view.xs[d.l], view.ys[d.l][d.i])
    if (c !== null) {
      const name = d.l === 0 ? 'Address number ' + (d.i + 1) : last ? 'The output' : 'Neuron ' + (d.i + 1) + ' of layer ' + d.l
      const rows = [[last ? 'guess f(' + c + ')' : (act ? 'after ' + act : 'value'), fmt(view.pics[d.l][d.i][c], 4)]]
      if (last) rows.push(['real weight', fmt(targetValue(c), 4)])
      return cardRows(name + ', for weight #' + c, rows, PICTURE_NOTE)
    }
    if (d.l === 0) {
      return cardRows('Address number ' + (d.i + 1) + ' of weight #' + view.c, [
        ['P[' + view.c + ', ' + (d.i + 1) + ']', fmt(buf.z[0][d.i], 4)],
        [act ? 'after ' + act : 'value', fmt(buf.a[0][d.i], 4)]
      ], 'row ' + view.c + ' of the fixed random table P')
    }
    return cardRows(last ? 'The output, f(' + view.c + ')' : 'Neuron ' + (d.i + 1) + ' of layer ' + d.l, [
      ['sum of wire × input', fmt(buf.z[d.l][d.i], 4)],
      [last ? 'the guess' : (act ? 'after ' + act : 'value'), fmt(buf.a[d.l][d.i], 4)]
    ], neuronFormula(t, view.theta, buf, d.l, d.i))
  }

  // what every neuron sends on, for every weight c, as a small picture inside the neuron (like TensorFlow Playground)
  function drawThumbs() {
    const t = view.t
    const L = t.sizes.length
    tctx.clearRect(0, 0, view.W, view.H)
    if (opts.fixed) return
    const vals = t.sizes.map(k => {
      const list = []
      for (let i = 0; i < k; i++) list.push(new Float64Array(t.n))
      return list
    })
    const buf = makeToyBuffers(t)
    for (let c = 0; c < t.n; c++) {
      toyForward(t, view.theta, c, buf)
      for (let l = 0; l < L; l++) for (let i = 0; i < t.sizes[l]; i++) vals[l][i][c] = buf.a[l][i]
    }
    view.pics = vals
    const target = view.goal || view.theta
    let big = 0
    for (let c = 0; c < t.n; c++) big = Math.max(big, Math.abs(target[c]))
    const outMax = niceMax(big)
    for (let l = 0; l < L; l++) {
      let most = 0
      for (const list of vals[l]) for (const v of list) most = Math.max(most, Math.abs(v))
      const max = l === L - 1 ? outMax : niceMax(most)
      for (let i = 0; i < t.sizes[l]; i++) paintThumb(vals[l][i], view.xs[l], view.ys[l][i], max)
    }
    paintThumb(target, view.xTarget, view.ys[L - 1][0], outMax)
  }

  // one pixel per weight on a tiny canvas, then stretched into the neuron's box
  const small = el('canvas')
  const sctx = small.getContext('2d')

  function paintThumb(values, x, y, max) {
    const n = values.length
    const cols = Math.ceil(Math.sqrt(n))
    const rows = Math.ceil(n / cols)
    if (small.width !== cols || small.height !== rows) {
      small.width = cols
      small.height = rows
    }
    const img = sctx.createImageData(cols, rows)
    for (let k = 0; k < cols * rows; k++) {
      const [r, g, b] = k < n ? colorFor(values[k], max) : [245, 245, 247]
      img.data[k * 4] = r
      img.data[k * 4 + 1] = g
      img.data[k * 4 + 2] = b
      img.data[k * 4 + 3] = 255
    }
    sctx.putImageData(img, 0, 0)
    const left = x - view.node / 2
    const top = y - view.node / 2
    tctx.save()
    tctx.beginPath()
    tctx.roundRect(left, top, view.node, view.node, 6)
    tctx.clip()
    tctx.imageSmoothingEnabled = false
    tctx.drawImage(small, left, top, view.node, view.node)
    tctx.restore()
  }

  // new weights: recolor the wires, then the rest
  view.update = function (theta, pred, goal) {
    const t = view.t
    view.theta = theta
    view.pred = pred
    view.goal = goal || null
    let big = 0
    for (let k = 0; k < t.n; k++) big = Math.max(big, Math.abs(theta[k]))
    view.wmax = niceMax(big)
    wires.attr('stroke', d => divergingColor(theta[d.c], view.wmax))
      .attr('stroke-width', d => wireWidth(theta[d.c], view.wmax))
    drawThumbs()
    view.select(view.c)
  }

  // follow weight c: light its input, draw its address, outline its wire, color every neuron by its value
  view.select = function (c) {
    const t = view.t
    const buf = view.buf
    view.c = c
    const L = t.sizes.length
    view.f = toyForward(t, view.theta, c, buf)
    let amax = 0
    for (let l = 0; l < L - 1; l++) for (const v of buf.a[l]) amax = Math.max(amax, Math.abs(v))
    amax = niceMax(amax)
    const target = targetValue(c)
    const tmax = niceMax(Math.max(Math.abs(target), Math.abs(view.f)))
    view.fills = d => d.l === L - 1 ? divergingColor(view.f, tmax) : divergingColor(buf.a[d.l][d.i], amax)
    view.targetFill = divergingColor(target, tmax)
    nums.text(d => fmt(buf.a[d.l][d.i], 2))
    view.outText.text(fmt(view.f, 3))
    view.targetText.text(fmt(target, 3))
    cells.classed('on', d => d.c === c)

    // the address: the 1 in the input picks row c of P
    const cell = view.cells[c]
    const x0 = view.inputX + cell.x + cell.size + 2
    const y0 = cell.y + cell.size / 2
    const fan = []
    for (let j = 0; j < t.addr; j++) fan.push(wirePath(x0, y0, view.xs[0] - view.node / 2, view.ys[0][j]))
    gFan.selectAll('*').remove()
    gFan.selectAll('path').data(fan).enter().append('path')
      .attr('class', 'pwire').attr('data-stage', 3).attr('d', d => d)

    // the chosen wire gets a dark outline and a number badge, and so does its target
    const info = weightInfo(t, c)
    const x1 = view.xs[info.layer] + view.node / 2
    const x2 = view.xs[info.layer + 1] - view.node / 2
    const y1 = view.ys[info.layer][info.from]
    const y2 = view.ys[info.layer + 1][info.to]
    gSel.selectAll('*').remove()
    gSel.append('path').attr('class', 'wire-sel').attr('d', wirePath(x1, y1, x2, y2))
      .attr('stroke-width', wireWidth(view.theta[c], view.wmax) + 5)
    placeBadge(view.badgeWire, '#' + c, (x1 + x2) / 2, (y1 + y2) / 2 - 26)
    placeBadge(view.badgeTarget, '#' + c, view.xTarget, view.ys[L - 1][0] - view.node / 2 - 24)
    view.focus(view.stage)
  }

  // the walk-through: parts already explained stay, the current part pulses, the rest waits faintly
  view.focus = function (stage) {
    view.stage = stage
    if (!view.t) return
    // outside the walk-through each neuron shows its picture, inside it shows the number for weight c
    const pictures = stage === 0 && !opts.fixed
    thumbs.style.opacity = pictures ? 1 : 0
    nodes.attr('fill', d => pictures ? 'rgba(255,255,255,0)' : view.fills(d))
    view.target.attr('fill', pictures ? 'rgba(255,255,255,0)' : view.targetFill)
    svg.classed('walking', stage > 0)
    svg.selectAll('[data-stage]').each(function () {
      const s = Number(this.getAttribute('data-stage'))
      const sel = d3.select(this)
      sel.classed('now', stage > 0 && s === stage)
      sel.classed('later', stage > 0 && s > stage)
    })
    gSel.classed('later', stage === 2 || stage === 3)
    view.badgeTarget.classed('later', stage > 0 && stage < view.stages())
  }

  // how many steps the walk-through has for this network
  view.stages = function () {
    return view.t.sizes.length + 3
  }

  view.hot = function (c) {
    wires.classed('hot', d => d.c === c)
  }

  return view
}

// every weight as a small square, one block per weight matrix (rows: where the wire goes, columns: where it comes from)
function weightGrid(container, opts) {
  const grid = { cells: [], t: null, sel: null }
  const box = el('div', 'wgrid' + (opts.small ? ' small' : ''))
  container.appendChild(box)

  grid.build = function (t) {
    grid.t = t
    box.innerHTML = ''
    grid.cells = []
    let rows = 0
    let cols = 0
    for (let l = 0; l + 1 < t.sizes.length; l++) {
      rows += t.sizes[l + 1]
      cols = Math.max(cols, t.sizes[l])
    }
    const blocks = t.sizes.length - 1
    const room = (opts.height || 220) - blocks * (opts.small ? 8 : 26)
    const size = Math.max(5, Math.min(opts.small ? 16 : 20, Math.floor(room / rows) - 2, Math.floor((opts.width || 200) / cols) - 2))
    for (let l = 0; l < blocks; l++) {
      const block = el('div', 'wblock')
      if (!opts.small) block.appendChild(el('div', 'wblock-name', blockName(t, l) + ' <span>' + t.sizes[l + 1] + ' × ' + t.sizes[l] + '</span>'))
      const cells = el('div', 'wcells')
      cells.style.gridTemplateColumns = 'repeat(' + t.sizes[l] + ', ' + size + 'px)'
      for (let i = 0; i < t.sizes[l + 1]; i++) {
        for (let j = 0; j < t.sizes[l]; j++) {
          const c = t.offs[l] + i * t.sizes[l] + j
          const cell = el('div', 'wcell')
          cell.style.width = size + 'px'
          cell.style.height = size + 'px'
          cell.dataset.c = c
          cells.appendChild(cell)
          grid.cells[c] = cell
        }
      }
      block.appendChild(cells)
      box.appendChild(block)
    }
    grid.sel = null
  }

  grid.draw = function (values, max) {
    for (let c = 0; c < grid.cells.length; c++) grid.cells[c].style.background = divergingColor(values[c], max)
  }

  grid.mark = function (c) {
    if (grid.sel !== null && grid.cells[grid.sel]) grid.cells[grid.sel].classList.remove('sel')
    grid.sel = c
    if (c !== null && grid.cells[c]) grid.cells[c].classList.add('sel')
  }

  grid.hot = function (c) {
    for (const cell of box.querySelectorAll('.wcell.hot')) cell.classList.remove('hot')
    if (c !== null && grid.cells[c]) grid.cells[c].classList.add('hot')
  }

  grid.broken = function (list) {
    for (const cell of box.querySelectorAll('.wcell.broken')) cell.classList.remove('broken')
    if (list) for (const c of list) grid.cells[c].classList.add('broken')
  }

  function cellOf(e) {
    const c = e.target.dataset ? e.target.dataset.c : undefined
    return c === undefined ? null : Number(c)
  }
  box.addEventListener('mouseover', e => {
    const c = cellOf(e)
    if (c === null) return
    if (opts.onHover) opts.onHover(c)
    if (opts.card) showCard(opts.card(c), e)
  })
  box.addEventListener('mousemove', e => {
    const c = cellOf(e)
    if (c !== null && opts.card) showCard(opts.card(c), e)
  })
  box.addEventListener('mouseleave', () => {
    if (opts.onHover) opts.onHover(null)
    hideCard()
  })
  box.addEventListener('click', e => {
    const c = cellOf(e)
    if (c !== null && opts.onPick) opts.onPick(c)
  })
  return grid
}
