// Drawing: colors, weight maps, line charts, scatter plots and histograms.

// ---------- colors ----------

// positive = blue, 0 = gray, negative = red (the same meaning on every slide)
const divergingScale = d3.scaleLinear()
  .domain([-1, -0.55, 0, 0.55, 1])
  .range(['#9e1b1f', '#ec4647', '#efefef', '#257de0', '#0f4a96'])
  .interpolate(d3.interpolateLab)
  .clamp(true)

function divergingColor(v, max) {
  return divergingScale(v / max)
}

// 512 colors from -1 to +1, as [r, g, b], for fast canvas drawing
const COLOR_TABLE = []
for (let i = 0; i < 512; i++) {
  const c = d3.rgb(divergingScale(i / 511 * 2 - 1))
  COLOR_TABLE.push([c.r, c.g, c.b])
}

function colorFor(v, max) {
  if (!isFinite(v)) return [255, 255, 255]
  let i = Math.round((v / max + 1) / 2 * 511)
  if (i < 0) i = 0
  if (i > 511) i = 511
  return COLOR_TABLE[i]
}

const SERIES = {
  sgd: { label: 'SGD', color: '#257de0' },
  momentum: { label: 'Momentum', color: '#f47230' },
  adam: { label: 'Adam', color: '#00b894' },
  adagrad: { label: 'Adagrad', color: '#f2a600' },
  adamax: { label: 'Adamax', color: '#ee7fac' },
  rmsprop: { label: 'RMSprop', color: '#008a17' }
}

// ---------- reading the data files ----------

function decodeFloats(text) {
  const bin = atob(text)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new Float32Array(bytes.buffer)
}

function decodeHalfs(text) {
  const bin = atob(text)
  const out = new Float32Array(bin.length / 2)
  for (let i = 0; i < out.length; i++) {
    const h = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8)
    const sign = h & 0x8000 ? -1 : 1
    const exp = (h >> 10) & 0x1f
    const frac = h & 0x3ff
    if (exp === 0) out[i] = sign * frac * Math.pow(2, -24)
    else if (exp === 31) out[i] = frac ? NaN : sign * Infinity
    else out[i] = sign * (1 + frac / 1024) * Math.pow(2, exp - 15)
  }
  return out
}

// ---------- weight map: the 20,100 weights of the paper's network as pixels ----------
// W1 (100 x 100), W2 (100 x 100) and W3 (100 numbers, drawn as a thin column)

const MAP_W = 215
const MAP_H = 100

function mapXY(c) {
  if (c < 10000) return [c % 100, Math.floor(c / 100)]
  if (c < 20000) return [106 + (c - 10000) % 100, Math.floor((c - 10000) / 100)]
  return [212, c - 20000]
}

function mapIndex(x, y) {
  if (y < 0 || y >= 100) return -1
  if (x >= 0 && x < 100) return y * 100 + x
  if (x >= 106 && x < 206) return 10000 + y * 100 + (x - 106)
  if (x >= 212 && x < 215) return 20000 + y
  return -1
}

function weightMap(container, opts) {
  opts = opts || {}
  const scale = opts.scale || 2.4
  const box = el('div', 'wmap')
  if (opts.title) box.appendChild(el('div', 'wmap-title', opts.title))
  const holder = el('div')
  holder.style.position = 'relative'
  const canvas = el('canvas')
  canvas.width = MAP_W
  canvas.height = MAP_H
  canvas.style.width = MAP_W * scale + 'px'
  canvas.style.height = MAP_H * scale + 'px'
  holder.appendChild(canvas)
  const ring = el('div')
  ring.style.cssText = 'position:absolute;pointer-events:none;border:2px solid #1d1d1f;border-radius:2px;' +
    'box-shadow:0 0 0 2px #fff;display:none;transition:left .35s var(--ease),top .35s var(--ease)'
  holder.appendChild(ring)
  box.appendChild(holder)
  const names = el('div', 'names')
  names.innerHTML = '<span style="left:0">W1 &middot; 100 &times; 100</span>' +
    '<span style="left:' + 106 * scale + 'px">W2 &middot; 100 &times; 100</span>' +
    '<span style="left:' + 206 * scale + 'px">W3</span>'
  box.appendChild(names)
  container.appendChild(box)

  const ctx = canvas.getContext('2d')
  const image = ctx.createImageData(MAP_W, MAP_H)
  const map = { box, canvas, scale, values: null, max: 0.1 }

  map.draw = function (values, max) {
    map.values = values
    map.max = max || map.max
    const d = image.data
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255
      d[i + 1] = 255
      d[i + 2] = 255
      d[i + 3] = 255
    }
    for (let c = 0; c < values.length; c++) {
      const [x, y] = mapXY(c)
      const col = colorFor(values[c], map.max)
      const width = c >= 20000 ? 3 : 1
      for (let k = 0; k < width; k++) {
        const p = (y * MAP_W + x + k) * 4
        d[p] = col[0]
        d[p + 1] = col[1]
        d[p + 2] = col[2]
      }
    }
    ctx.putImageData(image, 0, 0)
  }

  map.highlight = function (c) {
    if (c === null || c < 0) {
      ring.style.display = 'none'
      return
    }
    const [x, y] = mapXY(c)
    const w = c >= 20000 ? 3 : 1
    ring.style.display = 'block'
    ring.style.left = (x * scale - 4) + 'px'
    ring.style.top = (y * scale - 4) + 'px'
    ring.style.width = (w * scale + 8) + 'px'
    ring.style.height = (scale + 8) + 'px'
  }

  function indexAt(e) {
    const r = canvas.getBoundingClientRect()
    const x = Math.floor((e.clientX - r.left) / r.width * MAP_W)
    const y = Math.floor((e.clientY - r.top) / r.height * MAP_H)
    return mapIndex(x, y)
  }

  canvas.addEventListener('mousemove', e => {
    const c = indexAt(e)
    if (c < 0 || !map.values) return hideCard()
    if (opts.hover) showCard(opts.hover(c), e)
  })
  canvas.addEventListener('mouseleave', hideCard)
  canvas.addEventListener('click', e => {
    const c = indexAt(e)
    if (c >= 0 && opts.click) opts.click(c)
  })
  return map
}

// a small grid of numbers as colored squares (used for strips and the one-layer quine)
function cellCanvas(container, cols, rows, scale) {
  const canvas = el('canvas')
  canvas.width = cols
  canvas.height = rows
  canvas.style.width = cols * scale + 'px'
  canvas.style.height = rows * scale + 'px'
  canvas.style.imageRendering = 'pixelated'
  canvas.style.display = 'block'
  container.appendChild(canvas)
  const ctx = canvas.getContext('2d')
  const image = ctx.createImageData(cols, rows)
  canvas.draw = function (values, max) {
    const d = image.data
    for (let i = 0; i < cols * rows; i++) {
      const col = i < values.length ? colorFor(values[i], max) : [255, 255, 255]
      d[i * 4] = col[0]
      d[i * 4 + 1] = col[1]
      d[i * 4 + 2] = col[2]
      d[i * 4 + 3] = 255
    }
    ctx.putImageData(image, 0, 0)
  }
  canvas.cellAt = function (e) {
    const r = canvas.getBoundingClientRect()
    const x = Math.floor((e.clientX - r.left) / r.width * cols)
    const y = Math.floor((e.clientY - r.top) / r.height * rows)
    if (x < 0 || y < 0 || x >= cols || y >= rows) return -1
    return y * cols + x
  }
  return canvas
}

// ---------- line chart ----------
// series: [{ id, label, color, values: [[x, y], ...], faint, dashed, width, end }]
// lines: [{ y, label }] flat reference lines, notes: [{ x, y, text, dx, dy }]

function lineChart(container, opts) {
  opts = opts || {}
  const box = el('div', 'chart')
  if (opts.title) box.appendChild(el('div', 'chart-title', opts.title))
  if (opts.sub) box.appendChild(el('div', 'chart-sub', opts.sub))
  const plot = el('div')
  plot.style.position = 'relative'
  box.appendChild(plot)
  container.appendChild(box)
  const margin = Object.assign({ top: 32, right: 120, bottom: 36, left: 52 }, opts.margin || {})
  const chart = { box, opts, series: [], lines: [], notes: [], table: false }

  const numbersBtn = el('button', 'numbers-btn', 'Numbers')
  numbersBtn.addEventListener('click', () => {
    chart.table = !chart.table
    numbersBtn.textContent = chart.table ? 'Chart' : 'Numbers'
    chart.render()
  })
  numbersBtn.style.right = margin.right + 'px'
  if (opts.numbers !== false) plot.appendChild(numbersBtn)

  chart.update = function (series, extra) {
    chart.series = series
    extra = extra || {}
    chart.lines = extra.lines || []
    chart.notes = extra.notes || []
    chart.render()
  }

  chart.render = function () {
    for (const old of plot.querySelectorAll('svg, .table-scroll')) old.remove()
    if (chart.table) return renderTable()
    const width = Math.max(200, opts.width || plot.clientWidth || container.clientWidth || 600)
    const height = opts.height || 300
    const w = width - margin.left - margin.right
    const h = height - margin.top - margin.bottom
    const svg = d3.select(plot).insert('svg', ':first-child').attr('width', width).attr('height', height)
    const g = svg.append('g').attr('transform', 'translate(' + margin.left + ',' + margin.top + ')')

    const all = []
    for (const s of chart.series) for (const p of s.values) if (p[1] !== null && isFinite(p[1])) all.push(p)
    const xs = opts.xDomain || d3.extent(all, p => p[0])
    let ys = opts.yDomain
    if (!ys) {
      ys = d3.extent(all.concat(chart.lines.map(l => [0, l.y])), p => p[1])
      if (!opts.yLog) ys = [Math.min(0, ys[0]), ys[1] * 1.05]
    }
    const x = (opts.xLog ? d3.scaleLog() : d3.scaleLinear()).domain(xs).range([0, w])
    const y = (opts.yLog ? d3.scaleLog() : d3.scaleLinear()).domain(ys).range([h, 0])
    if (opts.yLog) y.clamp(true)
    chart.x = x
    chart.y = y

    const yTicks = opts.yTicks || (opts.yLog ? logTicks(ys) : y.ticks(5))
    g.append('g').attr('class', 'grid')
      .call(d3.axisLeft(y).tickValues(yTicks).tickSize(-w).tickFormat(''))
    const xAxis = d3.axisBottom(x).tickSizeOuter(0)
    if (opts.xTickValues) xAxis.tickValues(opts.xTickValues)
    else xAxis.ticks(opts.xTicks || 6, opts.xFormat || null)
    if (opts.xTickFormat) xAxis.tickFormat(opts.xTickFormat)
    g.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + h + ')').call(xAxis)
    g.append('g').attr('class', 'axis')
      .call(d3.axisLeft(y).tickValues(yTicks).tickFormat(opts.yFormat || (opts.yLog ? logFormat : defaultFormat)).tickSize(0).tickPadding(8))
      .call(a => a.select('.domain').remove())
    if (opts.xLabel) {
      g.append('text').attr('class', 'axis-label').attr('x', w).attr('y', h + 32).attr('text-anchor', 'end').text(opts.xLabel)
    }
    if (opts.yLabel) {
      g.append('text').attr('class', 'axis-label').attr('x', -margin.left + 2).attr('y', -18)
        .attr('text-anchor', 'start').text(opts.yLabel)
    }

    // reference lines, like "predict 0"
    for (const l of chart.lines) {
      g.append('line').attr('x1', 0).attr('x2', w).attr('y1', y(l.y)).attr('y2', y(l.y))
        .attr('stroke', l.color || '#1d1d1f').attr('stroke-width', 1.5).attr('stroke-dasharray', '5 4')
    }

    const line = d3.line().defined(p => p[1] !== null && isFinite(p[1]) && (!opts.yLog || p[1] > 0))
      .x(p => x(p[0])).y(p => y(p[1]))
    const order = chart.series.slice().sort((a, b) => (b.faint ? 1 : 0) - (a.faint ? 1 : 0))
    for (const s of order) {
      g.append('path').attr('d', line(s.values)).attr('fill', 'none')
        .attr('stroke', s.faint ? '#c7c7cc' : s.color)
        .attr('stroke-width', s.width || (s.faint ? 1.5 : 2))
        .attr('stroke-dasharray', s.dashed ? '5 4' : null)
        .attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round')
      if (s.dots) {
        g.selectAll(null).data(s.values.filter(p => p[1] !== null && isFinite(p[1]))).enter().append('circle')
          .attr('cx', p => x(p[0])).attr('cy', p => y(p[1])).attr('r', 4)
          .attr('fill', s.color).attr('stroke', '#fff').attr('stroke-width', 2)
      }
    }

    // labels at the line ends, pushed apart so they don't overlap
    const ends = []
    for (const s of chart.series) {
      if (s.end === false || s.faint) continue
      const good = s.values.filter(p => p[1] !== null && isFinite(p[1]) && (!opts.yLog || p[1] > 0))
      if (!good.length) continue
      const last = good[good.length - 1]
      ends.push({ s, px: x(last[0]), py: y(last[1]), v: last[1], ty: y(last[1]) })
    }
    ends.sort((a, b) => a.ty - b.ty)
    for (let i = 1; i < ends.length; i++) if (ends[i].ty - ends[i - 1].ty < 15) ends[i].ty = ends[i - 1].ty + 15
    for (let i = ends.length - 2; i >= 0; i--) {
      if (ends[i].ty > h) ends[i].ty = h
      if (ends[i + 1].ty - ends[i].ty < 15) ends[i].ty = ends[i + 1].ty - 15
    }
    for (const e of ends) {
      g.append('circle').attr('cx', e.px).attr('cy', e.py).attr('r', 4).attr('fill', e.s.color)
        .attr('stroke', '#fff').attr('stroke-width', 2)
      const t = g.append('text').attr('class', 'end-label').attr('x', e.px + 10).attr('y', e.ty + 4)
      t.append('tspan').text(e.s.label + ' ')
      if (e.s.showValue !== false) t.append('tspan').attr('class', 'soft').text((opts.valueFormat || defaultFormat)(e.v))
    }
    for (const l of chart.lines) {
      if (!l.label) continue
      g.append('text').attr('class', 'note-label').attr('x', w + 10).attr('y', y(l.y) + 4).text(l.label)
    }
    for (const n of chart.notes) {
      const nx = x(n.x)
      const ny = y(n.y)
      const tx = nx + (n.dx || 0)
      const ty = ny + (n.dy || -40)
      const lines = n.text.split('\n').length
      g.append('line').attr('x1', nx).attr('y1', ny).attr('x2', tx).attr('y2', ty + (n.dy > 0 ? -12 : 6 + 15 * (lines - 1)))
        .attr('stroke', '#1d1d1f').attr('stroke-width', 1)
      g.append('circle').attr('cx', nx).attr('cy', ny).attr('r', 3).attr('fill', '#1d1d1f')
      const text = g.append('text').attr('class', 'note-label').attr('x', tx).attr('y', ty)
        .attr('text-anchor', n.anchor || 'middle')
      n.text.split('\n').forEach((part, i) => text.append('tspan').attr('x', tx).attr('dy', i ? 15 : 0).text(part))
    }

    // hover: a line across the chart and the values of every series at that point
    const hover = g.append('line').attr('y1', 0).attr('y2', h).attr('stroke', '#86868b').attr('stroke-width', 1)
      .style('display', 'none')
    g.append('rect').attr('width', w).attr('height', h).attr('fill', 'transparent')
      .on('mousemove', event => {
        const [mx] = d3.pointer(event)
        const xv = x.invert(mx)
        let best = null
        for (const s of chart.series) for (const p of s.values) {
          if (best === null || Math.abs(p[0] - xv) < Math.abs(best - xv)) best = p[0]
        }
        if (best === null) return
        hover.style('display', null).attr('x1', x(best)).attr('x2', x(best))
        const rows = []
        for (const s of chart.series) {
          const p = s.values.find(q => q[0] === best)
          if (p) rows.push(['<i style="background:' + (s.faint ? '#c7c7cc' : s.color) + '"></i>' + s.label,
            (opts.valueFormat || defaultFormat)(p[1])])
        }
        for (const l of chart.lines) if (l.label) rows.push([l.label, (opts.valueFormat || defaultFormat)(l.y)])
        showCard(cardRows((opts.xName || 'x') + ' ' + (opts.xFormat ? d3.format(opts.xFormat)(best) : best), rows), event)
      })
      .on('mouseleave', () => {
        hover.style('display', 'none')
        hideCard()
      })
  }

  function renderTable() {
    const xsAll = new Set()
    for (const s of chart.series) for (const p of s.values) xsAll.add(p[0])
    let xs = Array.from(xsAll).sort((a, b) => a - b)
    if (xs.length > 14) {
      const keep = []
      for (let i = 0; i < 13; i++) keep.push(xs[Math.round(i * (xs.length - 1) / 12)])
      xs = Array.from(new Set(keep))
    }
    let html = '<table class="table-view"><tr><th>' + (opts.xName || 'x') + '</th>'
    for (const s of chart.series) html += '<th>' + s.label + '</th>'
    html += '</tr>'
    for (const xv of xs) {
      html += '<tr><td>' + xv + '</td>'
      for (const s of chart.series) {
        const p = s.values.find(q => q[0] === xv)
        html += '<td>' + (p ? (opts.valueFormat || defaultFormat)(p[1]) : '') + '</td>'
      }
      html += '</tr>'
    }
    html += '</table>'
    const wrap = el('div', 'table-scroll', html)
    wrap.style.maxHeight = (opts.height || 300) + 'px'
    plot.insertBefore(wrap, plot.firstChild)
  }

  return chart
}

function defaultFormat(v) {
  if (v === null || v === undefined || !isFinite(v)) return 'n/a'
  const a = Math.abs(v)
  if (a === 0) return '0'
  if (a >= 1e5) return sciFormat(v)
  if (a >= 100) return d3.format(',.0f')(v)
  if (a >= 10) return d3.format('.1f')(v)
  if (a >= 1) return d3.format('.2f')(v)
  if (a >= 0.01) return d3.format('.3f')(v)
  return sciFormat(v)
}

// 1.1e+27 -> "1.1×10²⁷"
function sciFormat(v) {
  const [m, e] = d3.format('.1e')(v).split('e')
  return m + '×10' + superscript(Number(e))
}

// 0.001 -> "10⁻³", 0.1 -> "0.1", 1000 -> "1,000"
function superscript(n) {
  const sup = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' }
  return String(n).split('').map(ch => sup[ch]).join('')
}

function logFormat(v) {
  const e = Math.round(Math.log10(v))
  if (Math.abs(v - Math.pow(10, e)) < 1e-9 * Math.pow(10, e)) {
    if (e >= -2 && e < 5) return d3.format(',')(Number(v.toPrecision(1)))
    return '10' + superscript(e)
  }
  if (v >= 1 && v < 1e5) return d3.format(',')(v)
  return defaultFormat(v)
}

function logTicks(domain) {
  const ticks = []
  const lo = Math.floor(Math.log10(domain[0]))
  const hi = Math.ceil(Math.log10(domain[1]))
  const step = Math.max(1, Math.ceil((hi - lo) / 6))
  for (let e = lo; e <= hi; e += step) {
    const v = Math.pow(10, e)
    if (v >= domain[0] * 0.999 && v <= domain[1] * 1.001) ticks.push(v)
  }
  return ticks
}

function points(history, key, xKey) {
  return history[xKey || 'epoch'].map((x, i) => [x, history[key][i]])
}

// ---------- scatter: every weight against its guess ----------

function scatterPlot(container, opts) {
  opts = opts || {}
  const size = opts.size || 420
  const margin = { top: 30, right: 120, bottom: 40, left: 56 }
  const box = el('div', 'chart')
  box.style.width = size + margin.left + margin.right + 'px'
  const holder = el('div')
  holder.style.position = 'relative'
  box.appendChild(holder)
  container.appendChild(box)
  const canvas = el('canvas')
  const dpr = window.devicePixelRatio || 1
  canvas.width = size * dpr
  canvas.height = size * dpr
  canvas.style.cssText = 'position:absolute;left:' + margin.left + 'px;top:' + margin.top + 'px;width:' + size + 'px;height:' + size + 'px'
  const svg = d3.select(holder).append('svg').attr('width', size + margin.left + margin.right).attr('height', size + margin.top + margin.bottom)
  holder.appendChild(canvas)
  const top = d3.select(holder).append('svg').attr('width', size + margin.left + margin.right)
    .attr('height', size + margin.top + margin.bottom).style('position', 'absolute').style('left', 0).style('top', 0)
  const ctx = canvas.getContext('2d')
  ctx.scale(dpr, dpr)

  const plot = { box }
  plot.draw = function (xs, ys, lim, extra) {
    extra = extra || {}
    const x = d3.scaleLinear().domain([-lim, lim]).range([0, size])
    const y = d3.scaleLinear().domain([-lim, lim]).range([size, 0])
    svg.selectAll('*').remove()
    top.selectAll('*').remove()
    const g = svg.append('g').attr('transform', 'translate(' + margin.left + ',' + margin.top + ')')
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-size).tickFormat(''))
    g.append('g').attr('class', 'grid').attr('transform', 'translate(0,' + size + ')')
      .call(d3.axisBottom(x).ticks(5).tickSize(-size).tickFormat(''))
    g.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + size + ')').call(d3.axisBottom(x).ticks(5).tickSizeOuter(0))
    g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5).tickSize(0).tickPadding(8)).call(a => a.select('.domain').remove())
    g.append('text').attr('class', 'axis-label').attr('x', size).attr('y', size + 34).attr('text-anchor', 'end')
      .text(opts.xLabel || 'real weight θ')
    g.append('text').attr('class', 'axis-label').attr('x', -margin.left + 2).attr('y', -16).text(opts.yLabel || 'guess f(c)')

    ctx.clearRect(0, 0, size, size)
    ctx.fillStyle = opts.color || 'rgba(37, 125, 224, 0.28)'
    for (let i = 0; i < xs.length; i++) {
      const px = x(xs[i])
      const py = y(ys[i])
      if (px < 0 || px > size || py < 0 || py > size) continue
      ctx.fillRect(px - 1, py - 1, 2.2, 2.2)
    }

    const t = top.append('g').attr('transform', 'translate(' + margin.left + ',' + margin.top + ')')
    t.append('line').attr('x1', x(-lim)).attr('y1', y(-lim)).attr('x2', x(lim)).attr('y2', y(lim))
      .attr('stroke', '#1d1d1f').attr('stroke-width', 1.5).attr('stroke-dasharray', '5 4')
    t.append('text').attr('class', 'note-label').attr('x', size + 8).attr('y', y(lim) + 4).text('perfect copy')
    t.append('line').attr('x1', 0).attr('x2', size).attr('y1', y(0)).attr('y2', y(0))
      .attr('stroke', '#86868b').attr('stroke-width', 1)
    t.append('text').attr('class', 'note-label').attr('x', size + 8).attr('y', y(0) + 4).text('answer 0')
    if (extra.label) {
      t.append('text').attr('class', 'end-label').attr('x', 10).attr('y', 20).text(extra.label)
    }
  }
  return plot
}

// ---------- histogram of two sets of numbers ----------

function histogram(container, opts) {
  opts = opts || {}
  const chart = lineChart(container, Object.assign({ numbers: true, xName: 'weight' }, opts))
  chart.setData = function (sets, lim, bins) {
    bins = bins || 60
    const series = []
    for (const s of sets) {
      const counts = new Array(bins).fill(0)
      for (const v of s.values) {
        const k = Math.floor((v + lim) / (2 * lim) * bins)
        if (k >= 0 && k < bins) counts[k] += 1
      }
      const pts = counts.map((n, k) => [Number((-lim + (k + 0.5) * 2 * lim / bins).toFixed(4)), n])
      series.push({ id: s.id, label: s.label, color: s.color, values: pts, width: 2, showValue: false })
    }
    chart.update(series)
  }
  return chart
}

// ---------- dot rows: two or three numbers per row on one axis ----------
// rows: [{ label, marks: [{ v, kind: 'dot' | 'ring' | 'tick', color }], text }]

function dotRows(container, rows, opts) {
  opts = opts || {}
  const box = el('div', 'chart')
  if (opts.title) box.appendChild(el('div', 'chart-title', opts.title))
  container.appendChild(box)
  const width = opts.width || container.clientWidth || 760
  const rowH = opts.rowHeight || 40
  const margin = { top: 34, right: opts.right || 150, bottom: 40, left: opts.left || 200 }
  const w = width - margin.left - margin.right
  const h = rows.length * rowH
  const svg = d3.select(box).append('svg').attr('width', width).attr('height', h + margin.top + margin.bottom)
  const g = svg.append('g').attr('transform', 'translate(' + margin.left + ',' + margin.top + ')')
  const x = (opts.log ? d3.scaleLog() : d3.scaleLinear()).domain(opts.domain).range([0, w]).clamp(true)
  const ticks = opts.log ? logTicks(opts.domain) : x.ticks(6)
  g.append('g').attr('class', 'grid').attr('transform', 'translate(0,' + h + ')')
    .call(d3.axisBottom(x).tickValues(ticks).tickSize(-h).tickFormat(''))
  g.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + h + ')')
    .call(d3.axisBottom(x).tickValues(ticks).tickFormat(opts.format || (opts.log ? logFormat : defaultFormat)).tickSizeOuter(0))
  if (opts.xLabel) g.append('text').attr('class', 'axis-label').attr('x', w).attr('y', h + 34).attr('text-anchor', 'end').text(opts.xLabel)
  if (opts.line !== undefined) {
    g.append('line').attr('x1', x(opts.line)).attr('x2', x(opts.line)).attr('y1', -8).attr('y2', h)
      .attr('stroke', '#1d1d1f').attr('stroke-width', 1.5).attr('stroke-dasharray', '5 4')
    g.append('text').attr('class', 'note-label').attr('x', x(opts.line)).attr('y', -14).attr('text-anchor', 'middle').text(opts.lineLabel || '')
  }
  rows.forEach((r, i) => {
    const y = i * rowH + rowH / 2
    g.append('text').attr('class', 'end-label').attr('x', -14).attr('y', y + 4).attr('text-anchor', 'end').text(r.label)
    const vs = r.marks.map(m => x(m.v))
    g.append('line').attr('x1', Math.min(...vs)).attr('x2', Math.max(...vs)).attr('y1', y).attr('y2', y)
      .attr('stroke', '#c7c7cc').attr('stroke-width', 2)
    for (const m of r.marks) {
      if (m.kind === 'tick') {
        g.append('line').attr('x1', x(m.v)).attr('x2', x(m.v)).attr('y1', y - 9).attr('y2', y + 9).attr('stroke', '#1d1d1f').attr('stroke-width', 2)
      } else {
        g.append('circle').attr('cx', x(m.v)).attr('cy', y).attr('r', m.kind === 'ring' ? 6 : 5.5)
          .attr('fill', m.kind === 'ring' ? '#fff' : m.color).attr('stroke', m.kind === 'ring' ? '#1d1d1f' : '#fff')
          .attr('stroke-width', 2)
      }
    }
    if (r.text) g.append('text').attr('class', 'end-label').attr('x', w + 14).attr('y', y + 4).append('tspan').attr('class', 'soft').text(r.text)
    g.append('rect').attr('x', -margin.left).attr('y', y - rowH / 2).attr('width', width).attr('height', rowH).attr('fill', 'transparent')
      .on('mousemove', event => showCard(cardRows(r.label, r.marks.map(m => [m.name || '', (opts.cardFormat || defaultFormat)(m.v)])), event))
      .on('mouseleave', hideCard)
  })
  return box
}
