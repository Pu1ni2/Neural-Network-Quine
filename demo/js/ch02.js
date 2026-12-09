// Chapter 2: how one weight flows through the network, with real numbers (like Transformer Explainer).

chapter(2, {
  init(stage) {
    this.stage = stage
    this.net = paperQuine()
    this.cache = makeCache(100)
    this.c = 4321
    const box = document.getElementById('flow')
    box.className = 'flow'
    const top = el('div', 'flow-top')
    box.appendChild(top)
    this.map = weightMap(top, {
      scale: 2.1,
      click: c => this.select(c),
      hover: c => {
        const p = weightPlace(c)
        return cardRows('Weight ' + c.toLocaleString(), [
          ['matrix', p.layer], ['row, column', p.row + ', ' + p.col], ['value', fmt(this.net.theta[c], 4)]
        ], 'click to send it through the network')
      }
    })
    this.info = el('div', 'flow-info')
    top.appendChild(this.info)
    this.svg = d3.select(box).append('svg').attr('class', 'flow-svg').attr('width', 900).attr('height', 300)
    this.overlay = d3.select(box).append('svg').attr('class', 'flow-overlay')
    this.map.draw(this.net.theta, 0.1)
    this.buildFlow()
    this.select(this.c)
    drawWhy()
  },

  step(n) {
    showScene(this.stage, n === 5 ? 'why' : 'flow')
    const bright = [
      ['map', 'input', 'output', 'real'],
      ['input', 'onehot', 'address'],
      ['address', 'layer1', 'layer2'],
      ['output', 'real', 'loop', 'map']
    ][Math.min(n, 4) - 1]
    this.bright = bright
    for (const name of ['input', 'onehot', 'address', 'layer1', 'layer2', 'output', 'real', 'loop']) {
      this.svg.selectAll('.g-' + name).transition().duration(500).style('opacity', bright.includes(name) ? 1 : 0.18)
    }
    this.overlay.transition().duration(500).style('opacity', bright.includes('loop') ? 1 : 0)
    d3.select(this.map.box).transition().duration(500).style('opacity', bright.includes('map') ? 1 : 0.35)
    setTimeout(() => this.drawLoop(), 50)
  },

  buildFlow() {
    const svg = this.svg
    const H = 220
    const top = 34
    this.cols = { onehot: 150, address: 300, layer1: 450, layer2: 600, output: 740, real: 840 }
    svg.append('style').text('.fl-name{font:600 13px Geist,sans-serif;fill:#1d1d1f}' +
      '.fl-sub{font:500 12px Geist,sans-serif;fill:#6e6e73}' +
      '.fl-num{font:600 15px Geist,sans-serif;fill:#1d1d1f;font-variant-numeric:tabular-nums}' +
      '.fl-op{font:500 12px "Geist Mono",monospace;fill:#6e6e73}')
    const ribbon = (x1, y1a, y1b, x2, y2a, y2b, cls) => {
      const mid = (x1 + x2) / 2
      const d = 'M' + x1 + ',' + y1a + ' C' + mid + ',' + y1a + ' ' + mid + ',' + y2a + ' ' + x2 + ',' + y2a +
        ' L' + x2 + ',' + y2b + ' C' + mid + ',' + y2b + ' ' + mid + ',' + y1b + ' ' + x1 + ',' + y1b + ' Z'
      svg.append('path').attr('class', cls).attr('d', d).attr('fill', '#e8e8ed').attr('opacity', 0.9)
    }
    const C = this.cols
    // input box
    const input = svg.append('g').attr('class', 'g-input')
    input.append('text').attr('class', 'fl-name').attr('x', 0).attr('y', 14).text('weight number c')
    input.append('rect').attr('x', 0).attr('y', top + H / 2 - 22).attr('width', 92).attr('height', 44).attr('rx', 10)
      .attr('fill', '#1d1d1f')
    this.cText = input.append('text').attr('x', 46).attr('y', top + H / 2 + 6).attr('text-anchor', 'middle')
      .attr('class', 'fl-num').style('fill', '#fff')
    // one-hot
    const onehot = svg.append('g').attr('class', 'g-onehot')
    onehot.append('text').attr('class', 'fl-name').attr('x', C.onehot - 30).attr('y', 14).text('one-hot')
    onehot.append('rect').attr('x', C.onehot).attr('y', top).attr('width', 10).attr('height', H).attr('rx', 3).attr('fill', '#f5f5f7')
      .attr('stroke', '#d2d2d7')
    this.tick = onehot.append('rect').attr('x', C.onehot - 3).attr('width', 16).attr('height', 3).attr('fill', '#1d1d1f')
    onehot.append('text').attr('class', 'fl-sub').attr('x', C.onehot - 30).attr('y', top + H + 22).text('20,100 long, one 1')
    ribbon(92, top + H / 2 - 22, top + H / 2 + 22, C.onehot, top + H / 2 - 22, top + H / 2 + 22, 'g-input')
    this.pickRibbon = svg.append('path').attr('class', 'g-onehot').attr('fill', '#e8e8ed')
    // strips
    const strip = (name, x, title, sub) => {
      const g = svg.append('g').attr('class', 'g-' + name)
      g.append('text').attr('class', 'fl-name').attr('x', x - 20).attr('y', 14).text(title)
      g.append('text').attr('class', 'fl-sub').attr('x', x - 20).attr('y', top + H + 22).text(sub)
      const cells = g.selectAll(null).data(d3.range(100)).enter().append('rect')
        .attr('x', x).attr('y', i => top + i * H / 100).attr('width', 18).attr('height', H / 100 + 0.3)
        .attr('fill', '#efefef')
        .on('mousemove', (event, i) => showCard(this.cellCard(name, i), event))
        .on('mouseleave', hideCard)
      return cells
    }
    this.cells = {
      address: strip('address', C.address, 'address: row c of P', '100 numbers, fixed'),
      layer1: strip('layer1', C.layer1, 'layer 1', 'SELU(W1 · address)'),
      layer2: strip('layer2', C.layer2, 'layer 2', 'SELU(W2 · layer 1)')
    }
    ribbon(C.address + 18, top, top + H, C.layer1, top, top + H, 'g-layer1')
    ribbon(C.layer1 + 18, top, top + H, C.layer2, top, top + H, 'g-layer2')
    svg.append('text').attr('class', 'fl-op g-layer1').attr('x', (C.address + C.layer1 + 18) / 2).attr('y', top + H / 2 + 4)
      .attr('text-anchor', 'middle').text('W1')
    svg.append('text').attr('class', 'fl-op g-layer2').attr('x', (C.layer1 + C.layer2 + 18) / 2).attr('y', top + H / 2 + 4)
      .attr('text-anchor', 'middle').text('W2')
    // output and the real weight
    ribbon(C.layer2 + 18, top, top + H, C.output, top + H / 2 - 14, top + H / 2 + 14, 'g-output')
    svg.append('text').attr('class', 'fl-op g-output').attr('x', (C.layer2 + C.output + 18) / 2).attr('y', top + H / 2 + 4)
      .attr('text-anchor', 'middle').text('W3')
    const out = svg.append('g').attr('class', 'g-output')
    out.append('text').attr('class', 'fl-name').attr('x', C.output - 4).attr('y', 14).text('guess f(c)')
    this.outCell = out.append('rect').attr('x', C.output).attr('y', top + H / 2 - 14).attr('width', 28).attr('height', 28)
      .attr('rx', 6).attr('stroke', '#1d1d1f').attr('stroke-width', 1)
      .on('mousemove', event => showCard(this.cellCard('output', 0), event)).on('mouseleave', hideCard)
    this.outText = out.append('text').attr('class', 'fl-num').attr('x', C.output - 4).attr('y', top + H / 2 + 44)
    const real = svg.append('g').attr('class', 'g-real')
    real.append('text').attr('class', 'fl-name').attr('x', C.real - 4).attr('y', 14).text('real θ').append('tspan').attr('baseline-shift', 'sub').attr('font-size', '10px').text('c')
    this.realCell = real.append('rect').attr('x', C.real).attr('y', top + H / 2 - 14).attr('width', 28).attr('height', 28)
      .attr('rx', 6).attr('stroke', '#1d1d1f').attr('stroke-width', 1)
    this.realText = real.append('text').attr('class', 'fl-num').attr('x', C.real - 4).attr('y', top + H / 2 + 44)
    this.errText = svg.append('text').attr('class', 'fl-sub g-real').attr('x', C.output - 4).attr('y', top + H / 2 + 72)
    this.top = top
    this.H = H
  },

  select(c) {
    this.c = c
    const net = this.net
    const out = forward(net, net.theta, c, this.cache)
    this.out = out
    const C = this.cols
    const H = this.H
    const top = this.top
    this.map.highlight(c)
    const p = weightPlace(c)
    this.info.innerHTML = '<div class="stat"><div class="label">weight</div><div class="value">' + c.toLocaleString() +
      '</div></div><div class="flow-where">' + p.layer + ', row ' + p.row + ', column ' + p.col + '</div>' +
      '<div class="flow-vals"><span>real &theta;<sub>c</sub></span><b>' + fmt(net.theta[c], 4) + '</b>' +
      '<span>guess f(c)</span><b>' + fmt(out, 4) + '</b></div>'
    this.cText.text(c.toLocaleString())
    const ty = top + c / net.n * H
    this.tick.attr('y', ty - 1.5)
    const mid = (C.onehot + 10 + C.address) / 2
    this.pickRibbon.attr('d', 'M' + (C.onehot + 10) + ',' + (ty - 2) + ' C' + mid + ',' + (ty - 2) + ' ' + mid + ',' + top +
      ' ' + C.address + ',' + top + ' L' + C.address + ',' + (top + H) + ' C' + mid + ',' + (top + H) + ' ' + mid + ',' +
      (ty + 2) + ' ' + (C.onehot + 10) + ',' + (ty + 2) + ' Z')
    const strips = [['address', this.cache.a0], ['layer1', this.cache.a1], ['layer2', this.cache.a2]]
    strips.forEach(([name, values], k) => {
      this.cells[name].interrupt().attr('fill', '#efefef').transition().delay(120 + k * 160).duration(260)
        .attr('fill', i => divergingColor(values[i], 0.1))
    })
    this.outCell.interrupt().attr('fill', '#efefef').transition().delay(640).duration(260).attr('fill', divergingColor(out, 0.1))
    this.realCell.attr('fill', divergingColor(net.theta[c], 0.1))
    this.outText.text(fmt(out, 4))
    this.realText.text(fmt(net.theta[c], 4))
    const e = out - net.theta[c]
    this.errText.text('error² = ' + (e * e).toFixed(5))
    this.drawLoop()
  },

  // the arrow from the real weight back to its square on the map
  drawLoop() {
    const box = document.getElementById('flow').getBoundingClientRect()
    const cell = this.realCell.node().getBoundingClientRect()
    const [mx, my] = mapXY(this.c)
    const canvas = this.map.canvas.getBoundingClientRect()
    if (!box.width || !canvas.width) return
    const x1 = cell.left + cell.width / 2 - box.left
    const y1 = cell.top - box.top - 18
    const x2 = canvas.left + (mx + 0.5) * this.map.scale - box.left
    const y2 = canvas.top + (my + 0.5) * this.map.scale - box.top
    this.overlay.attr('width', box.width).attr('height', box.height).selectAll('*').remove()
    const d = 'M' + x1 + ',' + y1 + ' C' + x1 + ',' + (y2 - 60) + ' ' + (x2 + 160) + ',' + (y2 - 30) + ' ' + (x2 + 8) + ',' + (y2 - 2)
    this.overlay.append('path').attr('d', d).attr('fill', 'none').attr('stroke', '#1d1d1f').attr('stroke-width', 1.5)
      .attr('stroke-dasharray', '5 4')
    this.overlay.append('circle').attr('cx', x2).attr('cy', y2).attr('r', 3).attr('fill', '#1d1d1f')
    this.overlay.append('text').attr('x', x1 - 8).attr('y', (y1 + y2) / 2).attr('text-anchor', 'end')
      .attr('class', 'loop-label').text('the answer should equal this weight')
  },

  cellCard(name, i) {
    const k = this.cache
    const t = this.net.theta
    if (name === 'address') {
      return cardRows('Address, entry ' + i, [['P[c, ' + i + ']', fmt(this.net.proj[this.c * 100 + i], 4)], ['after SELU', fmt(k.a0[i], 4)]],
        'P is random and never trained')
    }
    if (name === 'layer1') {
      return cardRows('Layer 1, unit ' + i, [['sum', fmt(k.z1[i], 4)], ['after SELU', fmt(k.a1[i], 4)]],
        'Σ<sub>j</sub> W1[' + i + ', j] · address<sub>j</sub><br>uses weights ' + (i * 100) + ' to ' + (i * 100 + 99))
    }
    if (name === 'layer2') {
      return cardRows('Layer 2, unit ' + i, [['sum', fmt(k.z2[i], 4)], ['after SELU', fmt(k.a2[i], 4)]],
        'Σ<sub>j</sub> W2[' + i + ', j] · layer1<sub>j</sub><br>uses weights ' + (10000 + i * 100) + ' to ' + (10000 + i * 100 + 99))
    }
    return cardRows('The guess', [['f(c)', fmt(this.out, 4)], ['real θ<sub>c</sub>', fmt(t[this.c], 4)]],
      'Σ<sub>i</sub> W3[i] · layer2<sub>i</sub><br>uses weights 20,000 to 20,099')
  }
})

// why the address layer is fixed: how many weights the network would have to copy
function drawWhy() {
  const box = document.getElementById('whyP')
  box.className = 'why'
  const rows = [
    ['Fixed random P, as in the paper', 20100, 'the network copies 20,100 weights'],
    ['Learned first layer instead', 2030100, '20,100 + 20,100 × 100 = 2,030,100 weights']
  ]
  let html = '<div class="chart-title">A learned address layer would make the job 100 times bigger</div>'
  for (const [name, n, sub] of rows) {
    html += '<div class="why-row"><div class="why-name">' + name + '</div><div class="why-track"><div class="why-bar" style="width:' +
      Math.max(0.6, n / 2030100 * 100) + '%"></div><span class="why-num">' + n.toLocaleString() + '</span></div>' +
      '<div class="why-sub">' + sub + '</div></div>'
  }
  box.innerHTML = html
}
