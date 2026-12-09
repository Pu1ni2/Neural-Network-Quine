// Chapter 1: what a quine is.

const QUINE_CODE = 'const q = "const q = ?\\nprint(q.replace(\'?\', JSON.stringify(q)))"\n' +
  'print(q.replace(\'?\', JSON.stringify(q)))'

chapter(1, {
  init(stage) {
    this.stage = stage
    const box = document.getElementById('quineBox')
    box.innerHTML =
      '<div class="code-label">Program</div><pre class="code" id="quineCode"></pre>' +
      '<div class="code-label">Output</div><pre class="code out" id="quineOut"><span class="muted">Press Run</span></pre>'
    document.getElementById('quineCode').textContent = QUINE_CODE
    document.getElementById('runQuine').addEventListener('click', () => this.run())
    drawNeumann()
    this.map = weightMap(document.getElementById('ch1map'), {
      scale: 3.2,
      hover: c => {
        const p = weightPlace(c)
        return cardRows('Weight ' + c.toLocaleString(), [
          ['matrix', p.layer], ['row, column', p.row + ', ' + p.col], ['value', fmt(this.net.theta[c], 4)]
        ])
      }
    })
  },

  step(n) {
    showScene(this.stage, ['quine', 'neumann', 'weights'][n - 1])
    if (n === 3) {
      if (!this.net) this.net = paperQuine()
      this.map.draw(this.net.theta, 0.1)
    }
  },

  run() {
    let printed = ''
    new Function('print', QUINE_CODE)(s => { printed += s })
    const out = document.getElementById('quineOut')
    const statusBox = document.getElementById('quineStatus')
    statusBox.innerHTML = ''
    out.textContent = ''
    let shown = 0
    const timer = setInterval(() => {
      shown = Math.min(printed.length, shown + 3)
      out.textContent = printed.slice(0, shown)
      if (shown >= printed.length) {
        clearInterval(timer)
        const same = printed === QUINE_CODE
        statusBox.innerHTML = status(same, same ? 'The output is exactly the program, all ' +
          printed.length + ' characters.' : 'The output is different from the program.')
      }
    }, 16)
  }
})

// von Neumann's idea as a simple drawing: a machine with a description builds a copy of itself
function drawNeumann() {
  const svg = d3.select('#neumann')
  const ink = '#1d1d1f'
  const soft = '#86868b'
  function machine(x, y, cls) {
    const g = svg.append('g').attr('class', cls).attr('transform', 'translate(' + x + ',' + y + ')')
    g.append('rect').attr('width', 250).attr('height', 210).attr('rx', 22).attr('fill', '#f5f5f7')
    g.append('rect').attr('x', 20).attr('y', 22).attr('width', 210).attr('height', 52).attr('rx', 12)
      .attr('fill', '#fff').attr('stroke', '#d2d2d7')
    g.append('text').attr('x', 125).attr('y', 54).attr('text-anchor', 'middle').attr('class', 'nm-label').text('Builder')
    g.append('rect').attr('x', 20).attr('y', 84).attr('width', 210).attr('height', 52).attr('rx', 12)
      .attr('fill', '#fff').attr('stroke', '#d2d2d7')
    g.append('text').attr('x', 125).attr('y', 116).attr('text-anchor', 'middle').attr('class', 'nm-label').text('Copier')
    const tape = g.append('g').attr('transform', 'translate(20,150)')
    tape.append('rect').attr('width', 210).attr('height', 40).attr('rx', 8).attr('fill', ink)
    for (let i = 0; i < 14; i++) {
      tape.append('rect').attr('x', 10 + i * 14).attr('y', 12).attr('width', 8).attr('height', 16).attr('rx', 2)
        .attr('fill', i % 3 === 0 ? '#86868b' : '#f5f5f7')
    }
    g.append('text').attr('x', 125).attr('y', 232).attr('text-anchor', 'middle').attr('class', 'nm-small')
      .text('description of the machine')
    return g
  }
  svg.append('style').text('.nm-label{font:600 17px Geist,sans-serif;fill:' + ink + '}' +
    '.nm-small{font:500 13px Geist,sans-serif;fill:' + soft + '}' +
    '.nm-step{font:500 14px Geist,sans-serif;fill:' + ink + '}' +
    '.copy{animation:nmIn 2.4s var(--ease) infinite alternate}' +
    '@keyframes nmIn{0%,25%{opacity:.08}70%,100%{opacity:1}}')
  machine(10, 70, 'orig')
  machine(500, 70, 'copy')
  const arrow = svg.append('g')
  arrow.append('path').attr('d', 'M 285 140 C 360 110, 420 110, 480 140').attr('fill', 'none')
    .attr('stroke', ink).attr('stroke-width', 1.5)
  arrow.append('path').attr('d', 'M 472 132 L 482 141 L 470 146').attr('fill', 'none').attr('stroke', ink).attr('stroke-width', 1.5)
  arrow.append('text').attr('x', 383).attr('y', 98).attr('text-anchor', 'middle').attr('class', 'nm-step').text('1. build from the description')
  arrow.append('path').attr('d', 'M 285 240 C 360 270, 420 270, 480 240').attr('fill', 'none')
    .attr('stroke', ink).attr('stroke-width', 1.5).attr('stroke-dasharray', '4 4')
  arrow.append('path').attr('d', 'M 471 250 L 482 240 L 469 236').attr('fill', 'none').attr('stroke', ink).attr('stroke-width', 1.5)
  arrow.append('text').attr('x', 383).attr('y', 300).attr('text-anchor', 'middle').attr('class', 'nm-step').text('2. copy the description itself')
  svg.append('text').attr('x', 135).attr('y', 40).attr('text-anchor', 'middle').attr('class', 'nm-small').text('the machine')
  svg.append('text').attr('x', 625).attr('y', 40).attr('text-anchor', 'middle').attr('class', 'nm-small').text('its copy')
}
