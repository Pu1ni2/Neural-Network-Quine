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
    showScene(this.stage, ['quine', 'weights'][n - 1])
    if (n === 2) {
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
