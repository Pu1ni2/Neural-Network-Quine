// Chapter 7: Armita's auxiliary quine on MNIST and its children (aux-quine-mnist/lineage.py).
// M0 is the trained network. M1 is built only from M0's printout of its own weights, M2 from M1's, and so on.
// data/lineage.js has the image projection, the raw weights of M0 to M5 and PyTorch's accuracies.

const LN_COUNT = 6
const LN_SIZE = 21100
// every layer is rescaled to this size before use, like fixed_norm in lineage.py
const LN_NORMS = [Math.sqrt(100 / 3), Math.sqrt(100 / 3), Math.sqrt(11 / 3)]
const lnHidden1 = new Float64Array(100)
const lnHidden2 = new Float64Array(100)

// one network's three layers (100 x 100, 100 x 100, 11 x 100), each at its fixed size
function lnLayers(w) {
  const parts = [w.subarray(0, 10000), w.subarray(10000, 20000), w.subarray(20000, 21100)]
  return parts.map((part, k) => {
    let sum = 0
    for (let i = 0; i < part.length; i++) sum += part[i] * part[i]
    const scale = LN_NORMS[k] / Math.sqrt(sum)
    return Float64Array.from(part, v => v * scale)
  })
}

// the image's 50 inputs: its pixels times the fixed random projection (784 x 50), then SELU
function lnProject(proj, pixels, offset, scale, out) {
  out.fill(0)
  for (let p = 0; p < 784; p++) {
    const v = pixels[offset + p] * scale
    if (v === 0) continue
    for (let j = 0; j < 50; j++) out[j] += v * proj[p * 50 + j]
  }
  for (let j = 0; j < 50; j++) out[j] = selu(out[j])
  return out
}

// one network's 10 class scores. The other 50 inputs are for a weight's number and stay 0 here,
// so only columns 50 to 99 of the first layer are used
function lnScores(layers, x, out) {
  const [w1, w2, w3] = layers
  for (let i = 0; i < 100; i++) {
    let s = 0
    for (let j = 0; j < 50; j++) s += w1[i * 100 + 50 + j] * x[j]
    lnHidden1[i] = selu(s)
  }
  for (let i = 0; i < 100; i++) {
    let s = 0
    for (let k = 0; k < 100; k++) s += w2[i * 100 + k] * lnHidden1[k]
    lnHidden2[i] = selu(s)
  }
  out = out || new Float64Array(10)
  for (let d = 0; d < 10; d++) {
    let s = 0
    for (let k = 0; k < 100; k++) s += w3[d * 100 + k] * lnHidden2[k]
    out[d] = s / 0.01
  }
  return out
}

function startLineage() {
  const container = document.getElementById('lineageBody')
  const proj = decodeFloats(LINEAGE.proj)
  const all = decodeFloats(LINEAGE.weights)
  const nets = []
  for (let g = 0; g < LN_COUNT; g++) nets.push(lnLayers(all.subarray(g * LN_SIZE, (g + 1) * LN_SIZE)))
  const saved = LINEAGE.accuracy
  const pct = x => (x * 100).toFixed(1) + '%'
  const name = g => 'M<sub>' + g + '</sub>'

  panelHead(container, 'Our own experiment &middot; saved PyTorch run, tested in this page', 'Each generation reads digits worse than the one before.',
    name(0) + ' reads handwritten digits and prints its own 21,100 weights. ' + name(1) + ' is built only from that printout, ' +
    name(2) + ' from ' + name(1) + '\'s, and so on. ' + name(0) + ' was trained with its children in the loss, one more generation every 4 epochs. ' +
    'After ' + LINEAGE.epochs + ' epochs ' + name(0) + ' reads <b>' + pct(saved[0]) + '</b> of the test digits, ' + name(1) + ' <b>' + pct(saved[1]) +
    '</b> and ' + name(5) + ' <b>' + pct(saved[5]) + '</b>.')
  const row = panelRow(container)
  const [w1, w2, w3] = panelWidths(container, [0.26, 0.37, 0.37])

  // ---------- draw a digit ----------
  const b1 = panelBox(row, w1, 'Draw a digit')
  const padSide = el('div', 'pn-pad-side ln-pad')
  b1.appendChild(padSide)
  const pad = drawPad(padSide, pixels => classify(pixels))
  const seenBox = el('div', 'pn-seen')
  const seen = cellCanvas(seenBox, 28, 28, 2)
  seenBox.appendChild(el('span', '', 'what all six see,<br>28 &times; 28'))
  padSide.appendChild(seenBox)
  const padControls = el('div', 'controls')
  padControls.append(button('Clear', 'reset', () => pad.clear(), true), button('Real digit', 'bolt', () => randomDigit(), true))
  padSide.appendChild(padControls)
  b1.appendChild(el('div', 'pn-note ln-how', '<b>How a child is made:</b> give ' + name(0) + ' the number of one of its weights, and it answers with that weight. ' +
    'Its 21,100 answers are the weights of ' + name(1) + '.'))

  // ---------- what each generation says ----------
  const b2 = panelBox(row, w2, liveTag(false) + 'What each generation says')
  const bars = el('div', 'ln-bars')
  b2.appendChild(bars)

  function randomDigit() {
    loadMnist().then(data => {
      const i = Math.floor(Math.random() * data.count)
      const pixels = new Float32Array(784)
      for (let p = 0; p < 784; p++) pixels[p] = data.images[i * 784 + p] / 255
      pad.show(pixels)
    })
  }

  function classify(pixels) {
    seen.draw(Array.from(pixels, x => -x), 1)
    const empty = pixels.every(x => x === 0)
    const x = lnProject(proj, pixels, 0, 1, new Float64Array(50))
    let html = ''
    for (let g = 0; g < LN_COUNT; g++) {
      const p = empty ? new Array(10).fill(0) : softmax(lnScores(nets[g], x))
      const best = empty ? -1 : argmax(p)
      html += '<div class="bars"><div class="bars-title">' + name(g) + (best >= 0 ? ' says <b>' + best + '</b>' : ' <span class="soft">waiting</span>') + '</div>'
      for (let d = 0; d < 10; d++) {
        html += '<div class="bar-row' + (d === best ? ' best' : '') + '"><span>' + d + '</span><div class="bar-track"><div class="bar-fill" style="width:' +
          (p[d] * 100).toFixed(1) + '%"></div></div><span class="bar-num">' + (p[d] * 100).toFixed(0) + '%</span></div>'
      }
      html += '</div>'
    }
    bars.innerHTML = html
  }
  classify(new Float32Array(784))

  // ---------- all six on the 10,000 test digits ----------
  const testTitle = 'M<sub>0</sub> to M<sub>5</sub> on the 10,000 test digits'
  const b3 = panelBox(row, w3, liveTag(false) + testTitle)
  const testView = el('div', 'pn-tests ln-tests')
  b3.appendChild(testView)
  const testRows = []
  for (let g = 0; g < LN_COUNT; g++) {
    const about = g === 0 ? 'the trained network' : 'built from ' + name(g - 1) + '\'s printout'
    const r = el('div', 'test-row', '<div class="test-name">' + name(g) + ' <span class="soft">' + about + '</span></div><div class="test-status"></div>' +
      '<div class="test-track"><div class="test-fill"></div><span class="test-num">not tested yet</span></div>')
    testView.appendChild(r)
    testRows.push(r)
  }
  let later = ''
  for (let g = 6; g < saved.length; g++) later += (g > 6 ? ', ' : '') + name(g) + ' ' + pct(saved[g])
  testView.appendChild(el('div', 'test-note', 'Guessing at random gets 10%. The next children were never in the loss: ' + later + '.'))
  const testBtn = button('Test all six on 10,000 digits', 'play', () => runTests())
  testView.appendChild(testBtn)

  // every digit is projected once, then read by all six networks, a slice of digits per frame
  function runTests() {
    testBtn.disabled = true
    setBoxTitle(b3, liveTag(true) + testTitle)
    for (const r of testRows) {
      r.classList.remove('done', 'short')
      r.querySelector('.test-fill').style.width = '0'
      r.querySelector('.test-num').textContent = 'waiting'
      r.querySelector('.test-num').style.left = ''
    }
    loadMnist().then(data => {
      const x = new Float64Array(50)
      const out = new Float64Array(10)
      const correct = new Array(LN_COUNT).fill(0)
      let i = 0
      const loop = makeLoop(() => {
        const end = performance.now() + 12
        while (i < data.count && performance.now() < end) {
          lnProject(proj, data.images, i * 784, 1 / 255, x)
          for (let g = 0; g < LN_COUNT; g++) {
            if (argmax(lnScores(nets[g], x, out)) === data.labels[i]) correct[g] += 1
          }
          i += 1
        }
        for (let g = 0; g < LN_COUNT; g++) {
          testRows[g].querySelector('.test-fill').style.width = (correct[g] / data.count * 100) + '%'
          testRows[g].querySelector('.test-num').textContent = i.toLocaleString() + ' digits, ' + correct[g].toLocaleString() + ' right'
        }
        if (i < data.count) return
        for (let g = 0; g < LN_COUNT; g++) {
          const acc = correct[g] / data.count
          const r = testRows[g]
          const num = r.querySelector('.test-num')
          num.innerHTML = '<b>' + pct(acc) + '</b> right'
          r.classList.add('done')
          // a short bar has no room for its number, so the number goes just after it
          if (acc < 0.4) {
            r.classList.add('short')
            num.style.left = 'calc(' + (acc * 100) + '% + 10px)'
          }
        }
        testBtn.disabled = false
        setBoxTitle(b3, liveTag(false) + testTitle)
        return false
      })
      loop.start()
    })
  }
}
