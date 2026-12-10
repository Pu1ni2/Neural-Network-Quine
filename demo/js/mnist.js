// Network B (784 -> 25 -> 10, ReLU, with biases) and the MNIST test digits, in the browser.
// Same as SmallMLP in replicate-other/experiment.py.

let mnistData = null

async function gunzipBase64(text) {
  const bin = atob(text)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

// the 10,000 test digits: 28 x 28 pixels each (0 to 255), and their labels
async function loadMnist() {
  if (mnistData) return mnistData
  const images = await gunzipBase64(MNIST.images)
  const labels = await gunzipBase64(MNIST.labels)
  mnistData = { images: images.subarray(16), labels: labels.subarray(8), count: 10000 }
  return mnistData
}

// B's 19,885 numbers in PyTorch's order: fc1.weight, fc1.bias, fc2.weight, fc2.bias
function unpackB(v) {
  return {
    w1: v.subarray(0, 19600), b1: v.subarray(19600, 19625),
    w2: v.subarray(19625, 19875), b2: v.subarray(19875, 19885)
  }
}

// B's 10 outputs for one image. pixels[offset + k] * scale is pixel k (0 to 1)
function bForward(b, pixels, offset, scale, out) {
  const hidden = new Float64Array(25)
  for (let i = 0; i < 25; i++) {
    let s = b.b1[i]
    const row = i * 784
    for (let k = 0; k < 784; k++) s += b.w1[row + k] * pixels[offset + k] * scale
    hidden[i] = s > 0 ? s : 0
  }
  out = out || new Float64Array(10)
  for (let j = 0; j < 10; j++) {
    let s = b.b2[j]
    for (let i = 0; i < 25; i++) s += b.w2[j * 25 + i] * hidden[i]
    out[j] = s
  }
  return out
}

function bLogits(vector, images, index) {
  return Array.from(bForward(unpackB(vector), images, index * 784, 1 / 255))
}

function argmax(a) {
  let best = 0
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i
  return best
}

function softmax(a) {
  const m = Math.max(...a)
  const e = Array.from(a, v => Math.exp(v - m))
  const s = e.reduce((x, y) => x + y, 0)
  return e.map(v => v / s)
}

// test B on all 10,000 digits, a slice per frame. onProgress(done, correct) after every slice
function testB(vector, onProgress) {
  return loadMnist().then(data => new Promise(resolve => {
    const b = unpackB(vector)
    const out = new Float64Array(10)
    let i = 0
    let correct = 0
    function slice() {
      const end = performance.now() + 12
      while (i < data.count && performance.now() < end) {
        bForward(b, data.images, i * 784, 1 / 255, out)
        if (argmax(out) === data.labels[i]) correct += 1
        i += 1
      }
      if (onProgress) onProgress(i, correct)
      if (i < data.count) requestAnimationFrame(slice)
      else resolve(correct / data.count)
    }
    slice()
  }))
}

// a drawing pad that turns a drawing into a 28 x 28 MNIST-style digit:
// fit the ink into 20 x 20, then put its center of mass in the middle, like the MNIST makers did
function drawPad(container, onChange) {
  const size = 280
  // on sharp screens the canvas gets more pixels, so the ink is not blurry
  const sharp = window.devicePixelRatio || 1
  const pad = el('div', 'pad')
  const canvas = el('canvas')
  canvas.width = Math.round(size * sharp)
  canvas.height = Math.round(size * sharp)
  pad.appendChild(canvas)
  pad.appendChild(el('div', 'pad-hint', 'Draw a digit here'))
  container.appendChild(pad)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  ctx.scale(canvas.width / size, canvas.height / size)
  ctx.lineWidth = 22
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.strokeStyle = '#1d1d1f'
  let drawing = false
  let last = null
  const small = document.createElement('canvas')
  small.width = 28
  small.height = 28
  const sctx = small.getContext('2d')

  function pos(e) {
    const r = canvas.getBoundingClientRect()
    return [(e.clientX - r.left) / r.width * size, (e.clientY - r.top) / r.height * size]
  }
  canvas.addEventListener('pointerdown', e => {
    drawing = true
    last = pos(e)
    canvas.setPointerCapture(e.pointerId)
    pad.classList.add('used')
    ctx.beginPath()
    ctx.arc(last[0], last[1], ctx.lineWidth / 2, 0, Math.PI * 2)
    ctx.fillStyle = '#1d1d1f'
    ctx.fill()
  })
  canvas.addEventListener('pointermove', e => {
    if (!drawing) return
    const p = pos(e)
    ctx.beginPath()
    ctx.moveTo(last[0], last[1])
    ctx.lineTo(p[0], p[1])
    ctx.stroke()
    last = p
    changed()
  })
  canvas.addEventListener('pointerup', () => {
    drawing = false
    changed()
  })

  function digit() {
    const w = canvas.width
    const img = ctx.getImageData(0, 0, w, w).data
    let x0 = w
    let y0 = w
    let x1 = -1
    let y1 = -1
    let mass = 0
    let mx = 0
    let my = 0
    for (let y = 0; y < w; y++) {
      for (let x = 0; x < w; x++) {
        const a = img[(y * w + x) * 4 + 3]
        if (a > 20) {
          x0 = Math.min(x0, x)
          x1 = Math.max(x1, x)
          y0 = Math.min(y0, y)
          y1 = Math.max(y1, y)
        }
        mass += a
        mx += a * x
        my += a * y
      }
    }
    const pixels = new Float32Array(784)
    if (x1 < 0) return pixels
    const scale = 20 / Math.max(x1 - x0 + 1, y1 - y0 + 1)
    const cx = mx / mass
    const cy = my / mass
    sctx.clearRect(0, 0, 28, 28)
    sctx.imageSmoothingEnabled = true
    sctx.imageSmoothingQuality = 'high'
    sctx.setTransform(scale, 0, 0, scale, 14 - cx * scale, 14 - cy * scale)
    sctx.drawImage(canvas, 0, 0)
    sctx.setTransform(1, 0, 0, 1, 0, 0)
    const s = sctx.getImageData(0, 0, 28, 28).data
    for (let k = 0; k < 784; k++) pixels[k] = s[k * 4 + 3] / 255
    return pixels
  }

  function changed() {
    if (onChange) onChange(digit())
  }

  return {
    clear() {
      ctx.clearRect(0, 0, size, size)
      pad.classList.remove('used')
      changed()
    },
    // put a real test digit on the pad (white ink becomes dark ink)
    show(pixels) {
      ctx.clearRect(0, 0, size, size)
      const tmp = document.createElement('canvas')
      tmp.width = 28
      tmp.height = 28
      const t = tmp.getContext('2d')
      const data = t.createImageData(28, 28)
      for (let k = 0; k < 784; k++) {
        data.data[k * 4] = 29
        data.data[k * 4 + 1] = 29
        data.data[k * 4 + 2] = 31
        data.data[k * 4 + 3] = pixels[k] * 255
      }
      t.putImageData(data, 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(tmp, 0, 0, size, size)
      pad.classList.add('used')
      changed()
    },
    digit
  }
}
