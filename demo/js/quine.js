// The paper's quine in plain JavaScript, so it can train live in the browser.
// Same math as vanilla/quine.py and vanilla/train.py.

const SELU_L = 1.0507009873554805
const SELU_A = 1.6732632423543772

function selu(x) {
  return x > 0 ? SELU_L * x : SELU_L * SELU_A * (Math.exp(x) - 1)
}

function seluGrad(x) {
  return x > 0 ? SELU_L : SELU_L * SELU_A * Math.exp(x)
}

// ---------- PyTorch's CPU random numbers ----------
// torch.manual_seed(s) uses a mersenne twister. Copying it (and the way torch turns its
// numbers into normals, uniforms and shuffles) gives the browser the same starting weights,
// the same random projection and the same minibatch order as our PyTorch runs.

function makeTorchRandom(seed) {
  const mt = new Uint32Array(624)
  let index = 624
  mt[0] = seed >>> 0
  for (let i = 1; i < 624; i++) {
    const prev = mt[i - 1] ^ (mt[i - 1] >>> 30)
    mt[i] = (Math.imul(1812433253, prev) + i) >>> 0
  }

  function twist() {
    for (let i = 0; i < 624; i++) {
      const y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff)
      let v = mt[(i + 397) % 624] ^ (y >>> 1)
      if (y & 1) v ^= 0x9908b0df
      mt[i] = v
    }
    index = 0
  }

  function next32() {
    if (index >= 624) twist()
    let y = mt[index++]
    y ^= y >>> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >>> 18
    return y >>> 0
  }

  // a float in [0, 1) from 24 random bits, like torch's uniform for float32
  function uniform01() {
    return (next32() & 0xffffff) / 16777216
  }

  function boxMuller16(d, start, mean, std) {
    for (let j = 0; j < 8; j++) {
      const u1 = Math.fround(1 - d[start + j])
      const u2 = d[start + j + 8]
      const radius = Math.fround(Math.sqrt(Math.fround(-2 * Math.fround(Math.log(u1)))))
      const angle = Math.fround(2 * Math.PI * u2)
      d[start + j] = Math.fround(Math.fround(radius * Math.fround(Math.cos(angle))) * std + mean)
      d[start + j + 8] = Math.fround(Math.fround(radius * Math.fround(Math.sin(angle))) * std + mean)
    }
  }

  // tensor.normal_(mean, std), for tensors with 16 or more numbers
  function normalFill(out, mean, std) {
    mean = Math.fround(mean)
    std = Math.fround(std)
    const size = out.length
    for (let i = 0; i < size; i++) out[i] = uniform01()
    for (let i = 0; i + 16 <= size; i += 16) boxMuller16(out, i, mean, std)
    if (size % 16 !== 0) {
      const start = size - 16
      for (let i = 0; i < 16; i++) out[start + i] = uniform01()
      boxMuller16(out, start, mean, std)
    }
    return out
  }

  // tensor.uniform_(from, to)
  function uniformFill(out, from, to) {
    from = Math.fround(from)
    const width = Math.fround(Math.fround(to) - from)
    for (let i = 0; i < out.length; i++) out[i] = Math.fround(Math.fround(uniform01() * width) + from)
    return out
  }

  // torch.randperm(n)
  function randperm(out) {
    const n = out.length
    for (let i = 0; i < n; i++) out[i] = i
    for (let i = 0; i < n - 1; i++) {
      const z = next32() % (n - i)
      const tmp = out[i]
      out[i] = out[z + i]
      out[z + i] = tmp
    }
    return out
  }

  return { next32, uniform01, normalFill, uniformFill, randperm }
}

// simple seeded random numbers for things that are not in the PyTorch runs (damage, noise)
function makeRandom(seed) {
  let s = seed >>> 0
  function next() {
    s = (s + 0x6D2B79F5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  function normal() {
    const r = Math.sqrt(-2 * Math.log(1 - next()))
    return r * Math.cos(2 * Math.PI * next())
  }
  return { next, normal }
}

// ---------- the paper's network: one-hot -> fixed P -> SELU -> W1 -> SELU -> W2 -> SELU -> W3 ----------

// same as torch.manual_seed(seed); VanillaQuine(init=init, proj_std=projStd)
function makeQuine(opts) {
  opts = opts || {}
  const h = 100
  const n = 2 * h * h + h
  const init = opts.init || 'he_uniform'
  const projStd = opts.projStd || 0.1
  const torch = makeTorchRandom(opts.seed || 0)
  const proj = torch.normalFill(new Float32Array(n * h), 0, 1)
  const std32 = Math.fround(projStd)
  for (let i = 0; i < proj.length; i++) proj[i] = Math.fround(proj[i] * std32)
  const theta = new Float32Array(n)
  initWeights(theta, h, init, torch)
  return { h, n, proj, theta, torch, init, projStd, start: theta.slice() }
}

// every network on the page shares one P (8 MB). paperQuine gives a new network that starts
// exactly like torch.manual_seed(0); VanillaQuine(init=init) and then trains like it too
let baseQuine = null

function paperQuine(init) {
  if (!baseQuine) baseQuine = makeQuine()
  init = init || 'he_uniform'
  const torch = makeTorchRandom(0)
  for (let i = 0; i < baseQuine.proj.length; i++) torch.next32()
  const theta = new Float32Array(baseQuine.n)
  initWeights(theta, 100, init, torch)
  return { h: 100, n: baseQuine.n, proj: baseQuine.proj, theta, torch, init, projStd: 0.1, start: theta.slice() }
}

// same as VanillaQuine.reset: W1, W2 and W3 are filled one after the other
function initWeights(theta, h, init, torch) {
  const parts = [theta.subarray(0, h * h), theta.subarray(h * h, 2 * h * h), theta.subarray(2 * h * h)]
  for (let p = 0; p < 3; p++) {
    const w = parts[p]
    if (init === 'he_uniform') {
      torch.uniformFill(w, -1 / Math.sqrt(h), 1 / Math.sqrt(h))
    } else if (init === 'lecun') {
      torch.normalFill(w, 0, 1 / Math.sqrt(h))
    } else {
      const gain = p === 2 ? 1 : Math.SQRT2
      torch.normalFill(w, 0, gain / Math.sqrt(h))
    }
  }
}

// which matrix a weight index belongs to, and its row / column there
function weightPlace(c) {
  if (c < 10000) return { layer: 'W1', row: Math.floor(c / 100), col: c % 100 }
  if (c < 20000) return { layer: 'W2', row: Math.floor((c - 10000) / 100), col: (c - 10000) % 100 }
  return { layer: 'W3', row: 0, col: c - 20000 }
}

function makeCache(h) {
  return {
    a0: new Float64Array(h), z1: new Float64Array(h), a1: new Float64Array(h),
    z2: new Float64Array(h), a2: new Float64Array(h), d1: new Float64Array(h), d2: new Float64Array(h)
  }
}

// predict weight c using the weights in theta (keeps every layer in cache for drawing and backprop)
function forward(q, theta, c, cache) {
  const h = q.h
  const p = q.proj
  for (let i = 0; i < h; i++) cache.a0[i] = selu(p[c * h + i])
  for (let i = 0; i < h; i++) {
    let s = 0
    const row = i * h
    for (let j = 0; j < h; j++) s += theta[row + j] * cache.a0[j]
    cache.z1[i] = s
    cache.a1[i] = selu(s)
  }
  const off2 = h * h
  for (let i = 0; i < h; i++) {
    let s = 0
    const row = off2 + i * h
    for (let j = 0; j < h; j++) s += theta[row + j] * cache.a1[j]
    cache.z2[i] = s
    cache.a2[i] = selu(s)
  }
  const off3 = 2 * h * h
  let out = 0
  for (let i = 0; i < h; i++) out += theta[off3 + i] * cache.a2[i]
  return out
}

// add d(loss)/d(theta) for one example to grad, given g = d(loss)/d(output)
function backward(q, theta, cache, g, grad) {
  const h = q.h
  const off2 = h * h
  const off3 = 2 * h * h
  for (let i = 0; i < h; i++) {
    grad[off3 + i] += g * cache.a2[i]
    cache.d2[i] = g * theta[off3 + i] * seluGrad(cache.z2[i])
  }
  cache.d1.fill(0)
  for (let i = 0; i < h; i++) {
    const d = cache.d2[i]
    const row = off2 + i * h
    for (let j = 0; j < h; j++) {
      grad[row + j] += d * cache.a1[j]
      cache.d1[j] += theta[row + j] * d
    }
  }
  for (let i = 0; i < h; i++) {
    const d = cache.d1[i] * seluGrad(cache.z1[i])
    const row = i * h
    for (let j = 0; j < h; j++) grad[row + j] += d * cache.a0[j]
  }
}

function predictAll(q, theta) {
  theta = theta || q.theta
  const out = new Float32Array(q.n)
  const cache = makeCache(q.h)
  for (let c = 0; c < q.n; c++) out[c] = forward(q, theta, c, cache)
  return out
}

// ---------- optimizers, with PyTorch's default settings and formulas ----------

const DEFAULT_LR = { sgd: 0.01, momentum: 0.01, adam: 0.001, adagrad: 0.01, adamax: 0.002, rmsprop: 0.01 }

function makeOptimizer(name, n, lr) {
  return { name, lr: lr || DEFAULT_LR[name], t: 0, m: new Float32Array(n), v: new Float32Array(n) }
}

function optimizerStep(o, theta, grad) {
  o.t += 1
  const lr = o.lr
  const m = o.m
  const v = o.v
  const n = theta.length
  if (o.name === 'sgd') {
    for (let k = 0; k < n; k++) theta[k] -= lr * grad[k]
  } else if (o.name === 'momentum') {
    for (let k = 0; k < n; k++) {
      m[k] = o.t === 1 ? grad[k] : 0.9 * m[k] + grad[k]
      theta[k] -= lr * m[k]
    }
  } else if (o.name === 'adam') {
    const step = lr / (1 - Math.pow(0.9, o.t))
    const c2 = Math.sqrt(1 - Math.pow(0.999, o.t))
    for (let k = 0; k < n; k++) {
      const g = grad[k]
      m[k] += (g - m[k]) * 0.1
      v[k] = 0.999 * v[k] + 0.001 * g * g
      theta[k] -= step * m[k] / (Math.sqrt(v[k]) / c2 + 1e-8)
    }
  } else if (o.name === 'adamax') {
    const step = lr / (1 - Math.pow(0.9, o.t))
    for (let k = 0; k < n; k++) {
      const g = grad[k]
      m[k] += (g - m[k]) * 0.1
      v[k] = Math.max(0.999 * v[k], Math.abs(g) + 1e-8)
      theta[k] -= step * m[k] / v[k]
    }
  } else if (o.name === 'adagrad') {
    for (let k = 0; k < n; k++) {
      v[k] += grad[k] * grad[k]
      theta[k] -= lr * grad[k] / (Math.sqrt(v[k]) + 1e-10)
    }
  } else if (o.name === 'rmsprop') {
    for (let k = 0; k < n; k++) {
      v[k] = 0.99 * v[k] + 0.01 * grad[k] * grad[k]
      theta[k] -= lr * grad[k] / (Math.sqrt(v[k]) + 1e-8)
    }
  }
}

// ---------- training: the paper's loss, sum of (f(c) - theta_c)^2, target frozen each epoch ----------

function makeTrainer(q, optName, opts) {
  opts = opts || {}
  const batch = 10
  const caches = []
  for (let b = 0; b < batch; b++) caches.push(makeCache(q.h))
  return {
    q, batch, caches, beta: opts.beta || 0, sigma: opts.sigma || 3e-5,
    opt: makeOptimizer(optName || 'adamax', q.n, opts.lr),
    grad: new Float32Array(q.n),
    order: new Int32Array(q.n),
    target: new Float32Array(q.n),
    noise: null, cand: null,
    pos: q.n, epoch: 0, kept: 0, tried: 0,
    preds: new Float64Array(batch), dpred: new Float64Array(batch)
  }
}

// freeze a copy of the weights and shuffle, like the start of opt_epoch
function startEpoch(tr) {
  const q = tr.q
  tr.target.set(q.theta)
  q.torch.randperm(tr.order)
  tr.pos = 0
  if (tr.beta) {
    tr.targetMean = mean(tr.target)
    tr.targetStd = std(tr.target)
  }
}

// KL between the minibatch predictions and all target weights, as gaussian_kl in train.py.
// writes d(KL)/d(prediction) into out
function klAndGrad(preds, count, muT, stdT, out) {
  let mu = 0
  for (let i = 0; i < count; i++) mu += preds[i]
  mu /= count
  let ss = 0
  for (let i = 0; i < count; i++) ss += (preds[i] - mu) * (preds[i] - mu)
  const s = Math.sqrt(ss / (count - 1))
  const sf = s + 1e-8
  const kl = Math.log(stdT / sf) + (sf * sf + (mu - muT) * (mu - muT)) / (2 * stdT * stdT) - 0.5
  const dS = -1 / sf + sf / (stdT * stdT)
  const dMu = (mu - muT) / (stdT * stdT)
  for (let i = 0; i < count; i++) {
    const dsdp = s > 0 ? (preds[i] - mu) / ((count - 1) * s) : 0
    out[i] = dS * dsdp + dMu / count
  }
  return kl
}

// one minibatch of gradient training. returns true when an epoch has finished
function trainStep(tr) {
  const q = tr.q
  if (tr.pos >= q.n) startEpoch(tr)
  const count = Math.min(tr.batch, q.n - tr.pos)
  for (let b = 0; b < count; b++) {
    const c = tr.order[tr.pos + b]
    tr.preds[b] = forward(q, q.theta, c, tr.caches[b])
  }
  if (tr.beta) klAndGrad(tr.preds, count, tr.targetMean, tr.targetStd, tr.dpred)
  tr.grad.fill(0)
  for (let b = 0; b < count; b++) {
    const c = tr.order[tr.pos + b]
    let g = 2 * (tr.preds[b] - tr.target[c])
    if (tr.beta) g += tr.beta * tr.dpred[b]
    backward(q, q.theta, tr.caches[b], g, tr.grad)
  }
  optimizerStep(tr.opt, q.theta, tr.grad)
  tr.pos += count
  if (tr.pos >= q.n) {
    tr.epoch += 1
    return true
  }
  return false
}

// one minibatch of hill-climbing: nudge every weight, keep the nudge if this minibatch got better
function hillStep(tr) {
  const q = tr.q
  if (tr.pos >= q.n) startEpoch(tr)
  if (!tr.cand) {
    tr.cand = new Float32Array(q.n)
    tr.noise = new Float32Array(q.n)
  }
  q.torch.normalFill(tr.noise, 0, 1)
  for (let k = 0; k < q.n; k++) tr.cand[k] = q.theta[k] + tr.sigma * tr.noise[k]
  const count = Math.min(tr.batch, q.n - tr.pos)
  let old = 0
  let fresh = 0
  for (let b = 0; b < count; b++) {
    const c = tr.order[tr.pos + b]
    const d1 = forward(q, q.theta, c, tr.caches[0]) - tr.target[c]
    const d2 = forward(q, tr.cand, c, tr.caches[0]) - tr.target[c]
    old += d1 * d1
    fresh += d2 * d2
  }
  tr.tried += 1
  if (fresh < old) {
    q.theta.set(tr.cand)
    tr.kept += 1
  }
  tr.pos += count
  if (tr.pos >= q.n) {
    tr.epoch += 1
    return true
  }
  return false
}

// run steps for at most ms milliseconds, so the page stays smooth. stops early at the end of an epoch
function runFor(ms, stepFn) {
  const end = performance.now() + ms
  while (performance.now() < end) {
    if (stepFn()) return true
  }
  return false
}

// replace every weight with the network's own prediction of it
function regenerate(q) {
  q.theta.set(predictAll(q))
}

// ---------- the numbers we report, same as VanillaQuine.metrics() ----------

function mean(a) {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i]
  return s / a.length
}

function std(a) {
  const m = mean(a)
  let s = 0
  for (let i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m)
  return Math.sqrt(s / (a.length - 1))
}

function meanAbs(a) {
  let s = 0
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i])
  return s / a.length
}

function corr(a, b) {
  const ma = mean(a)
  const mb = mean(b)
  let sab = 0
  let saa = 0
  let sbb = 0
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb)
    saa += (a[i] - ma) * (a[i] - ma)
    sbb += (b[i] - mb) * (b[i] - mb)
  }
  return sab / Math.sqrt(saa * sbb)
}

function metrics(theta, pred) {
  const n = theta.length
  let loss = 0
  let zero = 0
  let absDiff = 0
  for (let i = 0; i < n; i++) {
    const d = pred[i] - theta[i]
    loss += d * d
    zero += theta[i] * theta[i]
    absDiff += Math.abs(d)
  }
  return {
    loss, rel_loss: loss / zero, corr: corr(pred, theta),
    quotient: -Math.log(loss / n), quotient_zero: -Math.log(zero / n),
    rms_margin: Math.sqrt(loss / n), margin: absDiff / n, mean_abs_w: meanAbs(theta),
    pred_std: std(pred), w_std: std(theta), zero_loss: zero
  }
}

// ---------- the one-layer quine from vanilla-experiments: f = S w with S = SELU(alpha P) ----------

// same as torch.manual_seed(0); VanillaQuine(layers=1, proj_dim=n): P is n x n, w starts he_uniform
function makeLinearQuine(n, alpha) {
  const torch = makeTorchRandom(0)
  const raw = torch.normalFill(new Float32Array(n * n), 0, 1)
  // exact_quine_alpha gets proj / 0.1, so round the same way here
  const tenth = Math.fround(0.1)
  const P = new Float64Array(n * n)
  for (let i = 0; i < P.length; i++) P[i] = Math.fround(Math.fround(raw[i] * tenth) / tenth)
  const w = torch.uniformFill(new Float32Array(n), -1 / Math.sqrt(n), 1 / Math.sqrt(n))
  const lq = { n, raw, P, w, torch, start: w.slice(), S: new Float64Array(n * n), alpha: 0 }
  setAlpha(lq, alpha || 0.1)
  return lq
}

function setAlpha(lq, alpha) {
  lq.alpha = alpha
  const a32 = Math.fround(alpha)
  for (let i = 0; i < lq.S.length; i++) lq.S[i] = selu(Math.fround(lq.raw[i] * a32))
}

function linearPredict(lq, w, c) {
  let s = 0
  const row = c * lq.n
  for (let j = 0; j < lq.n; j++) s += lq.S[row + j] * w[j]
  return s
}

// sign of det(A) for an n x n matrix (LU with partial pivoting, A is changed)
function detSign(A, n) {
  let sign = 1
  for (let k = 0; k < n; k++) {
    let best = k
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > Math.abs(A[best * n + k])) best = i
    if (A[best * n + k] === 0) return 0
    if (best !== k) {
      for (let j = 0; j < n; j++) {
        const t = A[k * n + j]
        A[k * n + j] = A[best * n + j]
        A[best * n + j] = t
      }
      sign = -sign
    }
    const pivot = A[k * n + k]
    if (pivot < 0) sign = -sign
    for (let i = k + 1; i < n; i++) {
      const f = A[i * n + k] / pivot
      if (f === 0) continue
      for (let j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j]
    }
  }
  return sign
}

// log10 of |det(S - I)| and its sign, for the plot in chapter 8
function detLogAt(P, n, alpha) {
  const A = new Float64Array(n * n)
  for (let i = 0; i < n * n; i++) A[i] = selu(alpha * P[i])
  for (let i = 0; i < n; i++) A[i * n + i] -= 1
  let sign = 1
  let log = 0
  for (let k = 0; k < n; k++) {
    let best = k
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > Math.abs(A[best * n + k])) best = i
    if (best !== k) {
      for (let j = 0; j < n; j++) {
        const t = A[k * n + j]
        A[k * n + j] = A[best * n + j]
        A[best * n + j] = t
      }
      sign = -sign
    }
    const pivot = A[k * n + k]
    if (pivot === 0) return { sign: 0, log: -Infinity }
    if (pivot < 0) sign = -sign
    log += Math.log10(Math.abs(pivot))
    for (let i = k + 1; i < n; i++) {
      const f = A[i * n + k] / pivot
      for (let j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j]
    }
  }
  return { sign, log }
}

function signAt(P, n, alpha) {
  const A = new Float64Array(n * n)
  for (let i = 0; i < n * n; i++) A[i] = selu(alpha * P[i])
  for (let i = 0; i < n; i++) A[i * n + i] -= 1
  return detSign(A, n)
}

// smallest alpha in [0.01, 2] where S - I is singular, like exact_quine_alpha.
// onStep (optional) hears about every alpha that was tried, for the animation
function exactAlpha(P, n, onStep) {
  const grid = []
  for (let k = 0; k < 400; k++) grid.push(0.01 + (2 - 0.01) * k / 399)
  let prevS = signAt(P, n, grid[0])
  for (let k = 1; k < grid.length; k++) {
    const s = signAt(P, n, grid[k])
    if (onStep) onStep('scan', grid[k], s)
    if (s !== prevS) {
      let lo = grid[k - 1]
      let hi = grid[k]
      while (hi - lo > 1e-12) {
        const mid = (lo + hi) / 2
        if (signAt(P, n, mid) === prevS) lo = mid
        else hi = mid
        if (onStep) onStep('bisect', lo, hi)
      }
      return (lo + hi) / 2
    }
    prevS = s
  }
  return null
}

// solve A x = b (Gaussian elimination with partial pivoting). A and b are changed, b becomes x
function solve(A, b, n) {
  for (let k = 0; k < n; k++) {
    let best = k
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > Math.abs(A[best * n + k])) best = i
    if (best !== k) {
      for (let j = 0; j < n; j++) {
        const t = A[k * n + j]
        A[k * n + j] = A[best * n + j]
        A[best * n + j] = t
      }
      const t = b[k]
      b[k] = b[best]
      b[best] = t
    }
    for (let i = k + 1; i < n; i++) {
      const f = A[i * n + k] / A[k * n + k]
      if (f === 0) continue
      for (let j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j]
      b[i] -= f * b[k]
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    let s = b[k]
    for (let j = k + 1; j < n; j++) s -= A[k * n + j] * b[j]
    b[k] = s / A[k * n + k]
  }
  return b
}

// the exact quine at the current alpha: v with S v = v, scaled to be closest to w.
// sets v[0] = 1 and solves the first n - 1 equations of (S - I) v = 0
function exactQuine(lq, w) {
  const n = lq.n
  const m = n - 1
  const A = new Float64Array(m * m)
  const b = new Float64Array(m)
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) A[i * m + j] = lq.S[i * n + j + 1] - (i === j + 1 ? 1 : 0)
    b[i] = -(lq.S[i * n] - (i === 0 ? 1 : 0))
  }
  solve(A, b, m)
  const v = new Float64Array(n)
  v[0] = 1
  for (let j = 1; j < n; j++) v[j] = b[j - 1]
  let vw = 0
  let vv = 0
  for (let j = 0; j < n; j++) {
    vw += v[j] * w[j]
    vv += v[j] * v[j]
  }
  for (let j = 0; j < n; j++) v[j] *= vw / vv
  return v
}

// minibatch training of the one-layer quine, like opt_epoch in vanilla-experiments/train.py.
// lossType 'paper' freezes the target each epoch, 'relative' is ||f - w||^2 / ||w||^2
// with the gradient going through w too
function makeLinearTrainer(lq, lossType) {
  return {
    lq, lossType, opt: makeOptimizer('adamax', lq.n), grad: new Float32Array(lq.n),
    order: new Int32Array(lq.n), target: new Float32Array(lq.n), pos: lq.n, epoch: 0, steps: 0, batch: 10
  }
}

// loss and gradient on one minibatch (a list of weight indices). grad is overwritten
function linearLossGrad(lq, w, batch, lossType, target, grad) {
  const n = lq.n
  grad.fill(0)
  let loss = 0
  if (lossType === 'paper') {
    for (const c of batch) {
      const r = linearPredict(lq, w, c) - target[c]
      loss += r * r
      for (let j = 0; j < n; j++) grad[j] += 2 * r * lq.S[c * n + j]
    }
    return loss
  }
  let norm = 0
  for (let j = 0; j < n; j++) norm += w[j] * w[j]
  for (const c of batch) {
    const r = linearPredict(lq, w, c) - w[c]
    loss += r * r
    for (let j = 0; j < n; j++) grad[j] += 2 * r * lq.S[c * n + j] / norm
    grad[c] -= 2 * r / norm
  }
  for (let j = 0; j < n; j++) grad[j] -= loss * 2 * w[j] / (norm * norm)
  return loss / norm
}

function linearStep(tr) {
  const lq = tr.lq
  const n = lq.n
  if (tr.pos >= n) {
    tr.target.set(lq.w)
    lq.torch.randperm(tr.order)
    tr.pos = 0
  }
  const count = Math.min(tr.batch, n - tr.pos)
  const batch = tr.order.subarray(tr.pos, tr.pos + count)
  linearLossGrad(lq, lq.w, batch, tr.lossType, tr.target, tr.grad)
  optimizerStep(tr.opt, lq.w, tr.grad)
  tr.pos += count
  tr.steps += 1
  if (tr.pos >= n) {
    tr.epoch += 1
    return true
  }
  return false
}

function linearRelError(lq, w) {
  w = w || lq.w
  let e = 0
  let size = 0
  for (let c = 0; c < lq.n; c++) {
    const d = linearPredict(lq, w, c) - w[c]
    e += d * d
    size += w[c] * w[c]
  }
  return e / size
}
