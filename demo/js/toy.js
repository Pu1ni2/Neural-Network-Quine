// Small quines for the playground page: the same network as quine.js, but with any address size,
// 0 to 3 hidden layers of any width and a choice of activation.
// one-hot c -> fixed P -> act -> hidden layers (act) -> linear output.
// At the paper's size (address 100, two layers of 100) it gives exactly the numbers of quine.js.
// Needs quine.js first.

// opts (all optional): addr, layers, width, act, init, alpha, seed
function makeToy(opts) {
  opts = opts || {}
  const addr = opts.addr || 4
  const layers = opts.layers === undefined ? 2 : opts.layers
  const width = opts.width || 4
  const sizes = [addr]
  for (let l = 0; l < layers; l++) sizes.push(width)
  sizes.push(1)
  // matrix l takes layer l to layer l + 1 and starts at offs[l] in theta
  const offs = []
  let n = 0
  for (let l = 0; l + 1 < sizes.length; l++) {
    offs.push(n)
    n += sizes[l] * sizes[l + 1]
  }
  const t = {
    addr, layers, width, act: opts.act || 'selu', init: opts.init || 'he_uniform',
    alpha: opts.alpha || 0.1, seed: opts.seed || 0, sizes, n, offs
  }
  // the same order of random numbers as makeQuine: the projection first, then the weights
  t.torch = makeTorchRandom(t.seed)
  t.raw = toyNormalFill(t.torch, new Float32Array(n * addr), 0, 1)
  t.proj = new Float32Array(n * addr)
  setToyAlpha(t, t.alpha)
  t.theta = new Float32Array(n)
  toyInitWeights(t)
  t.start = t.theta.slice()
  return t
}

// the address of weight c is row c of raw times alpha, rounded like makeQuine
function setToyAlpha(t, alpha) {
  t.alpha = alpha
  const a32 = Math.fround(alpha)
  for (let i = 0; i < t.raw.length; i++) t.proj[i] = Math.fround(t.raw[i] * a32)
}

// initWeights for any sizes: matrix by matrix, fan_in = the number of inputs of the matrix
function toyInitWeights(t) {
  const last = t.sizes.length - 2
  for (let l = 0; l <= last; l++) {
    const fanIn = t.sizes[l]
    const w = t.theta.subarray(t.offs[l], t.offs[l] + fanIn * t.sizes[l + 1])
    if (t.init === 'he_uniform') {
      t.torch.uniformFill(w, -1 / Math.sqrt(fanIn), 1 / Math.sqrt(fanIn))
    } else if (t.init === 'lecun') {
      toyNormalFill(t.torch, w, 0, 1 / Math.sqrt(fanIn))
    } else {
      const gain = l === last ? 1 : Math.SQRT2
      toyNormalFill(t.torch, w, 0, gain / Math.sqrt(fanIn))
    }
  }
}

// tensor.normal_(mean, std) for any size. torch.normalFill is torch's way for 16 or more numbers.
// For fewer, torch makes one Box-Muller pair at a time in double precision and keeps the
// second number for its next small normal_ (kept here in torch.spare)
function toyNormalFill(torch, out, mean, std) {
  if (out.length >= 16) return torch.normalFill(out, mean, std)
  for (let i = 0; i < out.length; i++) {
    let x = torch.spare
    if (x === undefined) {
      const u1 = toyUniform53(torch)
      const u2 = toyUniform53(torch)
      const r = Math.sqrt(-2 * Math.log(1 - u2))
      torch.spare = r * Math.sin(2 * Math.PI * u1)
      x = r * Math.cos(2 * Math.PI * u1)
    } else {
      torch.spare = undefined
    }
    out[i] = x * std + mean
  }
  return out
}

// a double in [0, 1) from 53 random bits, like torch's uniform for float64
function toyUniform53(torch) {
  const hi = torch.next32() & 0x1fffff
  const lo = torch.next32()
  return (hi * 4294967296 + lo) / 9007199254740992
}

// weight c is the wire from node `from` of layer `layer` to node `to` of layer `layer` + 1
function weightInfo(t, c) {
  let l = 0
  while (l + 1 < t.offs.length && c >= t.offs[l + 1]) l += 1
  const k = c - t.offs[l]
  return { layer: l, from: k % t.sizes[l], to: Math.floor(k / t.sizes[l]) }
}

function toyAct(act, x) {
  if (act === 'selu') return selu(x)
  if (act === 'relu') return x > 0 ? x : 0
  if (act === 'tanh') return Math.tanh(x)
  return x
}

// the slope of the activation, at z = the value before it
function toyActGrad(act, z) {
  if (act === 'selu') return seluGrad(z)
  if (act === 'relu') return z > 0 ? 1 : 0
  if (act === 'tanh') {
    const y = Math.tanh(z)
    return 1 - y * y
  }
  return 1
}

// room for every layer: z before the activation, a after it, d = d(loss)/dz for backprop
function makeToyBuffers(t) {
  const buf = { z: [], a: [], d: [] }
  for (const size of t.sizes) {
    buf.z.push(new Float64Array(size))
    buf.a.push(new Float64Array(size))
    buf.d.push(new Float64Array(size))
  }
  return buf
}

// predict weight c using the weights in theta (keeps every layer in buf)
function toyForward(t, theta, c, buf) {
  const sizes = t.sizes
  const last = sizes.length - 1
  for (let j = 0; j < t.addr; j++) {
    buf.z[0][j] = t.proj[c * t.addr + j]
    buf.a[0][j] = toyAct(t.act, buf.z[0][j])
  }
  for (let l = 0; l < last; l++) {
    const k = sizes[l]
    const a = buf.a[l]
    const z = buf.z[l + 1]
    const next = buf.a[l + 1]
    for (let i = 0; i < sizes[l + 1]; i++) {
      let s = 0
      const row = t.offs[l] + i * k
      for (let j = 0; j < k; j++) s += theta[row + j] * a[j]
      z[i] = s
      next[i] = l + 1 === last ? s : toyAct(t.act, s)
    }
  }
  return buf.z[last][0]
}

// add d(loss)/d(theta) for one example to grad, given g = d(loss)/d(output).
// the same steps in the same order as backward in quine.js
function toyBackward(t, theta, buf, g, grad) {
  const sizes = t.sizes
  buf.d[sizes.length - 1][0] = g
  for (let l = sizes.length - 2; l >= 0; l--) {
    const k = sizes[l]
    const a = buf.a[l]
    const dOut = buf.d[l + 1]
    const dIn = buf.d[l]
    // the address (layer 0) has no weights before it, so it needs no d
    if (l > 0) dIn.fill(0)
    for (let i = 0; i < sizes[l + 1]; i++) {
      const d = dOut[i]
      const row = t.offs[l] + i * k
      for (let j = 0; j < k; j++) grad[row + j] += d * a[j]
      if (l > 0) {
        for (let j = 0; j < k; j++) dIn[j] += theta[row + j] * d
      }
    }
    if (l > 0) {
      for (let j = 0; j < k; j++) dIn[j] *= toyActGrad(t.act, buf.z[l][j])
    }
  }
}

function toyPredictAll(t, theta) {
  theta = theta || t.theta
  const out = new Float32Array(t.n)
  const buf = makeToyBuffers(t)
  for (let c = 0; c < t.n; c++) out[c] = toyForward(t, theta, c, buf)
  return out
}

function toyMetrics(t, theta) {
  theta = theta || t.theta
  return metrics(theta, toyPredictAll(t, theta))
}

// ---------- training, like makeTrainer / trainStep / hillStep in quine.js ----------

// opts: optimizer, lr, batch, loss ('paper' or 'relative'), beta (KL weight), sigma (hill-climbing step),
// goal (optional: fixed numbers to print instead of its own weights, like copying network B)
function makeToyTrainer(t, opts) {
  opts = opts || {}
  const batch = opts.batch || 10
  const bufs = []
  for (let b = 0; b < batch; b++) bufs.push(makeToyBuffers(t))
  return {
    t, batch, bufs, loss: opts.loss || 'paper', beta: opts.beta || 0, sigma: opts.sigma || 3e-5, goal: opts.goal || null,
    opt: makeOptimizer(opts.optimizer || 'adamax', t.n, opts.lr),
    grad: new Float32Array(t.n),
    order: new Int32Array(t.n),
    target: new Float32Array(t.n),
    noise: null, cand: null,
    pos: t.n, epoch: 0, kept: 0, tried: 0, batchLoss: 0,
    preds: new Float64Array(batch), dpred: new Float64Array(batch)
  }
}

// freeze a copy of the weights and shuffle, like startEpoch
function toyStartEpoch(tr) {
  const t = tr.t
  tr.target.set(tr.goal || t.theta)
  t.torch.randperm(tr.order)
  tr.pos = 0
  // worked out even when beta is 0, so the KL can be turned on in the middle of an epoch
  tr.targetMean = mean(tr.target)
  tr.targetStd = std(tr.target)
}

// more room if the batch size was made bigger after the trainer was made
function toyBatchRoom(tr, count) {
  while (tr.bufs.length < count) tr.bufs.push(makeToyBuffers(tr.t))
  if (tr.preds.length < count) {
    tr.preds = new Float64Array(count)
    tr.dpred = new Float64Array(count)
  }
}

// loss and gradient of the minibatch tr.order[pos .. pos + count - 1], using the weights in theta.
// grad is overwritten. 'paper': sum of (f(c) - target_c)^2, target frozen each epoch.
// 'relative': sum of (f(c) - theta_c)^2 / sum of theta^2, the gradient goes through theta_c and the sum too
function toyLossGrad(tr, theta, count, grad) {
  const t = tr.t
  const relative = tr.loss === 'relative'
  toyBatchRoom(tr, count)
  for (let b = 0; b < count; b++) tr.preds[b] = toyForward(t, theta, tr.order[tr.pos + b], tr.bufs[b])
  // the KL needs a spread, so a minibatch of one weight gets none
  const useKL = tr.beta > 0 && count > 1
  let kl = 0
  if (useKL) kl = klAndGrad(tr.preds, count, tr.targetMean, tr.targetStd, tr.dpred)
  grad.fill(0)
  // norm stays 1 for the paper's loss
  let norm = 1
  if (relative) {
    norm = 0
    for (let j = 0; j < t.n; j++) norm += theta[j] * theta[j]
  }
  let loss = 0
  for (let b = 0; b < count; b++) {
    const c = tr.order[tr.pos + b]
    const r = tr.preds[b] - (relative ? theta[c] : tr.target[c])
    loss += r * r
    let g = 2 * r / norm
    if (useKL) g += tr.beta * tr.dpred[b]
    toyBackward(t, theta, tr.bufs[b], g, grad)
    if (relative) grad[c] -= 2 * r / norm
  }
  if (relative) {
    for (let j = 0; j < t.n; j++) grad[j] -= loss * 2 * theta[j] / (norm * norm)
  }
  return loss / norm + tr.beta * kl
}

// one minibatch of gradient training. returns true when an epoch has finished
function toyTrainStep(tr) {
  const t = tr.t
  if (tr.pos >= t.n) toyStartEpoch(tr)
  const count = Math.min(tr.batch, t.n - tr.pos)
  tr.batchLoss = toyLossGrad(tr, t.theta, count, tr.grad)
  optimizerStep(tr.opt, t.theta, tr.grad)
  tr.pos += count
  if (tr.pos >= t.n) {
    tr.epoch += 1
    return true
  }
  return false
}

// one minibatch of hill-climbing: nudge every weight, keep the nudge if this minibatch got better
function toyHillStep(tr) {
  const t = tr.t
  if (tr.pos >= t.n) toyStartEpoch(tr)
  if (!tr.cand) {
    tr.cand = new Float32Array(t.n)
    tr.noise = new Float32Array(t.n)
  }
  toyNormalFill(t.torch, tr.noise, 0, 1)
  for (let k = 0; k < t.n; k++) tr.cand[k] = t.theta[k] + tr.sigma * tr.noise[k]
  const count = Math.min(tr.batch, t.n - tr.pos)
  const buf = tr.bufs[0]
  let old = 0
  let fresh = 0
  for (let b = 0; b < count; b++) {
    const c = tr.order[tr.pos + b]
    const d1 = toyForward(t, t.theta, c, buf) - tr.target[c]
    const d2 = toyForward(t, tr.cand, c, buf) - tr.target[c]
    old += d1 * d1
    fresh += d2 * d2
  }
  tr.tried += 1
  if (fresh < old) {
    t.theta.set(tr.cand)
    tr.kept += 1
  }
  tr.batchLoss = Math.min(old, fresh)
  tr.pos += count
  if (tr.pos >= t.n) {
    tr.epoch += 1
    return true
  }
  return false
}

// ---------- regeneration, damage and repair ----------

// every weight becomes the network's own guess of it
function toyRegenerate(t) {
  t.theta.set(toyPredictAll(t))
}

// overwrite k different random weights with random numbers about as big as the weights.
// returns the weights that were hit
function toyDamage(t, k, seed) {
  const rnd = makeRandom(seed)
  const n = t.n
  k = Math.max(0, Math.min(k, n))
  let size = 0
  for (let c = 0; c < n; c++) size += t.theta[c] * t.theta[c]
  size = Math.sqrt(size / n)
  const order = []
  for (let c = 0; c < n; c++) order.push(c)
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rnd.next() * (n - i))
    const tmp = order[i]
    order[i] = order[j]
    order[j] = tmp
  }
  const hit = new Int32Array(k)
  for (let i = 0; i < k; i++) {
    hit[i] = order[i]
    t.theta[hit[i]] = rnd.normal() * size
  }
  return hit
}

// one repair round: work out the guesses of all damaged weights first, then write them
function toyRepairRound(t, damaged) {
  const buf = makeToyBuffers(t)
  const guess = new Float64Array(damaged.length)
  for (let i = 0; i < damaged.length; i++) guess[i] = toyForward(t, t.theta, damaged[i], buf)
  for (let i = 0; i < damaged.length; i++) t.theta[damaged[i]] = guess[i]
}

// ---------- the exact one-layer quine (layers 0, f = S theta with S = act(alpha P)) ----------

// sign of det(S - I) at this alpha, with S = act(alpha * raw) in full precision
function toySignAt(t, alpha) {
  const n = t.n
  const A = new Float64Array(n * n)
  for (let i = 0; i < n * n; i++) A[i] = toyAct(t.act, alpha * t.raw[i])
  for (let i = 0; i < n; i++) A[i * n + i] -= 1
  return detSign(A, n)
}

// the smallest alpha in [0.01, 2] where S - I is singular, the same search as exactAlpha
// but with the toy's own activation. null if there is none (or the toy has hidden layers)
function toyExactAlpha(t) {
  if (t.layers !== 0) return null
  const grid = []
  for (let k = 0; k < 400; k++) grid.push(0.01 + (2 - 0.01) * k / 399)
  let prev = toySignAt(t, grid[0])
  for (let k = 1; k < grid.length; k++) {
    const s = toySignAt(t, grid[k])
    if (s !== prev) {
      let lo = grid[k - 1]
      let hi = grid[k]
      while (hi - lo > 1e-12) {
        const mid = (lo + hi) / 2
        if (toySignAt(t, mid) === prev) lo = mid
        else hi = mid
      }
      return (lo + hi) / 2
    }
    prev = s
  }
  return null
}

// the best relative error ‖S w − w‖² / ‖w‖² that any weights can have at this alpha:
// the smallest singular value of S − I, squared. about 0 at an exact alpha. null with hidden layers
function toyFloor(t) {
  if (t.layers !== 0) return null
  const n = t.n
  const A = new Float64Array(n * n)
  for (let i = 0; i < n * n; i++) A[i] = toyAct(t.act, t.proj[i])
  for (let i = 0; i < n; i++) A[i * n + i] -= 1
  const s = smallestSingular(A, n)
  return s * s
}

// smallest singular value of the n x n matrix A (rows one after another), by one-sided Jacobi:
// turn pairs of columns until they are all at right angles. then the singular values are the column lengths
function smallestSingular(A, n) {
  const U = Float64Array.from(A)
  for (let sweep = 0; sweep < 60; sweep++) {
    let turned = false
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let a = 0
        let b = 0
        let g = 0
        for (let i = 0; i < n; i++) {
          a += U[i * n + p] * U[i * n + p]
          b += U[i * n + q] * U[i * n + q]
          g += U[i * n + p] * U[i * n + q]
        }
        if (Math.abs(g) <= 1e-15 * Math.sqrt(a * b)) continue
        turned = true
        const zeta = (b - a) / (2 * g)
        const tan = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta))
        const cos = 1 / Math.sqrt(1 + tan * tan)
        const sin = cos * tan
        for (let i = 0; i < n; i++) {
          const x = U[i * n + p]
          const y = U[i * n + q]
          U[i * n + p] = cos * x - sin * y
          U[i * n + q] = sin * x + cos * y
        }
      }
    }
    if (!turned) break
  }
  let best = Infinity
  for (let j = 0; j < n; j++) {
    let s = 0
    for (let i = 0; i < n; i++) s += U[i * n + j] * U[i * n + j]
    best = Math.min(best, Math.sqrt(s))
  }
  return best
}

// move alpha to toyExactAlpha, then set the weights to the exact quine S theta = theta,
// scaled to be closest to the starting weights. returns the new alpha (null: nothing changed)
function toyMakeExact(t) {
  const alpha = toyExactAlpha(t)
  if (alpha === null) return null
  setToyAlpha(t, alpha)
  // S from the toy's own rounded addresses, so it is exactly the S that toyForward uses
  const n = t.n
  const lq = { n, S: new Float64Array(n * n) }
  for (let i = 0; i < n * n; i++) lq.S[i] = toyAct(t.act, t.proj[i])
  t.theta.set(exactQuine(lq, t.start))
  return alpha
}
