// Checks demo/js/quine.js against numbers saved from the team's PyTorch code,
// and demo/js/toy.js (the playground's small networks) against quine.js.
// run from demo/:  node test/test_engine.js   (make the numbers first with make_fixtures.py)

const fs = require('fs')
const path = require('path')
const vm = require('vm')

const demo = path.join(__dirname, '..')
vm.runInThisContext(fs.readFileSync(path.join(demo, 'js', 'quine.js'), 'utf8'))
vm.runInThisContext(fs.readFileSync(path.join(demo, 'js', 'toy.js'), 'utf8'))
if (fs.existsSync(path.join(demo, 'js', 'mnist.js'))) {
  vm.runInThisContext(fs.readFileSync(path.join(demo, 'js', 'mnist.js'), 'utf8'))
}
const fix = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures.json'), 'utf8'))

function floats(text) {
  const bytes = Buffer.from(text, 'base64')
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4)
}

// biggest difference, relative to the biggest number in b
function diff(a, b) {
  let worst = 0
  let size = 0
  for (let i = 0; i < b.length; i++) {
    worst = Math.max(worst, Math.abs(a[i] - b[i]))
    size = Math.max(size, Math.abs(b[i]))
  }
  return worst / (size || 1)
}

let failed = 0
function check(name, error, limit) {
  const ok = error <= limit
  if (!ok) failed += 1
  console.log((ok ? 'ok    ' : 'FAIL  ') + name.padEnd(36) + ' error ' + error.toExponential(2))
}

// starting weights, projection, shuffle
const q = makeQuine()
check('starting weights', diff(q.theta, floats(fix.theta)), 0)
for (const r of Object.keys(fix.proj_rows)) {
  check('projection row ' + r, diff(q.proj.subarray(r * 100, r * 100 + 100), fix.proj_rows[r]), 1e-6)
}
const order = q.torch.randperm(new Int32Array(q.n))
check('first shuffle', diff(order.subarray(0, 30), fix.order), 0)

const m = metrics(q.theta, predictAll(q))
for (const key of ['loss', 'rel_loss', 'corr', 'quotient', 'quotient_zero', 'mean_abs_w', 'pred_std']) {
  check('metrics ' + key, Math.abs(m[key] - fix.metrics[key]) / Math.abs(fix.metrics[key]), 1e-5)
}

// loss and gradient on the first minibatch
const batch = Array.from(order.subarray(0, 10))
const target = q.theta.slice()
for (const beta of [0, 0.5]) {
  const caches = batch.map(() => makeCache(100))
  const preds = batch.map((c, b) => forward(q, q.theta, c, caches[b]))
  let loss = 0
  for (let b = 0; b < 10; b++) loss += (preds[b] - target[batch[b]]) ** 2
  const dpred = new Float64Array(10)
  if (beta) loss += beta * klAndGrad(preds, 10, mean(target), std(target), dpred)
  const grad = new Float32Array(q.n)
  for (let b = 0; b < 10; b++) {
    const g = 2 * (preds[b] - target[batch[b]]) + beta * dpred[b]
    backward(q, q.theta, caches[b], g, grad)
  }
  check('loss, beta ' + beta, Math.abs(loss - fix['loss_beta' + beta]) / fix['loss_beta' + beta], 1e-5)
  check('gradient, beta ' + beta, diff(grad, floats(fix['grad_beta' + beta])), 1e-4)
  if (!beta) check('predictions', diff(preds, fix.pred_batch), 1e-5)
}

// three steps of each optimizer, given the same gradients as PyTorch
// (Adam-like optimizers blow up tiny float differences in near-zero gradients, so the
// optimizer math is checked on its own here; the whole epoch at the end checks it all together)
for (const name of Object.keys(fix.steps)) {
  const theta = floats(fix.theta).slice()
  const start = theta.slice()
  const opt = makeOptimizer(name, theta.length)
  for (const g of fix.steps[name].grads) optimizerStep(opt, theta, floats(g))
  const want = floats(fix.steps[name].theta)
  const moved = new Float32Array(theta.length)
  const wantMoved = new Float32Array(theta.length)
  for (let i = 0; i < theta.length; i++) {
    moved[i] = theta[i] - start[i]
    wantMoved[i] = want[i] - start[i]
  }
  check('3 steps of ' + name + ' (the change)', diff(moved, wantMoved), 1e-4)
}

// other starts
check('lecun start', diff(makeQuine({ init: 'lecun' }).theta, floats(fix.lecun_theta)), 1e-6)
check('he start', diff(makeQuine({ init: 'he' }).theta, floats(fix.he_theta)), 1e-6)
check('projection std 1, row 0', diff(makeQuine({ projStd: 1 }).proj.subarray(0, 100), fix.proj1_row0), 1e-6)

// hill-climbing noise
const hq = makeQuine()
hq.torch.randperm(new Int32Array(hq.n))
check('hill-climbing noise', diff(hq.torch.normalFill(new Float32Array(hq.n), 0, 1), floats(fix.hill_noise)), 1e-6)

// one-layer quines
for (const key of Object.keys(fix.linear)) {
  const n = Number(key)
  const want = fix.linear[key]
  const probe = makeLinearQuine(n, 0.1)
  check('one-layer n=' + n + ' projection', diff(probe.P, floats(want.raw)), 1e-6)
  const pyP = Float64Array.from(floats(want.raw))
  check('one-layer n=' + n + ' exact alpha (same P)', Math.abs(exactAlpha(pyP, n) - want.alpha), 1e-10)
  check('one-layer n=' + n + ' exact alpha (our P)', Math.abs(exactAlpha(probe.P, n) - want.alpha), 1e-6)
  const lq = makeLinearQuine(n, want.alpha)
  check('one-layer n=' + n + ' start', diff(lq.w, floats(want.w)), 0)
  const ord = lq.torch.randperm(new Int32Array(n))
  check('one-layer n=' + n + ' shuffle', diff(ord, want.order), 0)
  const grad = new Float32Array(n)
  const rel = linearLossGrad(lq, lq.w, Array.from(ord.subarray(0, 10)), 'relative', null, grad)
  check('one-layer n=' + n + ' relative loss', Math.abs(rel - want.rel_loss) / want.rel_loss, 1e-5)
  check('one-layer n=' + n + ' relative gradient', diff(grad, floats(want.rel_grad)), 1e-4)
  const v = exactQuine(lq, lq.w)
  let err = 0
  for (let c = 0; c < n; c++) err += (linearPredict(lq, v, c) - v[c]) ** 2
  check('one-layer n=' + n + ' exact quine S v = v', Math.sqrt(err), 1e-6)
}

// network B, on the test digits shipped in data/mnist.js
let testDigits = null
function loadTestDigitsForNode() {
  if (testDigits) return testDigits
  vm.runInThisContext(fs.readFileSync(path.join(demo, 'data', 'mnist.js'), 'utf8'))
  const unzip = name => require('zlib').gunzipSync(Buffer.from(vm.runInThisContext('MNIST.' + name), 'base64'))
  testDigits = { images: unzip('images').subarray(16), labels: unzip('labels').subarray(8) }
  return testDigits
}

if (typeof bLogits === 'function') {
  const b = floats(fix.b_vector)
  const images = loadTestDigitsForNode().images
  const out = []
  for (let i = 0; i < 5; i++) out.push(...bLogits(b, images, i))
  check('network B logits', diff(out, fix.b_logits.flat()), 1e-5)
}

// chapter 7: M0 to M5 from the regeneration run, on all 10,000 test digits, against PyTorch's accuracy
if (fs.existsSync(path.join(demo, 'data', 'lineage.js'))) {
  vm.runInThisContext(fs.readFileSync(path.join(demo, 'js', 'lineage.js'), 'utf8'))
  vm.runInThisContext(fs.readFileSync(path.join(demo, 'data', 'lineage.js'), 'utf8'))
  const lin = vm.runInThisContext('LINEAGE')
  const digits = loadTestDigitsForNode()
  const proj = floats(lin.proj)
  const all = floats(lin.weights)
  const x = new Float64Array(50)
  const out = new Float64Array(10)
  for (let g = 0; g < 6; g++) {
    const layers = lnLayers(all.subarray(g * 21100, (g + 1) * 21100))
    let right = 0
    for (let i = 0; i < 10000; i++) {
      lnProject(proj, digits.images, i * 784, 1 / 255, x)
      if (argmax(lnScores(layers, x, out)) === digits.labels[i]) right += 1
    }
    // a digit right between two classes can go either way, so 2 of the 10,000 may differ
    check('M' + g + ' reads ' + (right / 100).toFixed(2) + '% of digits', Math.abs(right - Math.round(lin.accuracy[g] * 10000)), 2)
  }
}

// one whole epoch of Adamax, compared with epoch 1 of our saved PyTorch run
const t0 = Date.now()
const net = makeQuine()
const tr = makeTrainer(net, 'adamax')
while (!trainStep(tr)) { }
const after = metrics(net.theta, predictAll(net))
const saved = 62.8778
console.log('one Adamax epoch: loss ' + after.loss.toFixed(4) + ' (PyTorch ' + saved + ')  ' + (Date.now() - t0) + ' ms')
check('one Adamax epoch', Math.abs(after.loss - saved) / saved, 1e-3)

// ---------- toy.js, the small networks of the playground page ----------

// at the paper's size the toy has to give exactly the numbers of quine.js
const pq = makeQuine({ seed: 0 })
const pt = makeToy({ addr: 100, layers: 2, width: 100, alpha: 0.1, seed: 0 })
check('toy projection = makeQuine', diff(pt.proj, pq.proj), 0)
check('toy start = makeQuine', diff(pt.theta, pq.theta), 0)
check('toy lecun start = makeQuine', diff(makeToy({ addr: 100, width: 100, init: 'lecun' }).theta, makeQuine({ init: 'lecun' }).theta), 0)
check('toy he start = makeQuine', diff(makeToy({ addr: 100, width: 100, init: 'he_normal' }).theta, makeQuine({ init: 'he' }).theta), 0)

const pick = makeRandom(11)
const pCache = makeCache(100)
const pBuf = makeToyBuffers(pt)
const gradA = new Float32Array(pq.n)
const gradB = new Float32Array(pq.n)
let fwdError = 0
for (let i = 0; i < 50; i++) {
  const c = Math.floor(pick.next() * pq.n)
  const fa = forward(pq, pq.theta, c, pCache)
  const fb = toyForward(pt, pt.theta, c, pBuf)
  fwdError = Math.max(fwdError, Math.abs(fa - fb))
  backward(pq, pq.theta, pCache, 2 * (fa - pq.theta[c]), gradA)
  toyBackward(pt, pt.theta, pBuf, 2 * (fb - pt.theta[c]), gradB)
}
check('toy forward = forward (50 weights)', fwdError, 0)
check('toy backward = backward (50 weights)', diff(gradB, gradA), 0)

let clock = performance.now()
const pqTrainer = makeTrainer(pq, 'adamax')
while (!trainStep(pqTrainer)) { }
const quineMs = performance.now() - clock
clock = performance.now()
const ptTrainer = makeToyTrainer(pt, { optimizer: 'adamax' })
while (!toyTrainStep(ptTrainer)) { }
const toyMs = performance.now() - clock
check('toy one Adamax epoch = trainStep', diff(pt.theta, pq.theta), 0)

// then a few more steps from there, with the KL and with hill-climbing
const klA = makeTrainer(pq, 'adamax', { beta: 0.1 })
const klB = makeToyTrainer(pt, { beta: 0.1 })
for (let s = 0; s < 3; s++) {
  trainStep(klA)
  toyTrainStep(klB)
}
check('toy 3 KL steps (beta 0.1)', diff(pt.theta, pq.theta), 0)
const hillA = makeTrainer(pq, 'adamax')
const hillB = makeToyTrainer(pt)
for (let s = 0; s < 3; s++) {
  hillStep(hillA)
  toyHillStep(hillB)
}
check('toy 3 hill steps (' + hillB.kept + ' kept)', diff(pt.theta, pq.theta), 0)

// tensors under 16 numbers take torch's other normal_ path. In PyTorch 2.11, after
// torch.manual_seed(0); torch.empty(9).normal_(), torch.empty(3).normal_(0, 1 / sqrt(3)) gives:
const smallWant = [-0.23287048935890198, -0.3444675803184509, 0.10509881377220154]
const smallTorch = makeTorchRandom(0)
toyNormalFill(smallTorch, new Float32Array(9), 0, 1)
check('toy normal_ under 16 numbers', diff(toyNormalFill(smallTorch, new Float32Array(3), 0, 1 / Math.sqrt(3)), smallWant), 0)

// with no hidden layers the toy is the one-layer quine f = S w of makeLinearQuine
function selfError(t) {
  const buf = makeToyBuffers(t)
  let e = 0
  let size = 0
  for (let c = 0; c < t.n; c++) {
    const d = toyForward(t, t.theta, c, buf) - t.theta[c]
    e += d * d
    size += t.theta[c] * t.theta[c]
  }
  return e / size
}

for (const n of [10, 30]) {
  const lq = makeLinearQuine(n, 0.1)
  const one = makeToy({ addr: n, layers: 0, alpha: 0.1 })
  check('toy n=' + n + ' raw and start = linear', Math.max(diff(one.raw, lq.raw), diff(one.theta, lq.w)), 0)
  const buf = makeToyBuffers(one)
  let worst = 0
  for (let c = 0; c < n; c++) worst = Math.max(worst, Math.abs(toyForward(one, one.theta, c, buf) - linearPredict(lq, lq.w, c)))
  check('toy n=' + n + ' f(c) = linearPredict', worst, 1e-12)
  check('toy n=' + n + ' exact alpha vs exactAlpha', Math.abs(toyExactAlpha(one) - exactAlpha(lq.P, n)), 1e-6)
  toyMakeExact(one)
  check('toy n=' + n + ' exact quine, rel. error', selfError(one), 1e-10)
  // the relative loss on the first minibatch, against the same PyTorch numbers as the one-layer test
  const want = fix.linear[n]
  const pyToy = makeToy({ addr: n, layers: 0, alpha: want.alpha })
  const relTrainer = makeToyTrainer(pyToy, { loss: 'relative' })
  toyStartEpoch(relTrainer)
  const relGrad = new Float32Array(n)
  const rel = toyLossGrad(relTrainer, pyToy.theta, 10, relGrad)
  check('toy n=' + n + ' relative loss', Math.abs(rel - want.rel_loss) / want.rel_loss, 1e-5)
  check('toy n=' + n + ' relative gradient', diff(relGrad, floats(want.rel_grad)), 1e-4)
}

// the best possible relative error at alpha 0.1, against the PyTorch runs that saved it (min_rel_loss)
vm.runInThisContext(fs.readFileSync(path.join(demo, 'data', 'runs.js'), 'utf8'))
for (const n of [10, 30, 100]) {
  const t = makeToy({ addr: n, layers: 0, alpha: 0.1 })
  const saved = RUNS.onelayer[n + '_control_relative'].min_rel_loss
  check('toy n=' + n + ' best possible at 0.1', Math.abs(toyFloor(t) / saved[saved.length - 1] - 1), 1e-5)
  toyMakeExact(t)
  check('toy n=' + n + ' best possible at exact', toyFloor(t), 1e-12)
}
// the relative loss trains right down to that floor, and never below it
const floorToy = makeToy({ addr: 10, layers: 0, alpha: 0.1 })
const floorTrainer = makeToyTrainer(floorToy, { optimizer: 'adamax', lr: 0.002, batch: 10, loss: 'relative' })
for (let e = 0; e < 2000; e++) while (!toyTrainStep(floorTrainer)) {}
check('toy relative loss reaches the floor', Math.abs(selfError(floorToy) / toyFloor(floorToy) - 1), 1e-6)

// gradient of one minibatch against finite differences of its loss, all in double precision
function gradCheck(t, opts) {
  const tr = makeToyTrainer(t, opts)
  toyStartEpoch(tr)
  const count = Math.min(tr.batch, t.n)
  const theta = Float64Array.from(t.theta)
  const grad = new Float64Array(t.n)
  const spare = new Float64Array(t.n)
  const numeric = new Float64Array(t.n)
  toyLossGrad(tr, theta, count, grad)
  const h = 1e-6
  for (let k = 0; k < t.n; k++) {
    const keep = theta[k]
    theta[k] = keep + h
    const up = toyLossGrad(tr, theta, count, spare)
    theta[k] = keep - h
    const down = toyLossGrad(tr, theta, count, spare)
    theta[k] = keep
    numeric[k] = (up - down) / (2 * h)
  }
  return diff(grad, numeric)
}

// each line is the worst of 4 losses: paper, relative, paper + KL, relative + KL
for (const layers of [0, 2, 3]) {
  for (const act of ['selu', 'relu', 'tanh', 'linear']) {
    let worst = 0
    for (const loss of ['paper', 'relative']) {
      for (const beta of [0, 0.5]) {
        const small = makeToy({ addr: 3, layers, width: 3, act })
        worst = Math.max(worst, gradCheck(small, { loss, beta }))
      }
    }
    check('toy gradient ' + layers + ' layers ' + act, worst, 1e-5)
  }
}

// self-repair on the exact one-layer toy, n = 10: damage 2 weights, then repair round after round
function healError(t, healthy) {
  let e = 0
  let size = 0
  for (let c = 0; c < t.n; c++) {
    e += (t.theta[c] - healthy[c]) ** 2
    size += healthy[c] ** 2
  }
  return e / size
}

const healer = makeToy({ addr: 10, layers: 0 })
toyMakeExact(healer)
const healthy = healer.theta.slice()
const hurt = toyDamage(healer, 2, 1)
const hurtError = healError(healer, healthy)
let rounds = 0
while (rounds < 60) {
  toyRepairRound(healer, hurt)
  rounds += 1
}
const after60 = healError(healer, healthy)
while (healError(healer, healthy) >= 1e-10 && rounds < 2000) {
  toyRepairRound(healer, hurt)
  rounds += 1
}
console.log('toy repair, weights ' + hurt.join(' and ') + ' of 10 damaged: error ' + hurtError.toExponential(2) +
  ', after 60 rounds ' + after60.toExponential(2) + ', below 1e-10 after ' + rounds + ' rounds')
check('toy repair heals, 2 of 10 damaged', healError(healer, healthy), 1e-10)
let quick = 0
for (let s = 0; s < 200; s++) {
  healer.theta.set(healthy)
  const hit = toyDamage(healer, 2, 100 + s)
  for (let r = 0; r < 60; r++) toyRepairRound(healer, hit)
  if (healError(healer, healthy) < 1e-10) quick += 1
}
console.log('toy repair: ' + quick + ' of 200 random pairs of 10 heal within 60 rounds')

// speed: ms per Adamax epoch at the playground's sizes (the paper's size is from above)
const speeds = []
for (const shape of [{ addr: 4, layers: 2, width: 4 }, { addr: 8, layers: 2, width: 8 }, { addr: 8, layers: 3, width: 8 }]) {
  const toy = makeToy(shape)
  const trainer = makeToyTrainer(toy)
  const begin = performance.now()
  let epochs = 0
  while (performance.now() - begin < 200) {
    while (!toyTrainStep(trainer)) { }
    epochs += 1
  }
  speeds.push(toy.n + ' weights ' + ((performance.now() - begin) / epochs).toFixed(3) + ' ms')
}
console.log('toy ms per Adamax epoch: ' + speeds.join(', ') + ', ' + pt.n + ' weights ' + toyMs.toFixed(0) +
  ' ms (quine.js ' + quineMs.toFixed(0) + ' ms)')

console.log(failed ? failed + ' FAILED' : 'all good')
process.exit(failed ? 1 : 0)
