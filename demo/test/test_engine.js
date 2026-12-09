// Checks demo/js/quine.js against numbers saved from the team's PyTorch code.
// run from demo/:  node test/test_engine.js   (make the numbers first with make_fixtures.py)

const fs = require('fs')
const path = require('path')
const vm = require('vm')

const demo = path.join(__dirname, '..')
vm.runInThisContext(fs.readFileSync(path.join(demo, 'js', 'quine.js'), 'utf8'))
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
function loadTestImagesForNode() {
  vm.runInThisContext(fs.readFileSync(path.join(demo, 'data', 'mnist.js'), 'utf8'))
  const zipped = Buffer.from(vm.runInThisContext('MNIST.images'), 'base64')
  return require('zlib').gunzipSync(zipped).subarray(16)
}

if (typeof bLogits === 'function') {
  const b = floats(fix.b_vector)
  const images = loadTestImagesForNode()
  const out = []
  for (let i = 0; i < 5; i++) out.push(...bLogits(b, images, i))
  check('network B logits', diff(out, fix.b_logits.flat()), 1e-5)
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

console.log(failed ? failed + ' FAILED' : 'all good')
process.exit(failed ? 1 : 0)
