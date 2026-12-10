// The auxiliary quine on two moons: one small network that predicts its own weights and also says which
// moon a point belongs to. Ported line for line from ../auxiliary-quine-two-moons-demo.html (same random
// numbers, same training), so the two pages give the same results. Also loads in node for the tests.
//
// Layer 0 has dc coordinate units and dx input units, each a fixed random projection followed by SELU.
// A quine pass fills only the coordinate units, a task pass only the input units. Then a learnable W1
// (d x h1) and a shared learnable W2 (h1 x h2), SELU after each, and two heads: v (h2) predicts the
// weight, U (h2 x 2) gives the two class logits. No biases. theta = [W1, W2, v, U].

const AUX = (() => {
  const LA = 1.0507009873554805, AL = 1.6732632423543772
  const selu = x => x > 0 ? LA * x : LA * AL * (Math.exp(x) - 1)
  const dselu = x => x > 0 ? LA : LA * AL * Math.exp(x)
  const rng = seed => {
    let s = seed >>> 0
    return () => {
      s += 0x6D2B79F5
      let t = s
      t = Math.imul(t ^ t >>> 15, t | 1)
      t ^= t + Math.imul(t ^ t >>> 7, t | 61)
      return ((t ^ t >>> 14) >>> 0) / 4294967296
    }
  }
  const gauss = r => {
    let u = 0
    while (!u) u = r()
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r())
  }

  // two interleaved half-moons, centred. Even points are the top moon (label 0), odd the bottom one (1)
  function moons(n, noise, seed) {
    const r = rng(seed), X = [], Y = []
    for (let i = 0; i < n; i++) {
      const k = i % 2, t = Math.PI * r()
      let x, y
      if (k === 0) { x = Math.cos(t); y = Math.sin(t) } else { x = 1 - Math.cos(t); y = 0.5 - Math.sin(t) }
      X.push([x - 0.5 + noise * gauss(r), (y - 0.25) * 1.0 + noise * gauss(r)])
      Y.push(k)
    }
    return { X, Y }
  }

  function makeNet(cfg) {
    const { dc, dx, h1, h2, ac, ax, seed } = cfg, d = dc + dx, N = d * h1 + h1 * h2 + h2 + 2 * h2
    const r = rng(seed * 7919 + 13)
    const Zc = Array.from({ length: N }, () => Float64Array.from({ length: dc }, () => selu(ac * gauss(r))))
    const Px = Array.from({ length: 2 }, () => Float64Array.from({ length: dx }, () => ax * gauss(r)))
    const bx = Float64Array.from({ length: dx }, () => ax * gauss(r))
    const o2 = d * h1, oV = o2 + h1 * h2, oU = oV + h2
    return { dc, dx, h1, h2, d, N, Zc, Px, bx, o2, oV, oU }
  }

  // PyTorch's default U(±1/sqrt(fan-in)) for every layer
  function initTheta(net, seed) {
    const r = rng(seed), { d, h1, h2, o2, oV, N } = net, th = new Float64Array(N)
    for (let i = 0; i < o2; i++) th[i] = (2 * r() - 1) / Math.sqrt(d)
    for (let i = o2; i < oV; i++) th[i] = (2 * r() - 1) / Math.sqrt(h1)
    for (let i = oV; i < N; i++) th[i] = (2 * r() - 1) / Math.sqrt(h2)
    return th
  }

  // a point's input units: SELU of a fixed random projection of (x, y) plus a fixed random bias
  function zx(net, x) {
    const z = new Float64Array(net.dx)
    for (let i = 0; i < net.dx; i++) z[i] = selu(x[0] * net.Px[0][i] + x[1] * net.Px[1][i] + net.bx[i])
    return z
  }

  function mkBuf(net) {
    return { u1: new Float64Array(net.h1), a1: new Float64Array(net.h1), u2: new Float64Array(net.h2),
      a2: new Float64Array(net.h2), d1: new Float64Array(net.h1) }
  }

  // shared trunk: the layer-0 slice z (length L) enters at row r0 of W1
  function trunk(net, th, z, r0, b) {
    const { h1, h2, o2 } = net
    for (let j = 0; j < h1; j++) {
      let s = 0
      for (let i = 0; i < z.length; i++) s += z[i] * th[(r0 + i) * h1 + j]
      b.u1[j] = s
      b.a1[j] = selu(s)
    }
    for (let k = 0; k < h2; k++) {
      let s = 0
      for (let j = 0; j < h1; j++) s += b.a1[j] * th[o2 + j * h2 + k]
      b.u2[k] = s
      b.a2[k] = selu(s)
    }
  }

  function trunkBack(net, th, z, r0, b, da2, g) {
    const { h1, h2, o2 } = net
    b.d1.fill(0)
    for (let k = 0; k < h2; k++) {
      const du = da2[k] * dselu(b.u2[k])
      if (!du) continue
      for (let j = 0; j < h1; j++) {
        g[o2 + j * h2 + k] += b.a1[j] * du
        b.d1[j] += th[o2 + j * h2 + k] * du
      }
    }
    for (let j = 0; j < h1; j++) {
      const du = b.d1[j] * dselu(b.u1[j])
      for (let i = 0; i < z.length; i++) g[(r0 + i) * h1 + j] += z[i] * du
    }
  }

  // quine pass: the guess f(c) for weight c
  function predW(net, th, c, b) {
    trunk(net, th, net.Zc[c], 0, b)
    let f = 0
    for (let k = 0; k < net.h2; k++) f += b.a2[k] * th[net.oV + k]
    return f
  }

  function backW(net, th, c, b, df, g) {
    const { h2, oV } = net, da2 = new Float64Array(h2)
    for (let k = 0; k < h2; k++) {
      g[oV + k] += df * b.a2[k]
      da2[k] = df * th[oV + k]
    }
    trunkBack(net, th, net.Zc[c], 0, b, da2, g)
  }

  // task pass: p = [P(top moon), P(bottom moon)] for a point's input units z
  function predX(net, th, z, b, p) {
    trunk(net, th, z, net.dc, b)
    const { h2, oU } = net
    let l0 = 0, l1 = 0
    for (let k = 0; k < h2; k++) {
      l0 += b.a2[k] * th[oU + 2 * k]
      l1 += b.a2[k] * th[oU + 2 * k + 1]
    }
    const m = Math.max(l0, l1), e0 = Math.exp(l0 - m), e1 = Math.exp(l1 - m)
    p[0] = e0 / (e0 + e1)
    p[1] = e1 / (e0 + e1)
    return p
  }

  function backX(net, th, z, b, d0, d1, g) {
    const { h2, oU } = net, da2 = new Float64Array(h2)
    for (let k = 0; k < h2; k++) {
      g[oU + 2 * k] += b.a2[k] * d0
      g[oU + 2 * k + 1] += b.a2[k] * d1
      da2[k] = th[oU + 2 * k] * d0 + th[oU + 2 * k + 1] * d1
    }
    trunkBack(net, th, z, net.dc, b, da2, g)
  }

  // one epoch: every coordinate once in mini-batches of B, each step paired with B random training points.
  // st.mode: 'quine' (L_SR + lam * L_task) or 'task' (task only). opt.srLoss: 'frozen' or 'relative'
  function epoch(net, st, data, opt) {
    const { N } = net, th = st.th, B = opt.B, b = mkBuf(net), p = [0, 0], g = new Float64Array(N)
    const tgt = opt.srLoss === 'frozen' ? th.slice() : null
    const ord = Array.from({ length: N }, (_, i) => i)
    const r = st.r
    for (let i = N - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [ord[i], ord[j]] = [ord[j], ord[i]]
    }
    for (let s0 = 0; s0 < N; s0 += B) {
      g.fill(0)
      const bs = Math.min(B, N - s0)
      if (st.mode === 'quine') {
        let D = 1, num = 0
        if (opt.srLoss === 'relative') {
          D = 0
          for (let k = 0; k < N; k++) D += th[k] * th[k]
          D /= N
        }
        for (let q = 0; q < bs; q++) {
          const c = ord[s0 + q], f = predW(net, th, c, b), t = tgt ? tgt[c] : th[c], e = f - t
          num += e * e
          const df = 2 * e / (bs * D)
          backW(net, th, c, b, df, g)
          if (!tgt) g[c] -= df
        }
        if (opt.srLoss === 'relative') {
          const L = num / (bs * D), k2 = -L / D * 2 / N
          for (let k = 0; k < N; k++) g[k] += k2 * th[k]
        }
      }
      const lam = st.mode === 'quine' ? opt.lam : 1
      for (let q = 0; q < bs; q++) {
        const n = Math.floor(r() * data.Z.length), z = data.Z[n], y = data.Y[n]
        predX(net, th, z, b, p)
        const d0 = (p[0] - (y === 0 ? 1 : 0)) * lam / bs, d1 = (p[1] - (y === 1 ? 1 : 0)) * lam / bs
        backX(net, th, z, b, d0, d1, g)
      }
      adam(st, g, opt.lr)
    }
  }

  function adam(st, g, lr) {
    const o = st.o
    o.t++
    const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** o.t, c2 = 1 - b2 ** o.t
    for (let k = 0; k < g.length; k++) {
      o.m[k] = b1 * o.m[k] + (1 - b1) * g[k]
      o.v[k] = b2 * o.v[k] + (1 - b2) * g[k] * g[k]
      st.th[k] -= lr * (o.m[k] / c1) / (Math.sqrt(o.v[k] / c2) + 1e-8)
    }
  }

  function newState(net, th, mode, seed) {
    return { th: Float64Array.from(th), mode, r: rng(seed), o: { t: 0, m: new Float64Array(net.N), v: new Float64Array(net.N) } }
  }

  // quine error over all weights; fills fout with every guess if given
  function srStats(net, th, fout) {
    const { N } = net, b = mkBuf(net)
    let num = 0, den = 0, mar = 0
    for (let c = 0; c < N; c++) {
      const f = predW(net, th, c, b)
      if (fout) fout[c] = f
      num += (f - th[c]) ** 2
      den += th[c] ** 2
      mar += Math.abs(f - th[c])
    }
    return { rel: num / den, sum: num, margin: mar / N, norm: Math.sqrt(den) }
  }

  function taskStats(net, th, data) {
    const b = mkBuf(net), p = [0, 0]
    let ok = 0, ce = 0
    for (let n = 0; n < data.Z.length; n++) {
      predX(net, th, data.Z[n], b, p)
      const y = data.Y[n]
      if ((p[1] > 0.5 ? 1 : 0) === y) ok++
      ce -= Math.log(Math.max(p[y], 1e-12))
    }
    return { acc: ok / data.Z.length, ce: ce / data.Z.length }
  }

  // which part of the network each weight belongs to: 0 = only the quine pass uses it
  // (W1's coordinate rows, the weight head), 1 = only the task pass (W1's input rows, the class head), 2 = shared W2
  function groups(net) {
    const { dc, h1, o2, oV, oU, N } = net, g = new Uint8Array(N)
    for (let k = 0; k < N; k++) {
      if (k < dc * h1) g[k] = 0
      else if (k < o2) g[k] = 1
      else if (k < oV) g[k] = 2
      else if (k < oU) g[k] = 0
      else g[k] = 1
    }
    return g
  }

  const CFG = { dc: 8, dx: 12, h1: 12, h2: 12, ac: 1, ax: 1.5, seed: 1 }

  // the fixed projections with scales ac (coordinate) and ax (point). Same random numbers for any scale
  function scaledNet(ac, ax) {
    return makeNet(Object.assign({}, CFG, { ac: ac === undefined ? CFG.ac : ac, ax: ax === undefined ? CFG.ax : ax }))
  }

  // the page's start: the same seeds as the original page (start weights #wseed, moons #dseed)
  function setup(opts) {
    const net = scaledNet(opts.ac, opts.ax)
    const tr = moons(160, opts.noise, opts.dseed)
    const te = moons(400, opts.noise, opts.dseed + 1000)
    for (const d of [tr, te]) d.Z = d.X.map(x => zx(net, x))
    return { net, tr, te, th0: initTheta(net, 5 + opts.wseed * 7919) }
  }

  return { CFG, rng, selu, moons, makeNet, scaledNet, initTheta, zx, mkBuf, predW, predX, epoch, newState, srStats, taskStats, groups, setup }
})()

if (typeof module !== 'undefined') module.exports = AUX
