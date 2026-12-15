// The playground: pick an experiment, change the network and how it learns, press play.
// Laid out like TensorFlow Playground: options on top, the data on the left,
// the network in the middle and the output on the right.

const PLAY_START = {
  target: 'self', addr: 4, layers: 2, width: 4, act: 'selu', init: 'he_uniform', alpha: 0.1, seed: 0,
  training: 'gradient', optimizer: 'adamax', lr: 0.002, loss: 'paper', reg: 'none', beta: 1, batch: 10,
  sigma: 0.001, regenT: 1
}

const EXPERIMENTS = [
  {
    id: 'explore', group: 'Start here', name: 'Explore', set: {},
    note: '<b>A small quine to play with.</b> {n} weights instead of the paper’s 20,100, so every wire fits on the screen. Press play, or click a wire to follow it.'
  },
  {
    id: 'gradients', group: 'The paper’s experiments', name: 'Paper 1 · gradient training', set: {},
    note: '<b>Paper, Fig. 4.</b> The paper trained its quine with six optimizers and Adamax did best. Pick one under Optimizer, then press ⟲ and play.'
  },
  {
    id: 'hill', group: 'The paper’s experiments', name: 'Paper 2 · hill-climbing', set: { training: 'hill' },
    note: '<b>Paper, Fig. 5.</b> No gradients at all: add a little noise to every weight and keep it only if the loss went down.'
  },
  {
    id: 'regen', group: 'The paper’s experiments', name: 'Paper 3 · regeneration', set: { training: 'regen' },
    note: '<b>Paper, Figs. 6 and 7.</b> Replace every weight with the network’s own guess of it, train a little, and do it again.'
  },
  {
    id: 'catch', group: 'What we found', name: 'Ours · the catch', set: {},
    note: '<b>Our finding.</b> Always compare the loss with the <b>answer-0 loss</b>: what you get by printing 0 for every weight. At the paper’s size the two are almost the same.'
  },
  {
    id: 'fixes', group: 'What we found', name: 'Ours · KL and LeCun fixes', set: { reg: 'kl', init: 'lecun' },
    note: '<b>Our fix.</b> A KL term keeps the guesses spread out like the real weights, so the network cannot get away with answering 0.'
  },
  {
    id: 'exact', group: 'What we found', name: 'Ours · an exact quine', set: { layers: 0, addr: 10, loss: 'relative' },
    note: '<b>Our result.</b> With no hidden layers the network is just f = S w. The blue dashed line is the best any weights can do at this α. Press <b>Exact α</b>: there the best is 0, and it prints itself exactly.'
  },
  {
    id: 'repair', group: 'What we found', name: 'Ours · self-repair', set: { layers: 0, addr: 10, loss: 'relative' }, exact: true,
    note: '<b>Our result.</b> An exact quine can heal itself. Break some weights, then let it rebuild them from its own guesses.'
  },
  {
    id: 'copy', group: 'What we found', name: 'Ours · copying network B', set: { target: 'b' },
    note: '<b>Our experiment.</b> The same kind of network learns to print the weights of another network, B, our MNIST digit reader. The target stands still, so it learns much more easily.'
  }
]

const OPTIONS = {
  target: [['self', 'Its own weights'], ['b', 'Network B’s weights']],
  training: [['gradient', 'Gradient descent'], ['hill', 'Hill-climbing'], ['regen', 'Regeneration']],
  optimizer: [['sgd', 'SGD'], ['momentum', 'Momentum'], ['adam', 'Adam'], ['adagrad', 'Adagrad'], ['adamax', 'Adamax'], ['rmsprop', 'RMSprop']],
  lr: [0.00001, 0.0001, 0.0005, 0.001, 0.002, 0.003, 0.01, 0.03, 0.1, 0.3, 1].map(v => [v, String(v)]),
  loss: [['paper', 'Paper’s (θ frozen)'], ['relative', 'Relative']],
  act: [['selu', 'SELU'], ['relu', 'ReLU'], ['tanh', 'Tanh'], ['linear', 'Linear']],
  reg: [['none', 'None'], ['kl', 'KL (ours)']],
  beta: [0.001, 0.01, 0.1, 1, 10].map(v => [v, String(v)]),
  init: [['he_uniform', 'He uniform'], ['lecun', 'LeCun'], ['he_normal', 'He normal']],
  batch: [1, 5, 10, 20, 50].map(v => [v, String(v)]),
  sigma: [0.00003, 0.0003, 0.001, 0.003, 0.01].map(v => [v, String(v)]),
  regenT: [[0, '0 epochs'], [1, '1 epoch'], [5, '5 epochs'], [20, '20 epochs']]
}

const LIMITS = { addr: [2, 10], layers: [0, 3], width: [1, 8] }

const play = {
  cfg: null, t: null, tr: null, goal: null, pred: null, m: null,
  epoch: 0, hist: [], broken: false, lastDraw: 0, lastGen: 0,
  damaged: null, healthy: null, damageSeed: 2, panel: null, ui: {}
}

// ---------- small pieces ----------

// a TensorFlow-style option: a small uppercase label over a native select
function choice(label, options, value, onChange) {
  const box = el('label', 'pg-opt')
  box.appendChild(el('span', 'pg-label', label))
  const sel = el('select')
  for (const [v, text] of options) {
    const o = el('option', '', text)
    o.value = String(v)
    sel.appendChild(o)
  }
  sel.value = String(value)
  sel.addEventListener('change', () => {
    const picked = options.find(p => String(p[0]) === sel.value)
    sel.blur()
    onChange(picked[0])
  })
  box.appendChild(sel)
  box.set = v => { sel.value = String(v) }
  box.enable = on => {
    sel.disabled = !on
    box.classList.toggle('off', !on)
  }
  return box
}

function experimentChoice(onChange) {
  const box = el('label', 'pg-opt wide')
  box.appendChild(el('span', 'pg-label', 'Experiment'))
  const sel = el('select')
  let group = null
  for (const ex of EXPERIMENTS) {
    if (!group || group.label !== ex.group) {
      group = el('optgroup')
      group.label = ex.group
      sel.appendChild(group)
    }
    const o = el('option', '', ex.name)
    o.value = ex.id
    group.appendChild(o)
  }
  sel.addEventListener('change', () => {
    sel.blur()
    onChange(sel.value)
  })
  box.appendChild(sel)
  box.set = v => { sel.value = v }
  return box
}

function epochText(e) {
  const s = String(e).padStart(6, '0')
  return s.slice(0, s.length - 3) + ',' + s.slice(-3)
}

// n weights of our real MNIST network B, spread evenly over all 19,885 of them
function bWeights(n) {
  if (!play.bAll) play.bAll = decodeFloats(COPIER.target)
  const out = new Float32Array(n)
  for (let k = 0; k < n; k++) out[k] = play.bAll[Math.floor((k + 0.5) * play.bAll.length / n)]
  return out
}

function legendBar(max) {
  const stops = []
  for (let i = 0; i <= 10; i++) stops.push(divergingColor((i / 10) * 2 - 1, 1))
  return '<span>' + fmt(-max, max < 0.1 ? 2 : 1) + '</span><span class="bar" style="background:linear-gradient(to right,' +
    stops.join(',') + ')"></span><span>' + fmt(max, max < 0.1 ? 2 : 1) + '</span>'
}

// ---------- the page ----------

function startPlayground() {
  const root = document.getElementById('play')
  const ui = play.ui

  // top bar: run buttons, epoch, then the options
  const bar = el('div', 'pg-bar')
  root.appendChild(bar)
  const run = el('div', 'pg-run')
  bar.appendChild(run)
  ui.reset = el('button', 'pg-round small', icon('reset'))
  ui.reset.setAttribute('aria-label', 'Reset the network')
  ui.reset.addEventListener('click', () => { playPause(); playReset() })
  ui.play = el('button', 'pg-round big', icon('play'))
  ui.play.setAttribute('aria-label', 'Run or pause')
  ui.play.addEventListener('click', () => play.loop.running ? playPause() : playRun())
  ui.step = el('button', 'pg-round small', icon('step'))
  ui.step.setAttribute('aria-label', 'One epoch')
  ui.step.addEventListener('click', () => {
    playPause()
    playEpoch()
    playRecord()
    playDraw()
  })
  run.appendChild(ui.reset)
  run.appendChild(ui.play)
  run.appendChild(ui.step)
  ui.epoch = el('div', 'pg-epoch', '<span class="pg-label">Epoch</span><b>000,000</b>')
  run.appendChild(ui.epoch)

  const opts = el('div', 'pg-opts')
  bar.appendChild(opts)
  ui.experiment = experimentChoice(id => pickExperiment(id))
  opts.appendChild(ui.experiment)
  ui.training = choice('Training', OPTIONS.training, 'gradient', v => {
    play.cfg.training = v
    syncControls()
    playTrainer()
    playDraw()
  })
  ui.optimizer = choice('Optimizer', OPTIONS.optimizer, 'adamax', v => {
    play.cfg.optimizer = v
    play.cfg.lr = DEFAULT_LR[v]
    ui.lr.set(play.cfg.lr)
    playTrainer()
    playSaved()
  })
  ui.lr = choice('Learning rate', OPTIONS.lr, 0.002, v => {
    play.cfg.lr = v
    play.tr.opt.lr = v
  })
  ui.loss = choice('Loss', OPTIONS.loss, 'paper', v => {
    play.cfg.loss = v
    playTrainer()
  })
  ui.act = choice('Activation', OPTIONS.act, 'selu', v => {
    play.cfg.act = v
    playReset()
  })
  ui.reg = choice('Regularization', OPTIONS.reg, 'none', v => {
    play.cfg.reg = v
    syncControls()
    playTrainer()
  })
  ui.beta = choice('Reg. rate <i class="gr">β</i>', OPTIONS.beta, 1, v => {
    play.cfg.beta = v
    playTrainer()
  })
  for (const k of ['training', 'optimizer', 'lr', 'loss', 'act', 'reg', 'beta']) opts.appendChild(ui[k])

  const noteRow = el('div', 'pg-note-row')
  root.appendChild(noteRow)
  ui.note = el('div', 'pg-note')
  noteRow.appendChild(ui.note)

  const cols = el('div', 'pg-cols')
  root.appendChild(cols)
  buildDataColumn(cols)
  buildNetColumn(cols)
  buildOutputColumn(cols)

  play.loop = makeLoop(playFrame)

  // stop training when the playground is scrolled away
  const watcher = new IntersectionObserver(entries => {
    for (const e of entries) if (!e.isIntersecting) playPause()
  }, { threshold: 0.25 })
  watcher.observe(root)

  pickExperiment('explore')
}

function buildDataColumn(cols) {
  const ui = play.ui
  const col = el('div', 'pg-col pg-data')
  cols.appendChild(col)
  col.appendChild(el('div', 'pg-head', 'Data'))
  ui.dataText = el('p', 'pg-text')
  col.appendChild(ui.dataText)
  ui.target = choice('What it must print', OPTIONS.target, 'self', v => {
    play.cfg.target = v
    syncControls()
    playReset()
  })
  ui.target.classList.add('full')
  col.appendChild(ui.target)
  ui.thetaGrid = weightGrid(col, {
    width: 210, height: 230,
    onHover: c => playHot(c), onPick: c => playFollow(c),
    card: c => cardRows((play.goal ? 'B’s weight #' : 'Weight #') + c, [
      ['value', fmt(play.goal ? play.goal[c] : play.t.theta[c], 4)],
      ['its guess', play.pred ? fmt(play.pred[c], 4) : 'n/a']
    ], 'click to follow it')
  })
  ui.dataLegend = el('div', 'legend pg-legend')
  col.appendChild(ui.dataLegend)

  const row = el('div', 'pg-pair')
  col.appendChild(row)
  ui.init = choice('Start weights', OPTIONS.init, 'he_uniform', v => {
    play.cfg.init = v
    playReset()
  })
  ui.batch = choice('Batch size', OPTIONS.batch, 10, v => {
    play.cfg.batch = v
    playTrainer()
  })
  row.appendChild(ui.init)
  row.appendChild(ui.batch)

  ui.alpha = slider('Address scale <i class="gr">α</i>', 0.02, 1, 0.001, 0.1, v => v.toFixed(3), v => {
    play.cfg.alpha = v
    setToyAlpha(play.t, v)
    play.ui.exactText.innerHTML = ''
    playFloor()
    playMeasure()
    playDraw()
  })
  ui.alpha.classList.add('pg-slider')
  col.appendChild(ui.alpha)
  const fresh = button('New random addresses', 'reset', () => {
    play.cfg.seed += 1
    playReset()
  }, true)
  fresh.classList.add('pg-btn')
  col.appendChild(fresh)

  // controls that only make sense for one kind of training
  ui.hillBox = el('div', 'pg-extra')
  ui.sigma = choice('Noise size <i class="gr">σ</i>', OPTIONS.sigma, 0.001, v => {
    play.cfg.sigma = v
    play.tr.sigma = v
  })
  ui.hillBox.appendChild(ui.sigma)
  ui.hillText = el('div', 'pg-small')
  ui.hillBox.appendChild(ui.hillText)
  col.appendChild(ui.hillBox)

  ui.regenBox = el('div', 'pg-extra')
  ui.regenT = choice('Training between', OPTIONS.regenT, 1, v => {
    play.cfg.regenT = v
    syncControls()
    playSaved()
  })
  ui.regenBox.appendChild(ui.regenT)
  const now = button('Regenerate now', 'bolt', () => {
    playPause()
    toyRegenerate(play.t)
    play.epoch += 1
    playRecord()
    playDraw()
  }, true)
  now.classList.add('pg-btn')
  ui.regenBox.appendChild(now)
  col.appendChild(ui.regenBox)

  ui.exactBox = el('div', 'pg-extra')
  ui.floorText = el('div', 'pg-small')
  ui.exactBox.appendChild(ui.floorText)
  const exact = button('Exact α', 'bolt', () => {
    playPause()
    makeExact()
  }, true)
  exact.classList.add('pg-btn')
  ui.exactBox.appendChild(exact)
  ui.exactText = el('div', 'pg-small')
  ui.exactBox.appendChild(ui.exactText)
  ui.damage = slider('Break', 1, 9, 1, 2, v => v + (v === 1 ? ' weight' : ' weights'), () => {})
  ui.damage.classList.add('pg-slider')
  ui.exactBox.appendChild(ui.damage)
  const btns = el('div', 'pg-btns')
  ui.breakBtn = button('Break', 'alert', () => breakWeights(), true)
  ui.repairBtn = button('Repair', 'repair', () => repairWeights(), true)
  btns.appendChild(ui.breakBtn)
  btns.appendChild(ui.repairBtn)
  ui.exactBox.appendChild(btns)
  ui.repairText = el('div', 'pg-small')
  ui.exactBox.appendChild(ui.repairText)
  col.appendChild(ui.exactBox)
}

function buildNetColumn(cols) {
  const ui = play.ui
  const col = el('div', 'pg-col pg-net')
  cols.appendChild(col)
  play.view = netView(col, {
    onPick: c => playFollow(c),
    onHover: c => playHot(c),
    onShape: (what, d) => changeShape(what, d)
  })

  const walk = el('div', 'walk')
  col.appendChild(walk)
  const left = el('div', 'walk-left')
  left.appendChild(el('div', 'pg-head', 'Follow one weight'))
  ui.walkDots = el('div', 'walk-dots')
  left.appendChild(ui.walkDots)
  walk.appendChild(left)
  ui.walkText = el('div', 'walk-text')
  walk.appendChild(ui.walkText)
  const btns = el('div', 'walk-btns')
  ui.walkBack = button('Back', '', () => walkTo(play.view.stage - 1), true)
  ui.walkNext = button('Start', 'play', () => walkTo(play.view.stage + 1))
  btns.appendChild(ui.walkBack)
  btns.appendChild(ui.walkNext)
  walk.appendChild(btns)
}

function buildOutputColumn(cols) {
  const ui = play.ui
  const col = el('div', 'pg-col pg-out')
  cols.appendChild(col)
  ui.outHead = el('div', 'pg-head', 'Output')
  col.appendChild(ui.outHead)
  const stats = el('div', 'pg-stats')
  col.appendChild(stats)
  ui.sLoss = stat('Loss')
  ui.sZero = stat('Answer-0 loss')
  ui.sRel = stat('Relative error')
  ui.sCorr = stat('Correlation')
  for (const s of [ui.sLoss, ui.sZero, ui.sRel, ui.sCorr]) stats.appendChild(s)
  ui.warn = el('div', 'pg-warn')
  col.appendChild(ui.warn)
  ui.chart = lineChart(col, {
    height: 170, numbers: false, yLog: true, xName: 'epoch',
    margin: { top: 14, right: 92, bottom: 26, left: 40 }, xTicks: 4
  })
  ui.chartHint = el('div', 'pg-hint', 'Press ' + icon('play') + ' to train')
  ui.chart.box.appendChild(ui.chartHint)

  const row = el('div', 'pg-guess')
  col.appendChild(row)
  const left = el('div', 'pg-guess-grid')
  left.appendChild(el('div', 'pg-label', 'Its guesses f(c)'))
  ui.guessGrid = weightGrid(left, {
    small: true, width: 96, height: 170,
    onHover: c => playHot(c), onPick: c => playFollow(c),
    card: c => cardRows('Guess for weight #' + c, [
      ['f(' + c + ')', play.pred ? fmt(play.pred[c], 4) : 'n/a'],
      ['should be', fmt(play.goal ? play.goal[c] : play.t.theta[c], 4)]
    ])
  })
  row.appendChild(left)
  ui.scatter = guessScatter(row, {
    onHover: c => playHot(c), onPick: c => playFollow(c)
  })

  // our saved result for the same experiment, so it can be seen without scrolling
  ui.saved = el('div', 'pg-saved')
  col.appendChild(ui.saved)
  const top = el('div', 'pg-saved-top')
  ui.saved.appendChild(top)
  ui.savedHead = el('span', 'pg-saved-head')
  top.appendChild(ui.savedHead)
  const more = el('button', 'pg-saved-more', 'Graphs ↓')
  more.addEventListener('click', () => {
    const y = document.getElementById('results').getBoundingClientRect().top + window.scrollY
    window.scrollTo({ top: y, behavior: 'smooth' })
  })
  top.appendChild(more)
  ui.savedText = el('div', 'pg-saved-text')
  ui.saved.appendChild(ui.savedText)
  ui.savedNumbers = el('div', 'pg-saved-numbers')
  ui.saved.appendChild(ui.savedNumbers)
}

// guess against the real weight, one dot per weight
function guessScatter(container, opts) {
  const size = 150
  const m = { l: 40, r: 62, t: 24, b: 34 }
  const box = el('div', 'pg-scatter')
  container.appendChild(box)
  const svg = d3.select(box).append('svg').attr('width', size + m.l + m.r).attr('height', size + m.t + m.b)
  const g = svg.append('g').attr('transform', 'translate(' + m.l + ',' + m.t + ')')
  const axes = g.append('g')
  const dots = g.append('g')
  const plot = {}
  plot.draw = function (real, guess) {
    let big = 0
    for (let k = 0; k < real.length; k++) big = Math.max(big, Math.abs(real[k]), Math.abs(guess[k]))
    const lim = niceMax(big)
    const x = d3.scaleLinear().domain([-lim, lim]).range([0, size])
    const y = d3.scaleLinear().domain([-lim, lim]).range([size, 0])
    axes.selectAll('*').remove()
    axes.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(4).tickSize(-size).tickFormat(''))
    axes.append('g').attr('class', 'grid').attr('transform', 'translate(0,' + size + ')')
      .call(d3.axisBottom(x).ticks(4).tickSize(-size).tickFormat(''))
    const short = v => v === 0 ? '0' : Math.abs(v) < 0.01 ? sciFormat(v) : (v < 0 ? '−' : '') + Math.abs(v)
    axes.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + size + ')')
      .call(d3.axisBottom(x).tickValues([-lim, 0, lim]).tickSizeOuter(0).tickFormat(short))
    axes.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues([-lim, 0, lim]).tickSize(0).tickPadding(6).tickFormat(short))
      .call(a => a.select('.domain').remove())
    axes.append('line').attr('x1', 0).attr('y1', size).attr('x2', size).attr('y2', 0)
      .attr('stroke', '#1d1d1f').attr('stroke-width', 1.2).attr('stroke-dasharray', '4 3')
    axes.append('text').attr('class', 'note-label').attr('x', size + 6).attr('y', 4).text('perfect')
    axes.append('line').attr('x1', 0).attr('x2', size).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', '#86868b')
    axes.append('text').attr('class', 'note-label').attr('x', size + 6).attr('y', y(0) + 4).text('answer 0')
    axes.append('text').attr('class', 'axis-label').attr('x', size / 2).attr('y', size + 30).attr('text-anchor', 'middle').text('should be →')
    axes.append('text').attr('class', 'axis-label').attr('x', -m.l + 2).attr('y', -12).text('↑ guess')
    const data = []
    for (let k = 0; k < real.length; k++) data.push(k)
    dots.selectAll('circle').data(data).join('circle')
      .attr('cx', k => x(real[k])).attr('cy', k => y(Math.max(-lim, Math.min(lim, guess[k])))).attr('r', 3.4)
      .on('mouseenter', (event, k) => {
        showCard(cardRows('Weight #' + k, [['should be', fmt(real[k], 4)], ['guess', fmt(guess[k], 4)]]), event)
        opts.onHover(k)
      })
      .on('mouseleave', () => {
        hideCard()
        opts.onHover(null)
      })
      .on('click', (event, k) => opts.onPick(k))
  }
  plot.mark = function (c) {
    dots.selectAll('circle').classed('sel', k => k === c)
  }
  return plot
}

// ---------- building and resetting the network ----------

function playReset() {
  const c = play.cfg
  clearInterval(play.repairTimer)
  play.t = makeToy({ addr: c.addr, layers: c.layers, width: c.width, act: c.act, init: c.init, alpha: c.alpha, seed: c.seed })
  play.goal = c.target === 'b' ? bWeights(play.t.n) : null
  play.tr = null
  playTrainer()
  play.epoch = 0
  play.hist = []
  play.broken = false
  play.damaged = null
  play.healthy = null
  play.ui.warn.innerHTML = ''
  play.ui.exactText.innerHTML = ''
  play.ui.repairText.innerHTML = ''
  playFloor()
  const ex = EXPERIMENTS.find(e => e.id === c.experiment)
  play.ui.note.innerHTML = ex.note.replace('{n}', play.t.n)
  play.ui.outHead.textContent = 'Output · ' + play.t.n + ' weights, live'
  playSaved()
  play.ui.thetaGrid.build(play.t)
  play.ui.guessGrid.build(play.t)
  play.view.build(play.t, play.t.theta, play.goal)
  if (play.view.stage > play.view.stages()) play.view.focus(0)
  playRecord()
  playDraw()
}

// a new trainer with the options from the menus. the weights stay as they are
function playTrainer() {
  const c = play.cfg
  const old = play.tr
  play.tr = makeToyTrainer(play.t, {
    optimizer: c.optimizer, lr: c.lr, batch: c.batch, loss: c.target === 'b' ? 'paper' : c.loss,
    beta: c.reg === 'kl' ? c.beta : 0, sigma: c.sigma, goal: play.goal
  })
  if (old && old.opt.name === c.optimizer) {
    play.tr.opt = old.opt
    play.tr.opt.lr = c.lr
  }
}

function changeShape(what, d) {
  const c = play.cfg
  const [lo, hi] = LIMITS[what]
  const v = Math.max(lo, Math.min(hi, c[what] + d))
  if (v === c[what]) return
  c[what] = v
  playPause()
  syncControls()
  playReset()
}

function pickExperiment(id) {
  const ex = EXPERIMENTS.find(e => e.id === id)
  playPause()
  play.cfg = Object.assign({}, PLAY_START, ex.set)
  play.cfg.experiment = id
  play.cfg.lr = DEFAULT_LR[play.cfg.optimizer]
  play.ui.experiment.set(id)
  play.view.focus(0)
  syncControls()
  playReset()
  if (ex.exact) makeExact()
  showPanel(id)
}

// put every menu back in line with play.cfg, and show only the controls that matter now
function syncControls() {
  const c = play.cfg
  const ui = play.ui
  for (const k of ['training', 'optimizer', 'lr', 'loss', 'act', 'reg', 'beta', 'target', 'init', 'batch', 'sigma', 'regenT']) ui[k].set(c[k])
  ui.alpha.input.value = c.alpha
  ui.alpha.update()
  if (c.target === 'b') c.training = 'gradient'
  ui.training.set(c.training)
  ui.training.enable(c.target !== 'b')
  const hill = c.training === 'hill'
  // hill-climbing, and regeneration with 0 epochs between, take no gradient steps
  const regenOnly = c.training === 'regen' && c.regenT === 0
  const noGrad = hill || regenOnly
  ui.optimizer.enable(!noGrad)
  ui.lr.enable(!noGrad)
  ui.loss.enable(!noGrad && c.target !== 'b')
  ui.reg.enable(!noGrad)
  ui.beta.enable(!noGrad && c.reg === 'kl')
  ui.batch.enable(!regenOnly)
  ui.hillBox.hidden = !hill
  ui.regenBox.hidden = c.training !== 'regen'
  ui.exactBox.hidden = c.layers !== 0 || c.target === 'b'
  ui.epoch.querySelector('.pg-label').textContent = c.training === 'regen' ? 'Generation' : 'Epoch'
  ui.dataText.innerHTML = c.target === 'b'
    ? 'Here the data is <b>another network’s weights</b>: B, our MNIST digit reader. Each square is one number it must print.'
    : 'Here the data is <b>the network’s own weights</b>. Each square is one weight, and weight #c is example c.'
}

// ---------- training ----------

// one epoch (or one generation) of the chosen training
function playEpoch() {
  const c = play.cfg
  if (c.training === 'regen') {
    for (let e = 0; e < c.regenT; e++) while (!toyTrainStep(play.tr)) {}
    toyRegenerate(play.t)
  } else if (c.training === 'hill') {
    while (!toyHillStep(play.tr)) {}
  } else {
    while (!toyTrainStep(play.tr)) {}
  }
  play.epoch += 1
}

function playFrame() {
  const now = performance.now()
  if (play.cfg.training === 'regen') {
    // slow on purpose, so each generation can be seen
    if (now - play.lastGen > 350) {
      play.lastGen = now
      playEpoch()
      playRecord()
    }
  } else {
    // epochs of these small networks are cheap, so run many per frame
    let k = 0
    while (k < 100 && performance.now() - now < 7) {
      playEpoch()
      playRecord()
      k++
      if (play.broken) break
    }
  }
  // big networks take longer to draw, so they are drawn a little less often
  if (play.broken || now - play.lastDraw > (play.t.n > 100 ? 120 : 80)) {
    play.lastDraw = now
    playDraw()
  }
  if (play.broken) {
    playPause()
    return false
  }
}

function playRun() {
  if (play.broken) return
  play.loop.start()
  play.ui.play.innerHTML = icon('pause')
  play.ui.play.classList.add('on')
}

function playPause() {
  if (!play.loop) return
  play.loop.stop()
  play.ui.play.innerHTML = icon('play')
  play.ui.play.classList.remove('on')
}

// every guess and the numbers on the right, for the weights as they are now
function playMeasure() {
  const t = play.t
  play.pred = toyPredictAll(t, t.theta)
  play.m = metrics(play.goal || t.theta, play.pred)
}

// remember the loss for the chart. old points get thinned out so the list stays short
function playRecord() {
  playMeasure()
  if (!isFinite(play.m.loss) || !isFinite(play.m.zero_loss) || play.m.loss > 1e30) play.broken = true
  play.hist.push([play.epoch, play.m.loss, play.m.zero_loss])
  if (play.hist.length > 400) play.hist = play.hist.filter((p, i) => i % 2 === 0 || i === play.hist.length - 1)
}

// ---------- drawing ----------

function playDraw() {
  const ui = play.ui
  const t = play.t
  const theta = t.theta
  const goal = play.goal || theta
  const m = play.m
  ui.epoch.querySelector('b').textContent = epochText(play.epoch)
  ui.sLoss.set(defaultFormat(m.loss))
  ui.sZero.set(defaultFormat(m.zero_loss))
  ui.sRel.set(defaultFormat(m.rel_loss))
  ui.sCorr.set(isFinite(m.corr) ? m.corr.toFixed(2) : 'n/a')
  if (play.broken) {
    ui.warn.innerHTML = status(false, 'The weights blew up. Pick a smaller learning rate, then press ⟲.')
  }

  const good = play.hist.filter(p => p[1] > 0 && p[2] > 0 && isFinite(p[1]) && isFinite(p[2]))
  // with no hidden layer, the least loss any weights of this size can have at this α
  const floorOn = play.floor !== null && play.floor >= 1e-12
  let lo = Infinity
  let hi = 0
  for (const p of good) {
    lo = Math.min(lo, p[1], p[2], floorOn ? play.floor * p[2] : Infinity)
    hi = Math.max(hi, p[1], p[2])
  }
  if (good.length) {
    ui.chart.opts.yDomain = [Math.pow(10, Math.floor(Math.log10(lo))), Math.pow(10, Math.ceil(Math.log10(hi) + 0.001))]
    ui.chart.opts.xDomain = [0, Math.max(10, play.epoch)]
  }
  ui.chartHint.hidden = play.hist.length > 1
  if (play.hist.length < 2) good.length = 0
  ui.chart.update([
    { id: 'loss', label: 'Loss', color: '#1d1d1f', values: good.map(p => [p[0], p[1]]) },
    { id: 'zero', label: 'Answer 0', color: '#86868b', dashed: true, width: play.cfg.experiment === 'catch' ? 3 : 1.5, values: good.map(p => [p[0], p[2]]) },
    { id: 'best', label: 'Best possible', color: '#257de0', dashed: true, width: 1.5, showValue: false, values: floorOn ? good.map(p => [p[0], play.floor * p[2]]) : [] }
  ])

  let big = 0
  for (let k = 0; k < t.n; k++) big = Math.max(big, Math.abs(goal[k]))
  const max = niceMax(big)
  ui.thetaGrid.draw(goal, max)
  ui.guessGrid.draw(play.pred, max)
  ui.dataLegend.innerHTML = legendBar(max)
  ui.thetaGrid.broken(play.damaged)
  ui.scatter.draw(goal, play.pred)
  play.view.update(theta, play.pred, play.goal)
  markFollowed()
  if (play.cfg.training === 'hill') {
    ui.hillText.innerHTML = 'Kept <b>' + fmtNum(play.tr.kept) + '</b> of ' + fmtNum(play.tr.tried) + ' tries'
  }
  walkShow()
}

function markFollowed() {
  const c = play.view.c
  play.ui.thetaGrid.mark(c)
  play.ui.guessGrid.mark(c)
  play.ui.scatter.mark(c)
}

function playHot(c) {
  play.view.hot(c)
  play.ui.thetaGrid.hot(c)
  play.ui.guessGrid.hot(c)
}

function playFollow(c) {
  play.view.select(c)
  markFollowed()
  if (play.view.stage === 0) walkTo(1)
  else walkShow()
}

// ---------- the walk-through under the network ----------

function walkTo(stage) {
  const last = play.view.stages()
  if (stage > last) stage = 0
  if (stage < 0) stage = 0
  play.view.focus(stage)
  walkShow()
}

function walkShow() {
  const ui = play.ui
  const v = play.view
  const last = v.stages()
  let dots = ''
  for (let s = 1; s <= last; s++) dots += '<i class="' + (s === v.stage ? 'on' : s < v.stage ? 'done' : '') + '"></i>'
  ui.walkDots.innerHTML = dots
  ui.walkText.innerHTML = walkCaption()
  ui.walkBack.disabled = v.stage === 0
  if (v.stage === 0) setButton(ui.walkNext, 'Start', 'play')
  else if (v.stage === last) setButton(ui.walkNext, 'Done', 'check')
  else setButton(ui.walkNext, 'Next', '')
}

function walkCaption() {
  const v = play.view
  const t = play.t
  const s = v.stage
  const c = v.c
  const theta = t.theta
  const L = t.sizes.length
  const act = actName(t.act)
  if (s === 0) return 'Every wire is one weight. <b>Click a wire</b>, or a square under Data, and follow it through the network step by step.'
  const info = weightInfo(t, c)
  const target = play.goal ? play.goal[c] : theta[c]
  if (s === 1) {
    return '<b>Weight #' + c + '</b> is this wire, from ' + nodeName(t, info.layer, info.from) + ' to ' + nodeName(t, info.layer + 1, info.to) +
      '. Its value is <b>' + fmt(theta[c], 3) + '</b>. ' + (play.goal
      ? 'The network has to print B’s weight #' + c + ', which is ' + fmt(target, 3) + '.'
      : 'When we ask the network for weight #' + c + ', it has to print this number.')
  }
  if (s === 2) {
    return 'To ask for weight #' + c + ', the input is <b>' + t.n + ' numbers: all 0, and a single 1 at position ' + c + '</b>. This is called a one-hot code.'
  }
  if (s === 3) {
    return 'The 1 picks <b>row ' + c + ' of a fixed random table P</b>: ' + t.addr + ' numbers that work as the address of weight #' + c +
      '. P is random and is never trained.' + (act ? ' Each number then goes through ' + act + '.' : '')
  }
  if (s < L + 3) {
    const l = s - 3
    if (l === L - 1) {
      return 'The output multiplies each wire by the number it carries and adds them up: <b>' +
        neuronFormula(t, theta, v.buf, l, 0) + '</b>. That is the guess f(' + c + ').'
    }
    return '<b>Layer ' + l + '</b>: each neuron multiplies its wires by the numbers coming in, adds them up' + (act ? ' and applies ' + act : '') +
      '. Neuron 1 gives <b>' + neuronFormula(t, theta, v.buf, l, 0) + '</b>.'
  }
  const err = (v.f - target) * (v.f - target)
  return 'Guess ' + fmt(v.f, 3) + ', should be ' + fmt(target, 3) + ': <b>error² = ' + defaultFormat(err) + '</b>. The loss adds this up for all ' +
    t.n + ' weights, and training moves the wires to shrink it.' + (play.goal ? '' : ' But the wires are the answers too, so the target moves.')
}

// ---------- the exact quine and self-repair (no hidden layers) ----------

// with no hidden layer: the best relative error any weights can have at this α.
// it is 0 only at an exact α (below 1e-12 is 0 up to rounding)
function playFloor() {
  const c = play.cfg
  play.floor = c.layers === 0 && c.target !== 'b' ? toyFloor(play.t) : null
  const text = play.ui.floorText
  if (play.floor === null) text.innerHTML = ''
  else if (play.floor < 1e-12) text.innerHTML = 'Best possible relative error at this α: <b>0</b>. An exact quine exists here.'
  else text.innerHTML = 'Best possible relative error at this α: <b>' + defaultFormat(play.floor) + '</b>'
}

function makeExact() {
  const t = play.t
  const a = toyMakeExact(t)
  if (a === null) {
    play.ui.exactText.innerHTML = status(false, 'No exact α found for these addresses. Try new ones.')
    return
  }
  play.cfg.alpha = a
  play.ui.alpha.input.value = a
  play.ui.alpha.update()
  playFloor()
  play.ui.exactText.innerHTML = status(true, 'α = ' + a.toFixed(6) + ': S w = w exactly')
  play.damaged = null
  playRecord()
  playDraw()
}

function breakWeights() {
  playPause()
  const t = play.t
  const k = Math.min(Number(play.ui.damage.input.value), t.n - 1)
  play.healthy = t.theta.slice()
  play.damaged = toyDamage(t, k, play.damageSeed++)
  play.ui.repairText.innerHTML = k + ' weight' + (k > 1 ? 's' : '') + ' broken. Now press Repair.'
  playRecord()
  playDraw()
}

// replace the broken weights with the network's own guesses, a few times a second, until they stop changing
function repairWeights() {
  if (!play.damaged) {
    play.ui.repairText.innerHTML = 'Break some weights first.'
    return
  }
  playPause()
  const t = play.t
  const list = play.damaged
  let round = 0
  clearInterval(play.repairTimer)
  play.repairTimer = setInterval(() => {
    for (let r = 0; r < 6; r++) toyRepairRound(t, list)
    round += 6
    let off = 0
    let size = 0
    for (let k = 0; k < t.n; k++) {
      off = Math.max(off, Math.abs(t.theta[k] - play.healthy[k]))
      size = Math.max(size, Math.abs(play.healthy[k]))
    }
    const healed = off < 1e-4 * size
    play.ui.repairText.innerHTML = healed
      ? status(true, 'Healed in ' + round + ' round' + (round > 1 ? 's' : ''))
      : 'Round ' + round + ': still off by ' + defaultFormat(off)
    if (healed || round >= 600) {
      clearInterval(play.repairTimer)
      if (healed) play.damaged = null
      else play.ui.repairText.innerHTML = status(false, 'Not healed after 600 rounds. Too many weights were broken.')
    }
    playRecord()
    playDraw()
  }, 60)
}

// ---------- the saved results at the paper's size, under the playground ----------

function showPanel(id) {
  const box = document.getElementById('panelBody')
  if (!box || typeof PANELS === 'undefined') return
  if (play.panel && play.panel.leave) play.panel.leave()
  box.innerHTML = ''
  play.panel = PANELS[id] ? PANELS[id](box) : null
}

// the box under the output: what our saved runs found for the same experiment.
// The playground's network is small, so it often does better than the paper's big one.
function playSaved() {
  const c = play.cfg
  const lastOf = r => r.loss.length - 1
  const b = v => '<b>' + v + '</b>'
  let head = 'At the paper’s size · 20,100 weights'
  let text = ''
  let numbers = ''
  if (c.experiment === 'explore') {
    const r = RUNS.adamax_long
    const k = lastOf(r)
    text = 'It ends up answering about 0.'
    numbers = 'Relative error ' + b(r.rel_loss[k].toFixed(2)) + ' · correlation ' + b(r.corr[k].toFixed(2))
  } else if (c.experiment === 'gradients') {
    const r = RUNS.opt[c.optimizer]
    const k = lastOf(r)
    const name = OPTIONS.optimizer.find(o => o[0] === c.optimizer)[1]
    text = 'Adamax is lowest, RMSprop blows up.'
    numbers = name + ', ' + r.epoch[k] + ' epochs: loss ' + b(defaultFormat(r.loss[k])) +
      ' · answer 0: ' + b(defaultFormat(r.loss[k] / r.rel_loss[k]))
  } else if (c.experiment === 'hill') {
    const r = RUNS.hill_scratch
    const k = lastOf(r)
    text = 'Random nudges get stuck near answering 0.'
    numbers = 'Relative error ' + b(r.rel_loss[k].toFixed(2)) + ' · correlation ' + b(r.corr[k].toFixed(2))
  } else if (c.experiment === 'regen' && c.regenT === 0) {
    const r = RUNS.regen_T0
    let top = 0
    for (let i = 0; i < r.loss.length; i++) if (r.loss[i] !== null) top = i
    text = 'With no training in between, it blows up.'
    numbers = '0 epochs between: overflows at generation ' + b(top + 1)
  } else if (c.experiment === 'regen') {
    const r = RUNS.regen_T1
    const k = lastOf(r)
    text = 'It settles right at the answer-0 loss.'
    numbers = '1 epoch between: loss ' + b(defaultFormat(r.loss[k])) + ' · answer 0: ' + b(defaultFormat(r.loss[k] / r.rel_loss[k]))
  } else if (c.experiment === 'catch') {
    const r = RUNS.opt.adamax
    const k = lastOf(r)
    text = 'Almost the same as answering 0.'
    numbers = 'Loss ' + b(defaultFormat(r.loss[k])) + ' · answer 0: ' + b(defaultFormat(r.loss[k] / r.rel_loss[k])) +
      ' · correlation ' + b(r.corr[k].toFixed(2))
  } else if (c.experiment === 'fixes') {
    const r = RUNS.init['lecun_0.1'].adamax
    const k = lastOf(r)
    text = 'They help a little. Neither makes a copy.'
    numbers = 'Best, a LeCun start: ' + b(((1 - r.rel_loss[k]) * 100).toFixed(0) + '%') + ' better than answering 0'
  } else if (c.experiment === 'exact') {
    const control = RUNS.onelayer['10_control_relative']
    const exact = RUNS.onelayer['10_exact_relative']
    head = 'One layer, 10 weights · saved'
    text = 'Only the exact α gives an exact copy.'
    numbers = 'Relative error ' + b(control.rel_loss[lastOf(control)].toFixed(2)) + ' at α = 0.1, ' +
      b(exact.rel_loss[lastOf(exact)].toFixed(8)) + ' at exact α'
  } else if (c.experiment === 'repair') {
    head = 'One layer, 100 weights · tested below'
    text = 'A real quine can heal itself.'
    numbers = 'Small damage heals exactly, too much does not.'
  } else if (c.experiment === 'copy') {
    const acc = h => (h.accuracy[h.accuracy.length - 1] * 100).toFixed(1) + '%'
    head = 'Network A copying B · saved'
    text = 'A smaller learning rate makes it work.'
    numbers = 'Rebuilt B: ' + b(acc(COPIER.copies['0.002'])) + ' at 0.002, ' + b(acc(COPIER.copies['0.0005'])) + ' at 0.0005'
  }
  play.ui.savedHead.innerHTML = head
  play.ui.savedText.innerHTML = text
  play.ui.savedNumbers.innerHTML = numbers
}
