// The scrolling story: which step is on screen, keyboard keys, chapter dots, and errors.
// Each chapter file calls chapter(number, { init, step, leave }).

const chapters = {}
let activeChapter = null
let activeStep = null

function chapter(id, def) {
  chapters[id] = def
}

// any error shows up in a red banner, so nothing can fail quietly during the demo
function showError(message) {
  const box = document.getElementById('error')
  box.textContent = 'Something broke: ' + message
  box.hidden = false
}
window.addEventListener('error', e => showError(e.message))
window.addEventListener('unhandledrejection', e => showError(String(e.reason)))

// ---------- small helpers the chapters use ----------

const ICONS = {
  play: '<path d="M5 3.5v9l8-4.5z" fill="currentColor" stroke="none"/>',
  pause: '<path d="M5 3.5v9M11 3.5v9" stroke-width="2.2"/>',
  step: '<path d="M4 3.5v9l6.5-4.5zM12.5 3.5v9" fill="currentColor"/>',
  reset: '<path d="M3 8a5 5 0 1 0 1.6-3.7"/><path d="M3 2.5v3h3"/>',
  pointer: '<path d="M4 2.5l8 5.5-3.6.8 2.2 4.2-1.6.8-2.2-4.2L4 12z" fill="currentColor" stroke="none"/>',
  check: '<circle cx="8" cy="8" r="6.5"/><path d="M5 8.2l2 2 4-4.4"/>',
  alert: '<circle cx="8" cy="8" r="6.5"/><path d="M8 4.5v4.2M8 11v.2"/>',
  bolt: '<path d="M9 1.5L3.5 9H8l-1 5.5L12.5 7H8z" fill="currentColor" stroke="none"/>',
  repair: '<path d="M10.5 2.5a3 3 0 0 0-3.9 3.9L2.5 10.5l3 3 4.1-4.1a3 3 0 0 0 3.9-3.9l-2 2-1.8-.3-.3-1.8z"/>'
}

function icon(name) {
  return '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" ' +
    'stroke-linecap="round" stroke-linejoin="round">' + ICONS[name] + '</svg>'
}

function el(tag, className, html) {
  const e = document.createElement(tag)
  if (className) e.className = className
  if (html !== undefined) e.innerHTML = html
  return e
}

function button(label, iconName, onClick, light) {
  const b = el('button', 'btn' + (light ? ' light' : ''), (iconName ? icon(iconName) : '') + '<span>' + label + '</span>')
  b.addEventListener('click', onClick)
  return b
}

function setButton(b, label, iconName) {
  b.innerHTML = (iconName ? icon(iconName) : '') + '<span>' + label + '</span>'
}

// a segmented control. options is a list of [value, label, color?]
function segmented(options, value, onChange) {
  const box = el('div', 'seg')
  for (const [v, label, color] of options) {
    const b = el('button', v === value ? 'on' : '', (color ? '<i style="background:' + color + '"></i>' : '') + label)
    b.addEventListener('click', () => {
      for (const other of box.children) other.classList.remove('on')
      b.classList.add('on')
      onChange(v)
    })
    box.appendChild(b)
  }
  return box
}

// a labelled slider. format turns the value into text
function slider(label, min, max, stepSize, value, format, onInput) {
  const box = el('label', 'field')
  box.innerHTML = '<span>' + label + '</span>'
  const input = el('input')
  input.type = 'range'
  input.min = min
  input.max = max
  input.step = stepSize
  input.value = value
  const out = el('output')
  function update() {
    const v = Number(input.value)
    out.textContent = format(v)
    input.style.setProperty('--fill-to', ((v - min) / (max - min) * 100) + '%')
  }
  input.addEventListener('input', () => {
    update()
    onInput(Number(input.value))
  })
  update()
  box.appendChild(input)
  box.appendChild(out)
  box.input = input
  box.update = update
  return box
}

function stat(label) {
  const box = el('div', 'stat', '<div class="label">' + label + '</div><div class="value">&ndash;</div>')
  box.set = html => { box.querySelector('.value').innerHTML = html }
  return box
}

function status(good, text) {
  return '<span class="status ' + (good ? 'good' : 'bad') + '">' + icon(good ? 'check' : 'alert') + text + '</span>'
}

function showScene(stage, name) {
  for (const s of stage.querySelectorAll('.scene')) s.classList.toggle('on', s.dataset.scene === name)
}

// numbers in the text: 0.0423 -> "+0.0423"
function fmt(v, digits) {
  if (v === null || v === undefined || !isFinite(v)) return 'n/a'
  digits = digits === undefined ? 3 : digits
  return (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(digits)
}

function fmtNum(v, digits) {
  if (v === null || v === undefined || !isFinite(v)) return 'n/a'
  if (Math.abs(v) >= 1e5) return sciFormat(v)
  return v.toLocaleString('en-US', { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 })
}

// a loop that runs fn every frame until fn returns false or stop() is called
function makeLoop(fn) {
  let running = false
  function frame() {
    if (!running) return
    if (fn() === false) {
      running = false
      return
    }
    requestAnimationFrame(frame)
  }
  return {
    start() {
      if (running) return
      running = true
      requestAnimationFrame(frame)
    },
    stop() { running = false },
    get running() { return running }
  }
}

// ---------- hover card ----------

function showCard(html, event) {
  const card = document.getElementById('card')
  card.innerHTML = html
  card.classList.add('on')
  const w = card.offsetWidth
  const h = card.offsetHeight
  let x = event.clientX + 16
  let y = event.clientY + 16
  if (x + w > window.innerWidth - 8) x = event.clientX - w - 16
  if (y + h > window.innerHeight - 8) y = event.clientY - h - 16
  card.style.left = x + 'px'
  card.style.top = y + 'px'
}

function hideCard() {
  document.getElementById('card').classList.remove('on')
}

function cardRows(title, rows, formula) {
  let html = '<div class="t">' + title + '</div>'
  for (const [k, v] of rows) html += '<div class="row"><span>' + k + '</span><span>' + v + '</span></div>'
  if (formula) html += '<div class="f">' + formula + '</div>'
  return html
}

// ---------- the story ----------

function chapterOf(step) {
  return Number(step.closest('.chapter').dataset.chapter)
}

function stepNumber(step) {
  return Array.from(step.parentNode.children).indexOf(step) + 1
}

function ensureInit(id) {
  const ch = chapters[id]
  if (!ch || ch.ready) return
  ch.ready = true
  ch.stage = document.getElementById('stage' + id)
  if (ch.init) ch.init(ch.stage)
}

function leaveChapter() {
  if (activeChapter !== null && chapters[activeChapter] && chapters[activeChapter].leave) {
    chapters[activeChapter].leave()
  }
  activeChapter = null
}

function setStep(step) {
  if (step === activeStep) return
  activeStep = step
  for (const s of document.querySelectorAll('.step.on')) s.classList.remove('on')
  step.classList.add('on')
  const id = chapterOf(step)
  if (activeChapter !== id) leaveChapter()
  activeChapter = id
  ensureInit(id)
  if (chapters[id] && chapters[id].step) chapters[id].step(stepNumber(step))
  if (history.replaceState) history.replaceState(null, '', '#' + step.id)
}

// where the page should scroll to for each "slide": the openers, each step in the middle,
// and the playground parts (.stop) at their top
function stops() {
  const list = []
  for (const s of document.querySelectorAll('.opener, .step, .stop')) {
    const top = s.getBoundingClientRect().top + window.scrollY
    if (s.id === 'top') list.push({ el: s, y: 0 })
    else if (s.classList.contains('opener')) list.push({ el: s, y: top + window.innerHeight * 0.3 })
    else if (s.classList.contains('stop')) list.push({ el: s, y: top })
    else list.push({ el: s, y: top + s.offsetHeight / 2 - window.innerHeight / 2 - 24 })
  }
  return list
}

let pendingY = null
let pendingTime = 0

function go(direction) {
  const now = performance.now()
  const from = pendingY !== null && now - pendingTime < 700 ? pendingY : window.scrollY
  const list = stops()
  let target = null
  if (direction > 0) {
    for (const s of list) if (s.y > from + 8) { target = s; break }
  } else {
    for (let i = list.length - 1; i >= 0; i--) if (list[i].y < from - 8) { target = list[i]; break }
  }
  if (!target) return
  pendingY = target.y
  pendingTime = now
  window.scrollTo({ top: target.y, behavior: 'smooth' })
}

function onKey(e) {
  const tag = e.target.tagName
  if (tag === 'TEXTAREA' || tag === 'SELECT' || (tag === 'INPUT' && e.target.type === 'text')) return
  if (e.target.type === 'range' && e.target.dataset.keys === 'on') return
  if (e.metaKey || e.ctrlKey || e.altKey) return
  if (e.key === ' ' || e.key === 'ArrowRight' || e.key === 'PageDown') {
    e.preventDefault()
    go(e.shiftKey && e.key === ' ' ? -1 : 1)
  } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
    e.preventDefault()
    go(-1)
  }
}

// a mouse click leaves focus on the control, so Space would press it again. give focus back
function onPointerUp() {
  setTimeout(() => {
    const a = document.activeElement
    if (a && (a.tagName === 'BUTTON' || a.type === 'range')) a.blur()
  }, 0)
}

function buildDots() {
  const nav = document.getElementById('dots')
  const parts = {}
  for (const op of document.querySelectorAll('.opener[data-chapter]')) {
    const part = op.dataset.part
    if (!parts[part]) {
      parts[part] = el('div', 'part', '<span class="part-name">' + part + '</span>')
      nav.appendChild(parts[part])
    }
    const dot = el('button', 'dot')
    dot.dataset.name = op.dataset.chapter + ' · ' + op.dataset.name
    dot.dataset.chapter = op.dataset.chapter
    dot.setAttribute('aria-label', 'Chapter ' + dot.dataset.name)
    dot.addEventListener('click', () => {
      const top = op.getBoundingClientRect().top + window.scrollY
      window.scrollTo({ top: top + window.innerHeight * 0.3, behavior: 'smooth' })
    })
    parts[part].appendChild(dot)
  }
}

function legends() {
  for (const box of document.querySelectorAll('[data-legend]')) {
    const max = Number(box.dataset.legend)
    const stops = []
    for (let i = 0; i <= 10; i++) stops.push(divergingColor((i / 10) * 2 - 1, 1))
    box.innerHTML = '<span>&minus;' + max + '</span><span class="bar" style="background:linear-gradient(to right,' +
      stops.join(',') + ')"></span><span>+' + max + '</span>'
  }
}

let ticking = false

function onScroll() {
  if (ticking) return
  ticking = true
  requestAnimationFrame(() => {
    ticking = false
    const y = window.scrollY
    const vh = window.innerHeight
    let dark = false
    let current = null
    for (const op of document.querySelectorAll('.opener')) {
      const top = op.offsetTop
      const h = op.offsetHeight
      if (top < y + vh && top + h > y) {
        const p = Math.min(1, Math.max(0, (y - top) / (h - vh)))
        op.querySelector('.hold').style.setProperty('--p', p.toFixed(3))
      }
      if (top <= y + 24 && top + h > y + 24) dark = true
      if (op.dataset.chapter && top <= y + vh / 2) current = Number(op.dataset.chapter)
    }
    document.body.classList.toggle('on-dark', dark)
    for (const d of document.querySelectorAll('.dot')) {
      const n = Number(d.dataset.chapter)
      d.classList.toggle('on', n === current)
      d.classList.toggle('done', current !== null && n < current)
    }
    const total = document.documentElement.scrollHeight - vh
    document.getElementById('progress').style.width = (total > 0 ? y / total * 100 : 0) + '%'

    // stop live training when its chapter is off screen
    if (activeChapter !== null) {
      const section = document.querySelector('.chapter[data-chapter="' + activeChapter + '"]')
      const r = section.getBoundingClientRect()
      if (r.bottom < vh * 0.3 || r.top > vh * 0.7) {
        leaveChapter()
        activeStep = null
        for (const s of document.querySelectorAll('.step.on')) s.classList.remove('on')
      }
    }
    // get the next chapters ready a little before they are needed
    for (const section of document.querySelectorAll('.chapter')) {
      const r = section.getBoundingClientRect()
      if (r.top < vh * 2.2 && r.bottom > -vh) ensureInit(Number(section.dataset.chapter))
    }
  })
}

function startStory() {
  for (const k of document.querySelectorAll('[data-icon]')) {
    k.insertAdjacentHTML('afterbegin', icon(k.dataset.icon))
  }
  legends()
  buildDots()

  const watcher = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting) setStep(e.target)
  }, { rootMargin: '-48% 0px -48% 0px' })
  for (const s of document.querySelectorAll('.step')) watcher.observe(s)

  window.addEventListener('scroll', onScroll, { passive: true })
  window.addEventListener('resize', onScroll)
  window.addEventListener('keydown', onKey)
  window.addEventListener('pointerup', onPointerUp)

  // open at a step from the address, like index.html#s3-2
  const target = location.hash && document.getElementById(location.hash.slice(1))
  if (target) {
    const s = stops().find(x => x.el === target)
    if (s) window.scrollTo(0, s.y)
    if (target.classList.contains('step')) setStep(target)
  }
  onScroll()
}
