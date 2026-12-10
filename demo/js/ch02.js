// Chapter 2: the idea on a tiny network. Ask for weight c, and it should answer with weight c.
// The picture is the same one the playground uses, so it looks familiar later.

chapter(2, {
  init(stage) {
    this.stage = stage
    this.t = makeToy({ addr: 3, layers: 1, width: 3, seed: 3 })
    this.view = netView(document.getElementById('ideaNet'), {
      fixed: true,
      height: 380,
      gap: 80,
      onPick: c => this.pick(c),
      onShape: () => {}
    })
    this.view.c = 7
    this.view.build(this.t, this.t.theta)
    this.pick(7)
  },

  step(n) {
    showScene(this.stage, 'idea')
    this.view.focus([0, 3, this.view.stages()][n - 1])
  },

  pick(c) {
    const pred = toyPredictAll(this.t, this.t.theta)
    this.view.update(this.t.theta, pred)
    this.view.select(c)
    document.getElementById('ideaCaption').innerHTML = '<span class="live-tag">Live</span>A tiny quine with ' + this.t.n +
      ' weights. Weight #' + c + ' is <b>' + fmt(this.t.theta[c], 3) + '</b>, the untrained network guesses <b>' +
      fmt(pred[c], 3) + '</b>. Click any wire.'
  }
})
