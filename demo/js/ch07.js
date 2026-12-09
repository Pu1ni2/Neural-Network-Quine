// Chapter 7: the fixes we tried, a KL term and LeCun initialization.

chapter(7, {
  init(stage) {
    this.stage = stage
    this.net = paperQuine()
    const last = (h, k) => h[k][h[k].length - 1]
    const betas = ['0', '0.001', '0.01', '0.1', '1', '10']
    const runs = betas.map(b => b === '0' ? RUNS.adamax_long : RUNS.beta[b].adamax)
    const tickFormat = i => 'β ' + betas[i]
    const box = document.getElementById('betaCharts')
    const relChart = lineChart(box, {
      title: 'Relative loss: lower is better', sub: '1.0 = no better than answering 0',
      height: 330, xDomain: [-0.3, 5.3], yDomain: [0.8, 2], yFormat: d3.format('.1f'), xName: 'β', margin: { right: 70, left: 44 }, numbers: false
    })
    relChart.opts.xTickValues = [0, 1, 2, 3, 4, 5]
    relChart.opts.xTickFormat = tickFormat
    relChart.update([{ id: 'rel', label: '', color: '#257de0', values: runs.map((h, i) => [i, last(h, 'rel_loss')]), dots: true, end: false }],
      { lines: [{ y: 1, label: 'answer 0' }] })
    const corrChart = lineChart(box, {
      title: 'Correlation of guesses and weights', sub: '0 = no relation, 1 = perfect copy',
      height: 330, xDomain: [-0.3, 5.3], yDomain: [0, 0.3], yFormat: d3.format('.2f'), xName: 'β', margin: { right: 30, left: 44 }, numbers: false
    })
    corrChart.opts.xTickValues = [0, 1, 2, 3, 4, 5]
    corrChart.opts.xTickFormat = tickFormat
    corrChart.update([{ id: 'corr', label: '', color: '#f47230', values: runs.map((h, i) => [i, last(h, 'corr')]), dots: true, end: false }])
    this.betaCaption = 'Our saved runs: Adamax for 100 epochs with the KL term, for each β'

    const lecunBox = document.getElementById('lecunCharts')
    const def = RUNS.adamax_long
    const lec = RUNS.init['lecun_0.1'].adamax
    const rel2 = lineChart(lecunBox, {
      title: 'Relative loss, log scale', sub: 'LeCun starts far worse (7.7), then ends below 1',
      height: 330, yLog: true, xDomain: [0, 100], yDomain: [0.8, 2], yTicks: [0.8, 1, 1.2, 1.5, 2], yFormat: d3.format('.1f'),
      xName: 'epoch', xLabel: 'epoch', margin: { right: 110, left: 44 }
    })
    rel2.update([
      { id: 'd', label: 'paper start', color: '#86868b', values: points(def, 'rel_loss') },
      { id: 'l', label: 'LeCun start', color: '#257de0', values: points(lec, 'rel_loss') }
    ], { lines: [{ y: 1, label: '' }] })
    const corr2 = lineChart(lecunBox, {
      title: 'Correlation', sub: 'how much the guesses follow the weights',
      height: 330, xDomain: [0, 100], yDomain: [-0.05, 0.4], yFormat: d3.format('.1f'), xName: 'epoch', xLabel: 'epoch', margin: { right: 110, left: 44 }
    })
    corr2.update([
      { id: 'd', label: 'paper start', color: '#86868b', values: points(def, 'corr') },
      { id: 'l', label: 'LeCun start', color: '#257de0', values: points(lec, 'corr') }
    ])
    this.scatter = scatterPlot(document.getElementById('lecunScatter'), { size: 440, color: 'rgba(37, 125, 224, 0.22)' })
  },

  step(n) {
    showScene(this.stage, ['beta', 'beta', 'lecun', 'lecunScatter'][n - 1])
    document.getElementById('betaCaption').innerHTML = this.betaCaption
    if (n === 4 && !this.scatterDone) {
      this.scatterDone = true
      const theta = decodeFloats(WEIGHTS.lecun100)
      const pred = predictAll(this.net, theta)
      const m = metrics(theta, pred)
      this.scatter.draw(theta, pred, 0.3, { label: 'correlation ' + m.corr.toFixed(2) + ', relative loss ' + m.rel_loss.toFixed(3) })
    }
  }
})
