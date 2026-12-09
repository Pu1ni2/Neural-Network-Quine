// Chapter 11: what the paper claimed, what our runs found, and who did what.

// [group, question, paper, ours, kind, label]. group 1 = the paper's experiments, 2 = what we found
const SUMMARY = [
  [1, 'Best optimizer', 'Adamax', 'Adamax, 28.4 after 30 epochs', 'same', 'Same'],
  [1, 'RMSprop', 'blows up', 'blows up, 757 after 30 epochs', 'same', 'Same'],
  [1, 'Adamax, 100 epochs', '90.16 → 32.10', '124.7 → 27.1', 'same', 'Same trend'],
  [1, 'Regeneration, T = 1', '0.86', '1.01', 'same', 'Close'],
  [1, 'Regeneration, T = 0', 'collapses to 0', 'grows until it overflows', 'differs', 'Different'],
  [1, 'Hill-climbing after SGD', 'improves it', 'makes it worse, 65.0 → 67.1', 'differs', 'Different'],
  [2, 'Does it copy itself?', 'yes', 'no: its loss is the answer-0 loss, corr 0.06', 'differs', 'Different'],
  [2, 'Best fix of the paper\'s design', '', 'LeCun start: 10% better than 0, corr 0.31', 'new', 'Ours'],
  [2, 'Exact quine, one layer', '', 'right α and relative loss: error 2 × 10⁻⁶', 'new', 'Ours'],
  [2, 'Self-repair', '', 'small damage heals exactly', 'new', 'Ours'],
  [2, 'Copying another network', 'future work', 'rebuilt B gets 92.7% (B itself 94.4%)', 'new', 'Ours']
]

const TEAM = [
  ['Armita KazemiNajafabadi', 'The written report.', 'Overleaf'],
  ['Sai Punith Kolla', 'Copying another network, self-repair, and this interactive demo.', 'replicate-other/ · demo/'],
  ['Vadym Matviichuk', 'The paper replication and the audit that found the answer-0 cheat. The relative loss and the exact one-layer quine.', 'vanilla/ · vanilla-experiments/']
]

chapter(11, {
  init(stage) {
    this.stage = stage
    let html = '<table class="summary-table"><tr><th></th><th>Paper</th><th>Our runs</th><th></th></tr>'
    let group = 0
    for (const [g, question, paper, ours, kind, label] of SUMMARY) {
      if (g !== group) {
        group = g
        html += '<tr class="group-row" data-group="' + g + '"><td colspan="4">' + (g === 1 ? 'The paper\'s experiments' : 'What the network really learns') + '</td></tr>'
      }
      const mark = kind === 'new' ? '<span class="tag">' + label + '</span>' : status(kind === 'same', label)
      html += '<tr data-group="' + g + '"><td class="q">' + question + '</td><td>' + (paper || '<span class="soft">&ndash;</span>') +
        '</td><td>' + ours + '</td><td class="mark">' + mark + '</td></tr>'
    }
    html += '</table>'
    document.getElementById('summary').innerHTML = html
    let team = '<div class="team">'
    for (const [name, what, where] of TEAM) {
      team += '<div class="member"><div class="member-name">' + name + '</div><p>' + what + '</p><code>' + where + '</code></div>'
    }
    team += '</div><div class="team-foot">Chang &amp; Lipson, <i>Neural Network Quine</i>, ALIFE 2018 &middot; CS 7150, Northeastern University</div>'
    document.getElementById('team').innerHTML = team
  },

  step(n) {
    showScene(this.stage, n === 3 ? 'team' : 'summary')
    for (const row of this.stage.querySelectorAll('.summary-table tr[data-group]')) {
      row.classList.toggle('dim', Number(row.dataset.group) !== n)
    }
  }
})
