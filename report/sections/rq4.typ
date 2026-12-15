#import "../lib.typ": *

= RQ4: Paying back the cost of summarisation <rq4>

For each summary strategy we computed $Delta E(T)$, the difference between its cumulative energy and that of cached full history after turn $T$. A summary call is assigned to the turn it precedes. We count a strategy as having paid back its cost at the first turn after its first summary call from which $Delta E(T)$ stays negative until the end of the observed conversation. This condition separates a real payback from early differences between independent runs.

#let rq4-plot = {
  let chart-series = (
    ("full", "True", [Full history, cache on], rgb("#20496a")),
    ("batch", "True", [Batch, cache on], rgb("#b36223")),
    ("batch", "False", [Batch, cache off], rgb("#b36223")),
    ("rolling", "True", [Rolling, cache on], rgb("#6b488e")),
    ("rolling", "False", [Rolling, cache off], rgb("#6b488e")),
  )
  let chart-stroke(flag, color) = (
    paint: color, thickness: 1.15pt, dash: if flag == "True" { none } else { "dashed" },
  )
  let chart-left = 13mm
  let chart-top = 8mm
  let chart-width = 131mm
  let chart-height = 65mm
  let x(turn) = turn / 40 * chart-width
  let y(energy) = (1 - energy / 6000) * chart-height
  let at(dx, dy, body) = place(top + left, dx: dx, dy: dy, body)
  let axis = 0.6pt + luma(95)

  set text(size: 9pt)
  block(width: 149mm, height: 85mm)[
    #at(0mm, 0mm, [Cumulative energy [J]])
    #for energy in range(0, 6001, step: 1000) {
      at(chart-left, chart-top + y(energy), line(length: chart-width, stroke: 0.45pt + luma(213)))
      at(0mm, chart-top + y(energy) - 1.65mm, box(width: 11mm, align(right, joules(energy))))
    }
    #at(chart-left, chart-top, line(end: (0mm, chart-height), stroke: axis))
    #at(chart-left, chart-top + chart-height, line(length: chart-width, stroke: axis))
    #for turn in range(0, 41, step: 5) {
      at(chart-left + x(turn) - 3mm, chart-top + chart-height + 1.8mm, box(width: 6mm, align(center, str(turn))))
    }
    #at(74mm, 81mm, [Turn])
    #for (key, flag, _, color) in chart-series {
      let points = cumulative-data.filter(row => row.strategy == key and row.cache == flag)
      at(chart-left, chart-top, curve(
        stroke: chart-stroke(flag, color),
        curve.move((0mm, chart-height)),
        ..points.map(row => curve.line((x(int(row.turn)), y(float(row.median))))),
      ))
    }
    #at(17mm, 11mm, block(fill: white, inset: 3pt)[
      #stack(spacing: 2pt, ..chart-series.map(((_, flag, label, color)) => [
        #box(baseline: 48%, line(length: 8mm, stroke: chart-stroke(flag, color))) #label
      ]))
    ])
  ]
}

#figure(
  rq4-plot,
  caption: [Cumulative idle-adjusted energy on the 40-turn `text` conversation. The reference is cached full history. Solid lines: cache on; dashed lines: cache off. Each curve is a single replay.],
) <rq4-curve>

#let batch-on = find-row(payback-data, "batch", "True")
#let rolling-on = find-row(payback-data, "rolling", "True")

@rq4-curve shows the energy steps of batch summary at turns 11, 19, 27, 34 and 40. Before its first update, the cached batch curve ran below the reference for part of the conversation. After the first paid summary call, every summary configuration stayed at least as expensive as cached full history until turn 40. Rolling summary made #rolling-on.summary_calls_median updates from turn 2 on, and these calls alone used about #calc.round(float(rolling-on.summary_energy_median_j) / 1000, digits: 1) kJ of idle-adjusted energy. Cached batch summary spent #joules(batch-on.summary_energy_median_j) J on its #batch-on.summary_calls_median updates and ended #joules(batch-on.final_delta_j) J above the reference after 40 turns.

#let rq4-rows = strategies.slice(2).map(((key, name)) => {
  cache-states.map(((flag, state)) => {
    let row = find-row(payback-data, key, flag)
    (name, state, row.all_runs_summarized_by, row.summary_calls_median,
     joules(row.summary_energy_median_j), "+" + joules(row.final_delta_j))
  }).flatten()
}).flatten()

#figure(
  table(
    columns: (1.4fr, 0.6fr, 1.1fr, 0.9fr, 1fr, 1fr),
    align: (left, center, right, right, right, right),
    inset: (x: 6pt, y: 5pt),
    stroke: (x: none, y: 0.45pt + luma(214)),
    fill: (_, row) => if row == 0 { luma(240) } else { none },
    table.header([*Strategy*], [*Cache*], [*First*#linebreak()*summary at*], [*Summary*#linebreak()*calls*],
                 [*Summary*#linebreak()*energy [J]*], [*$Delta E(40)$ [J]*]),
    ..rq4-rows,
  ),
  caption: [Cost of summarisation on the 40-turn `text` conversation. A positive $Delta E(40)$ is extra energy compared with cached full history.],
) <rq4-table>

#let rolling-tok-on = find-row(payback-tok-data, "rolling", "True")
#let rolling-tok-off = find-row(payback-tok-data, "rolling", "False")

On the additional 10-turn `tokenization` conversation, batch summary never reached its trigger threshold. Rolling summary made #rolling-tok-on.summary_calls_median updates in each cache setting and finished #joules(rolling-tok-on.final_delta_j) J (cache on) and #joules(rolling-tok-off.final_delta_j) J (cache off) above cached full history. Comparing this conversation with the main one changes both the conversation type and its length at once.

*Hypothesis H4* expected a break-even length $T^*$ after which summarisation pays off, reached later or never by rolling summary. Within 40 turns we observed no break-even for either summary strategy; for rolling summary the gap kept growing with every turn.
