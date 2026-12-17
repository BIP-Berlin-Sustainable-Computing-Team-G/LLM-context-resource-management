#import "../lib.typ": *

= RQ3: Best combination <rq3>

We compared all arms of each LoCoMo conversation on two metrics: idle-adjusted energy (summary calls included) and accuracy (correct probes / graded probes). An arm is _dominated_ if another arm uses no more energy, is no less accurate, and is strictly better on one of the two. The non-dominated arms form the Pareto front. As a single number we also report energy per correct answer, which is undefined for an arm with no correct answer. *H3* expected that no single combination wins at every length: cached full history for medium conversations and a cached summary only for long ones.

#figure(
  grid(columns: 2, gutter: 4mm,
    image(ex + "rq3_tradeoff/results/pareto_t50.png"),
    image(ex + "rq3_tradeoff/results/pareto_t100.png"),
  ),
  caption: [Energy against accuracy for every arm; left medium (50 turns), right long (100 turns). One replay per point. One probe is 11 (medium) or 6 (long) accuracy points.],
) <rq3-pareto>

#let rq3-rows = strategies.map(((key, name)) => ("True", "False").map(cache => {
  let cells = ("50", "100").map(length => rq3-data.find(row => (
    row.length == length and row.strategy == key and row.cache == cache)))
  if cells.all(row => row == none) { return () }
  (name, if cache == "True" [on] else [off],
   ..cells.map(row => if row == none { ([–], [–]) } else {
     (row.correct + "/" + row.graded,
      if row.pareto_optimal == "True" { strong(joules(row.energy_per_correct_j)) } else { joules(row.energy_per_correct_j) })
   }).flatten())
}).flatten()).flatten()

#figure(
  result-table(
    (1.5fr, 0.5fr, 0.8fr, 1.1fr, 0.8fr, 1.1fr),
    (left, center, center, right, center, right),
    ([*Strategy*], [*Cache*], [*Correct*#linebreak()medium], [*J per correct*#linebreak()medium],
     [*Correct*#linebreak()long], [*J per correct*#linebreak()long]),
    rq3-rows,
  ),
  caption: [Accuracy and energy per correct answer. Bold: the only Pareto-optimal arm at each length.],
) <rq3-table>

#let best(length) = rq3-data.find(row => row.length == length and row.strategy == "full" and row.cache == "True")

At both lengths, cached full history is the only arm on the Pareto front (@rq3-pareto, @rq3-table). It used the least energy of all arms and had the highest accuracy, tied with batch summary at medium length. Its energy per correct answer, #joules(best("50").energy_per_correct_j) J (medium) and #joules(best("100").energy_per_correct_j) J (long), barely changed although the conversation doubled. The runner-up was batch summary with the cache at medium length (120 J, 8/9) and the cached chunked window at long length (122 J, 11/18). Every arm measured only with the cache off ends far from the front: without the cache, full history is the most accurate but also among the most expensive.

The front stays the same under the stricter grade and under the automatic token match (@rq2-sensitivity). The ranking of the strategies in the middle of the field does change with the grader. At 100 turns the history is about 6k tokens, far below the 32,768-token limit, and full history did not lose accuracy compared with the summaries. A summary could only win where full history no longer fits into the context or starts to lose facts in it, which we did not reach.

*H3 is not supported:* the same combination, cached full history, wins at 50 and at 100 turns.
