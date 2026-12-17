#import "../lib.typ": *

= RQ4: Paying back the cost of summarisation <rq4>

A summary makes later prompts shorter, but every memory update is an extra model call. For each summary strategy we compared its cumulative energy $E(T)$, summary calls included, with full history at the same cache setting and with cached full history. A summary call is assigned to the turn it precedes. We count a strategy as paying back from the first turn after which it stays below the reference by more than the pilot CV (10.4% without the cache, 5.2% with it) until the last turn. *H4* expected a break-even length $T^*$ after which summarising pays off, reached later or never by rolling summary.

#figure(
  image(ex + "rq4_summary_breakeven/results/long/rq4_cumulative.png", width: 80%),
  caption: [Cumulative idle-adjusted energy in the long conversation (100 turns), summary calls included. One replay per curve.],
) <rq4-curve>

#let rq4-rows = ("batch_summary", "periodic_summary", "rolling_summary").map(key => {
  let pick(length, cache, reference) = rq4-breakeven(length).find(row => (
    row.strategy == key and row.cache == cache and row.reference == reference))
  let pair(f) = ("medium", "long").map(f).join(" / ")
  let turn(row) = if row.sustained_payback_turn == "" { "never" } else { row.sustained_payback_turn }
  (strategy-name(key),
   pair(l => pick(l, "False", "full, same cache").summary_calls),
   pair(l => joules(pick(l, "False", "full, same cache").summary_energy_j)),
   pair(l => turn(pick(l, "False", "full, same cache"))),
   pair(l => "+" + percent(float(pick(l, "False", "full, cache on").final_delta_pct) / 100)),
   pair(l => {
     let row = pick(l, "True", "full, same cache")
     if row == none { "–" } else { "+" + percent(float(row.final_delta_pct) / 100) }
   }))
}).flatten()

#figure(
  result-table(
    (1.4fr, 0.9fr, 1.1fr, 1.1fr, 1fr, 1fr),
    (left, center, center, center, center, center),
    ([*Strategy*], [*Calls*], [*Summary energy, off [J]*], [*Payback vs full/off at turn*],
     [*Gap vs full/on, cache off*], [*Gap vs full/on, cache on*]),
    rq4-rows,
  ),
  caption: [Cost of summarisation, medium / long conversation. Payback: first turn from which the strategy stays below uncached full history. Gap: extra energy after the last turn compared with cached full history (full/on).],
) <rq4-table>

Without the cache, batch and periodic summary paid back their summary calls against uncached full history from turn 35 in the medium conversation and from turn 43--45 in the long one (@rq4-table). From there on, the shorter prompts saved more prefill than the summary calls cost; at the end of the long conversation both were about 50% below uncached full history. Rolling summary never paid back. Its prompt was the shortest, but its #rq4-breakeven("long").find(r => r.strategy == "rolling_summary").summary_calls summary calls in the long conversation cost almost as much as the prefill they saved, and it finished above uncached full history in both conversations.

Against cached full history, no summary strategy paid back in any arm (@rq4-curve, @rq4-table). With the cache, the answer turns of a summary strategy cost no less than those of full history (12.6--15.0 J against 12.3--13.9 J per turn on average), so there was no saving left to pay for the memory updates, which cost 78--134 J each. The extra cost of the summaries also grew with length: cached periodic summary ended 81% above cached full history after 50 turns and 115% after 100.

*H4 holds partly.* Without the cache, batch and periodic summaries break even after about 35--45 turns, and rolling summary never does, as expected. Against cached full history there is no break-even within 100 turns; the gap grows with the conversation.
