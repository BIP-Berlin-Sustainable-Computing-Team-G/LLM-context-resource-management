#import "../lib.typ": *

= RQ2: Energy and quality of context strategies <rq2>

*H2* expected that a window or a summary lowers energy only when the cache is off: with the cache, full history already prefills only the new tokens, while a strategy that rewrites the start of the prompt loses the reusable prefix. For quality we expected windows to lose early facts and summaries to lose details.

#let arms = (medium: rq2-arms("medium"), long: rq2-arms("long"))
#let arm(length, key, cache) = find-row(arms.at(length), key, cache)

#let rq2-rows = strategies.map(((key, name)) => {
  (name, ..("medium", "long").map(length => {
    let on = arm(length, key, "True")
    let off = arm(length, key, "False")
    (if on == none [–] else { joules(on.energy_j) }, joules(off.energy_j),
     off.correct + "/" + off.probes)
  }).flatten())
}).flatten()

#figure(
  result-table(
    (1.6fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr),
    (left, right, right, center, right, right, center),
    ([*Strategy*], [*medium*#linebreak()on [J]], [off [J]], [correct],
     [*long*#linebreak()on [J]], [off [J]], [correct]),
    rq2-rows,
  ),
  caption: [Idle-adjusted energy per conversation (summary calls included) and correct probes. The answers, and so the grades, were the same with the cache on and off. One replay per cell.],
) <rq2-table>

#let delta(length, key, cache) = float(arm(length, key, cache).energy_j) / float(arm(length, "full", cache).energy_j) - 1
#let signed(v) = if v > 0 { "+" + percent(v) } else { "−" + percent(-v) }
#let range-of(values) = [#signed(calc.min(..values)) to #signed(calc.max(..values))]
#let reducers = ("sliding_window", "chunked_window", "batch_summary", "periodic_summary")
#let cached = ("chunked_window", "batch_summary", "periodic_summary")

*Energy.* Without the cache, every strategy except rolling summary used less energy than full history, #range-of(("medium", "long").map(l => reducers.map(k => delta(l, k, "False"))).flatten()) (@rq2-table). The savings were larger in the long conversation, because uncached full history pays for its growing prefill on every turn (RQ1). Rolling summary saved nothing: its #arm("long", "rolling_summary", "False").summaries summary calls in the long conversation alone used #joules(arm("long", "rolling_summary", "False").summary_energy_j) J, more than three quarters of its total. With the cache, the picture reversed. Every strategy measured with the cache cost more than cached full history, #range-of(("medium", "long").map(l => cached.map(k => delta(l, k, "True"))).flatten()). Cached full history prefilled only #joules(arm("long", "full", "True").prompt_tokens) tokens in the long conversation and reused #joules(arm("long", "full", "True").cached_tokens)#(";") a strategy that cuts or rewrites the history throws part of this reusable prefix away and, in the case of summaries, adds decode work for the memory.

#let sens-rows = strategies.map(((key, name)) => {
  (name, ..("medium", "long").map(length => {
    let row = arm(length, key, "False")
    (row.correct, row.correct_explicit, row.correct_auto)
  }).flatten())
}).flatten()

#figure(
  result-table(
    (1.6fr, 0.7fr, 0.8fr, 0.8fr, 0.7fr, 0.8fr, 0.8fr),
    (left, center, center, center, center, center, center),
    ([*Strategy*], [*medium*#linebreak()judge], [relative dates wrong], [token match],
     [*long*#linebreak()judge], [relative dates wrong], [token match]),
    sens-rows,
  ),
  caption: [Correct probes under three graders (out of 9 medium and 18 long).],
) <rq2-sensitivity>

*Quality.* Full history had the highest or tied-highest accuracy at both lengths and under all three graders (@rq2-sensitivity). The windows kept recent facts but lost early ones: the chunked window answered 0 of 3 (medium) and 0 of 7 (long) early probes, against 3/3 and 4/7 for full history. The sliding window's two early hits in the long conversation are dates that we believe the model guessed. Summaries lost early facts too: batch summary kept 2/3 early facts at medium length but 0/7 at long length, and periodic summary none. Rolling summary, which rewrites its memory after every turn, was the least accurate strategy (0/9 and 3/18). Absolute accuracy at long length and the order of the middle strategies depend on the grader. Long accuracy rests mostly on temporal questions (13 of 18), and differences of one to three probes are within what one judge pass on one conversation can resolve.

*H2 holds for energy:* shorter prompts saved energy only without the cache. For quality, windows lost early facts as expected, and summaries lost them as well, not just details.
