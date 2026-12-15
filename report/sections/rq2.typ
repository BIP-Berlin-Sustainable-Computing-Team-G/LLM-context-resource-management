#import "../lib.typ": *

= RQ2: Energy and quality of context strategies <rq2>

#let rq2-rows = strategies.map(((key, name)) => {
  let off = find-row(strategy-data, key, "False")
  let on = find-row(strategy-data, key, "True")
  (name, joules(off.energy_median), joules(on.energy_median),
   off.correct + "/" + off.graded, on.correct + "/" + on.graded)
}).flatten()

#figure(
  table(
    columns: (1.7fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, center, center),
    inset: (x: 7pt, y: 6pt),
    stroke: (x: none, y: 0.45pt + luma(214)),
    fill: (_, row) => if row == 0 { luma(240) } else { none },
    table.header([*Strategy*], [*Energy [J]*#linebreak()cache off], [*Energy [J]*#linebreak()cache on],
                 [*Correct*#linebreak()cache off], [*Correct*#linebreak()cache on]),
    ..rq2-rows,
  ),
  caption: [Idle-adjusted energy and fact-recall accuracy on the 40-turn `text` conversation. Energy and accuracy come from separate runs; each cell is a single run.],
) <rq2-table>

#figure(
  image("/experiments/rq2_strategies/first_version/results/reduced/rq2_text_40/energy_t40.png", width: 72%),
  caption: [Idle-adjusted conversation energy per strategy and cache setting, 40-turn `text` conversation (one run per bar).],
) <rq2-energy>

Cached full history used the least energy, #joules(energy("full", "True")) J, and answered all nine recall questions correctly (@rq2-table, @rq2-energy). Turning the cache on reduced the energy of full history by #percent(1 - energy("full", "True") / energy("full", "False")). Across the 40 answer requests, the number of newly processed input tokens (`prompt_n`) fell from 77,138 to 3,754, and the server reported 73,384 reused tokens (`cache_n`). Because every answer in the energy runs was exactly 64 tokens, differences in output length do not explain this gap.
// Token counts: sum of timings.prompt_n / timings.cache_n over the `turn` records of the two
// 40-turn `full` energy runs listed in experiments/rq2_strategies/first_version/results/reduced/sources.csv.

Without the cache, the sliding window and batch summary used less energy than full history (#percent(energy("window", "False") / energy("full", "False") - 1) and #percent(energy("batch", "False") / energy("full", "False") - 1)). With the cache, both cost more than cached full history, by #percent(vs-full-cached("window", "True")) and #percent(vs-full-cached("batch", "True")) respectively. For the window, the shorter prompt came with little prefix reuse and with a drop in quality to 4/9. In both cache settings it recalled 0/3 early facts, 1/3 middle facts and 3/3 recent facts. Moving the window removes earlier information and also shortens the prefix that consecutive prompts share, which may explain both effects.

Both summary strategies kept 9/9 correct answers on this conversation. Rolling summary used about 5.5 kJ in both cache settings, and its answer requests reused zero tokens even with the cache on. Here every summary update rewrote the start of the prompt and added a separate model call. The two rolling configurations differed by less than 1% in single observations.

*Hypothesis H2* (shorter prompts save energy only without the cache) is supported for the window and batch summary. Rolling summary was the most expensive strategy in both cache settings, so summarising does not save energy by itself; how often the prefix is rewritten matters.
