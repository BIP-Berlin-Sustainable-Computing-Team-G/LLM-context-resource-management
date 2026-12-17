#import "../lib.typ": *

= RQ1: Energy growth with conversation length <rq1>

With full history, the prompt of turn $t$ contains the whole history $n_"ctx"$. Without reuse the server prefills all of it again; with reuse it prefills only the tokens added since the previous turn. We therefore fitted, per replay, $E_"turn" = a + b dot n_"ctx"$ by least squares over the fixed-length turns. *H1* expected $b > 0$ with a good fit without the cache and $b approx 0$ with it, so that the total $E(T) = sum_t E_"turn"$ grows about quadratically only without the cache.

#let main-fit = rq1-fit("long_replies")
#let main-off = main-fit.find(row => row.cache == "False")
#let main-on = main-fit.find(row => row.cache == "True")

#let fit-rows(rows) = rows.map(row => (
  if row.cache == "True" [on] else [off],
  fixed(row.slope_mj_per_context_token) + " (" + fixed(row.r2_context, digits: 3) + ")",
  joules(row.first_turn_j) + " → " + joules(row.last_fixed_turn_j),
  joules(row.total_j),
))

#let control-rows = lengths.map(((length, label)) => {
  let fit = rq1-fit("locomo/" + length)
  fit.sorted(key: row => row.cache).map(row => (
    [LoCoMo #length, #row.max_context_tokens tokens],
    ..fit-rows((row,)).flatten(),
  ))
}).flatten()

#figure(
  result-table(
    (2.2fr, 0.6fr, 1.5fr, 1.3fr, 0.9fr),
    (left, center, right, right, right),
    ([*Workload, last prompt*], [*Cache*], [*Slope $b$ [mJ/token] ($R^2$)*], [*$E_"turn"$, first → last [J]*], [*Total [J]*]),
    (
      ..(main-off, main-on).map(row => ([Long replies, 11,799 tokens], ..fit-rows((row,)).flatten())).flatten(),
      ..control-rows,
    ),
  ),
  caption: [Energy per turn against history length, full history. One replay per row; the fit has no confidence interval.],
) <rq1-table>

#figure(
  image(ex + "rq1_energy_growth/results/long_replies/rq1_energy_per_turn.png", width: 78%),
  caption: [Energy per turn on the long-reply conversation (40 turns, every answer 64 tokens).],
) <rq1-plot>

Without the cache, energy per turn grew linearly with the history: on the long-reply conversation from #joules(main-off.first_turn_j) J to #joules(main-off.last_fixed_turn_j) J, with a slope of #fixed(main-off.slope_mj_per_context_token, digits: 1) mJ per history token and $R^2 = #fixed(main-off.r2_context)$ (@rq1-table, @rq1-plot). The slope did not change visibly with length (25.3 mJ/token below 6.1k tokens, 24.7 above). With the cache, energy per turn stayed between 26 and 47 J; the slope fell to #fixed(main-on.slope_mj_per_context_token) mJ/token and history length explained little of the remaining variation ($R^2 = #fixed(main-on.r2_context)$). Over 40 turns the cache saved #percent(1 - float(main-on.total_j) / float(main-off.total_j)) of the energy (#fixed(main-off.total_off_over_on, digits: 1)×).

The LoCoMo replays confirm the pattern at both lengths with a slope of 20.5--21.9 mJ/token and $R^2 >= 0.995$. The saving grows with the length of the conversation: 3.8× after 50 turns and 6.7× after 100. With the cache, the remaining energy per turn followed the few newly prefilled tokens rather than the history. Fitting energy on `prompt_n` instead of $n_"ctx"$ gave a slope (14--25 mJ/token) close to the cache-off slope, but with $R^2 <= 0.52$, because these turns are short and their energy is dominated by the fixed decode part.

The cache did not change the answers. All 40 answers of the long-reply replay were identical with and without the cache. The judge credited all nine access codes in both arms and found all 31 truncated open answers on task. This test is easy, because the model repeated each code when it first received it, so it shows that reuse is lossless here rather than measuring recall.

The long-reply slope is higher than the LoCoMo slopes although prefill speed was the same (0.59 ms/token in the same range). One replay per arm cannot tell whether this is the workload or run-to-run variation. Idle power before the cached long-reply replay was unstable (1.06 W, then 2.53 W). Over idle values from 0.75 to 2.53 W the saving stays between 4.6× and 4.9×.

*H1 holds:* without reuse, energy per turn grows linearly with the history and the total about quadratically; with reuse it stays nearly flat up to 12k tokens.
