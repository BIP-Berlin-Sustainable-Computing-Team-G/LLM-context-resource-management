// Shared helpers: result data, number formatting and draft markers.
// All numbers in the report are read from the CSVs that
// `python -m experiments.rq2_strategies.first_version.reduced` writes; never type them in by hand.

#let draft = true

// Visible marker for unfinished parts. Set `draft = false` to hide them.
#let todo(body) = if draft {
  box(fill: rgb("#fff1c2"), inset: (x: 3pt, y: 1pt), radius: 2pt,
      text(size: 0.9em, fill: rgb("#7a4b00"))[*TODO:* #body])
}

#let results = "/experiments/rq2_strategies/first_version/results/reduced/"
#let strategy-data = csv(results + "rq2_text_40/strategies.csv", row-type: dictionary)
#let position-data = csv(results + "rq2_text_40/accuracy_by_position.csv", row-type: dictionary)
#let payback-data = csv(results + "rq4_text_40/breakeven.csv", row-type: dictionary)
#let cumulative-data = csv(results + "rq4_text_40/cumulative.csv", row-type: dictionary)
#let payback-tok-data = csv(results + "rq4_tokenization_10/breakeven.csv", row-type: dictionary)

#let strategies = (
  ("full", [Full history]), ("window", [Sliding window]),
  ("batch", [Batch summary]), ("rolling", [Rolling summary]),
)
#let cache-states = (("False", [off]), ("True", [on]))

// Integer joules with a thin space as thousands separator: 5520 -> 5 520.
#let joules(value) = {
  let digits = str(int(calc.round(float(value))))
  if digits.len() > 3 {
    let split = digits.len() - 3
    digits.slice(0, split) + "\u{202f}" + digits.slice(split)
  } else { digits }
}

#let percent(value, digits: 1) = str(calc.round(float(value) * 100, digits: digits)) + "%"

#let find-row(data, strategy, cache) = data.find(
  row => row.strategy == strategy and row.cache == cache)

#let energy(strategy, cache) = float(find-row(strategy-data, strategy, cache).energy_median)

// Relative change of `strategy`/`cache` against cached full history.
#let vs-full-cached(strategy, cache) = energy(strategy, cache) / energy("full", "True") - 1
