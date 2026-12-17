// Shared helpers: result data, number formatting and draft markers.
// Numbers in tables are read from the CSVs that the analysis scripts in
// `experiments/rq*/analyze.py` write; never type them in by hand.

#let draft = true

// Visible marker for unfinished parts. Set `draft = false` to hide them.
#let todo(body) = if draft {
  box(fill: rgb("#fff1c2"), inset: (x: 3pt, y: 1pt), radius: 2pt,
      text(size: 0.9em, fill: rgb("#7a4b00"))[*TODO:* #body])
}

#let ex = "/experiments/"
#let lengths = (("medium", [medium (50 turns)]), ("long", [long (100 turns)]))

// RQ1: line fits per workload.
#let rq1-fit(folder) = csv(ex + "rq1_energy_growth/results/" + folder + "/rq1_fit.csv", row-type: dictionary)
// RQ2: one row per strategy × cache arm.
#let rq2-arms(length) = csv(ex + "rq2_strategies/results/" + length + "/rq2_arms.csv", row-type: dictionary)
// RQ3: trade-off table for both lengths.
#let rq3-data = csv(ex + "rq3_tradeoff/results/tradeoffs.csv", row-type: dictionary)
// RQ4: payback per strategy and reference.
#let rq4-breakeven(length) = csv(ex + "rq4_summary_breakeven/results/" + length + "/rq4_breakeven.csv", row-type: dictionary)

#let strategies = (
  ("full", [Full history]),
  ("sliding_window", [Sliding window]),
  ("chunked_window", [Chunked window]),
  ("batch_summary", [Batch summary]),
  ("periodic_summary", [Periodic summary]),
  ("rolling_summary", [Rolling summary]),
)
#let strategy-name(key) = strategies.find(((k, _)) => k == key).at(1)

// Integer joules with a thin space as thousands separator: 5520 -> 5 520.
#let joules(value) = {
  if value == "" { return [–] }
  let digits = str(int(calc.round(float(value))))
  if digits.len() > 3 {
    let split = digits.len() - 3
    digits.slice(0, split) + "\u{202f}" + digits.slice(split)
  } else { digits }
}

#let percent(value, digits: 0) = str(calc.round(float(value) * 100, digits: digits)) + "%"
#let fixed(value, digits: 2) = str(calc.round(float(value), digits: digits))

#let find-row(data, strategy, cache, ..extra) = data.find(row => (
  row.strategy == strategy and row.cache == cache
  and extra.named().pairs().all(((k, v)) => row.at(k) == v)
))

// Shared table style.
#let result-table(columns, align, header, rows) = { set par(justify: false); table(
  columns: columns,
  align: align,
  inset: (x: 6pt, y: 4.5pt),
  stroke: (x: none, y: 0.45pt + luma(214)),
  fill: (_, row) => if row == 0 { luma(240) } else { none },
  table.header(..header),
  ..rows,
) }
