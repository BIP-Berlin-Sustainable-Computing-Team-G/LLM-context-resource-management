# RQ1: Energy growth

How does energy per turn grow with conversation length when the full history is
re-sent, with and without cache reuse?

```sh
.venv/bin/python -m experiments.rq1_energy_growth.collect data      # done: conversation is in data/workloads/rq1_cache/
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq1_energy_growth.collect collect --battery-percent 80
.venv/bin/python -m experiments.rq1_energy_growth.process tables   # raw runs + judge grades -> data/processed/rq1_cache/
.venv/bin/python -m experiments.rq1_energy_growth.analyze
```

## Plan

- **Main data:** one generated conversation with long replies (`text`, 40
  turns, last prompt 11,799 tokens, median reply 302 tokens), full history, one
  measured replay with and one without the cache. Every answer is fixed to 64
  tokens, so only the prompt length changes.
- **Reduced from the original script:** 1 of 4 conversations, 1 instead of 5
  repetitions, no separate pilot (6 more replays). Reason: machine time on the owner's Mac
  ([scope rule](../../notes/design.md#scope-fixed)). `text` was chosen before any measurement. Cache reuse
  and answer length are checked after the run.
- **Repeats (2026-12-21):** two more rounds of the main data with CodeCarbon on, in `data/raw/rq1_cache_repeats/` and
  `results/long_replies_repeats/`; not pooled with the first two replays
  ([protocol](../../notes/data-collection.md#repeated-measurements-decided-2026-12-21-before-measuring)).
- **Control:** the full-history replays on LoCoMo (50 and 100 turns, up to 6k
  tokens, short replies; [`notes/data-collection.md`](../../notes/data-collection.md)).
  Totals are not comparable with the main data: different replies and
  answer lengths.
- **Fit:** fixed-length turns only (`ignore_eos`); probe turns answer
  naturally (2–64 tokens), so they are plotted but not fitted. Least
  squares `E_turn = a + b · n_ctx`, `n_ctx = prompt_n + cache_n` (history
  length in tokens). Reported per arm: a, b (mJ per token), R², and the
  same fit on newly prefilled tokens `prompt_n`.
- **H1 holds** if b > 0 with high R² without the cache, and b ≈ 0 with it
  (flat). The cumulative `E(T) = Σ E_turn` (all turns) then grows about
  quadratically without the cache; reported: E(T) at the last turn and the
  ratio cache off / cache on.
- One replay per arm: the fit describes this replay; no confidence interval.

## Result

Main data (`results/long_replies/`, 40 turns, up to 11,799 tokens):

| | Cache off | Cache on |
|---|---|---|
| Slope | 26.5 mJ/token, R² = 0.98 | 0.61 mJ/token, R² = 0.17 |
| Per turn, first → last | 26 → 323 J | 28 → 28 J |
| Total | 6915 J | 1452 J |

**H1 holds:** without the cache the energy per turn grows about linearly up to
12k tokens; with it, it stays nearly flat (26–47 J). The cache saves 79% of the
energy of this conversation (4.8×).

- The slope does not change visibly with length: 25.3 mJ/token below 6.1k
  tokens, 24.7 above.
- It is higher than in the LoCoMo control (20.5–21.9) although prefill is equally fast
  (0.59 ms/token in the same range). One replay cannot tell whether this is
  the workload or variation between runs.
- Idle power before the cache-on replay was unstable (1.06 W in the first half, 2.53 W in the second),
  5% of the active power and inside the pilot limit of 20%. Over idle values from 0.75 to
  2.53 W the ratio stays between 4.6× and 4.9×.
- CodeCarbon was disabled in this script, so there is no second energy reading.

**Answers** ([LLM judge](../../notes/data-collection.md#rq1-answers-decided-2026-12-15-before-grading), Claude Sonnet 5.5):

| | Cache off | Cache on |
|---|---|---|
| Recall of a code given earlier (`correct`) | 9/9 | 9/9 |
| Open requests, first 64 tokens on task (`on_task`) | 31/31 | 31/31 |

- All 40 answers are identical with and without the cache: here it saves energy at no cost in quality.
- The test cannot separate good from very good. The codes are easy to find (the model repeated
  each one when it got it), and the open answers are cut off. Quality differences between strategies come from LoCoMo (RQ2).

LoCoMo control (`results/locomo/`):

| | medium (50 turns) | long (100 turns) |
|---|---|---|
| Slope, cache off | 20.5 mJ/token, R² = 0.995 | 21.9 mJ/token, R² = 0.997 |
| Slope, cache on | 0.37 mJ/token, R² = 0.14 | 0.31 mJ/token, R² = 0.21 |
| Per turn, first → last, off | 13.6 → 79.6 J | 12.2 → 139.2 J |
| Total, off / on | 2374 / 621 J = 3.8× | 7446 / 1105 J = 6.7× |
| CodeCarbon / powermetrics | 0.83 (on), 0.94 (off) | 0.89 (on), 0.95 (off) |

**H1 holds** at both lengths of the control. Our interpretation: the cache-on energy is driven
by the few newly prefilled tokens (slope on `prompt_n` 14–23 mJ/token, close to
the cache-off slope, but R² ≤ 0.3).
