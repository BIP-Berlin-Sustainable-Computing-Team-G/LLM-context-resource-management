# RQ1: Energy growth

How does energy per turn grow with conversation length when the full history is
re-sent, with and without cache reuse?

```sh
.venv/bin/python -m experiments.rq1_energy_growth.collect data      # done: conversation is in data/workloads/rq1_cache/
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq1_energy_growth.collect collect --battery-percent 80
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
- **Control:** the full-history replays on LoCoMo (50 and 100 turns, up to 6k
  tokens, short replies; [`notes/data-collection.md`](../../notes/data-collection.md)).
  Absolute joules are not comparable with the main data: different replies and
  answer lengths. The slopes are.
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

**Main data: not measured yet.** Results will be in `results/long_replies/`.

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
