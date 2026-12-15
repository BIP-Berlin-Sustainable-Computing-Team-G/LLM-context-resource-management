# RQ1: Energy growth

How does energy per turn grow with conversation length when the full history is
re-sent, with and without cache reuse?

**Data:** `data/processed/locomo/` (how it was measured: [`notes/data-collection.md`](../../notes/data-collection.md)). One replay per arm.

```sh
.venv/bin/python -m experiments.rq1_energy_growth.analyze
```

## Plan

- **Data:** full history, cache on and off, medium and long; idle-adjusted
  `powermetrics` energy per request.
- **Fit:** fixed-length turns only (`ignore_eos`); probe turns answer
  naturally (2–64 tokens), so they are plotted but not fitted. Least
  squares `E_turn = a + b · n_ctx`, `n_ctx = prompt_n + cache_n` (history
  length in tokens). Reported per arm: a, b (mJ per token), R², and the
  same fit on newly prefilled tokens `prompt_n`.
- **H1 holds** if b > 0 with high R² without the cache, and b ≈ 0 with it
  (flat). The cumulative `E(T) = Σ E_turn` (all turns) then grows about
  quadratically without the cache; reported: E(T) at the last turn and the
  ratio cache off / cache on.
- **CodeCarbon check:** per replay only (no per-turn values); its total is
  compared with the `powermetrics` sum of the same replay.
- One replay per arm: the fit describes this replay; no confidence
  interval across replays.

Scope change: lengths are 50 and 100 turns, not 40.

## Result

| | medium (50 turns) | long (100 turns) |
|---|---|---|
| Slope, cache off | 20.5 mJ/token, R² = 0.995 | 21.9 mJ/token, R² = 0.997 |
| Slope, cache on | 0.37 mJ/token, R² = 0.14 | 0.31 mJ/token, R² = 0.21 |
| Per turn, first → last, off | 13.6 → 79.6 J | 12.2 → 139.2 J |
| Total, off / on | 2374 / 621 J = 3.8× | 7446 / 1105 J = 6.7× |
| CodeCarbon / powermetrics | 0.83 (on), 0.94 (off) | 0.89 (on), 0.95 (off) |

**H1 holds** at both lengths. Our interpretation: the cache-on energy is driven
by the few newly prefilled tokens (slope on `prompt_n` 14–23 mJ/token, close to
the cache-off slope, but R² ≤ 0.3).

## First version

[`first_version/`](first_version/) is a separate implementation of the same question on
generated conversations with long replies (40 turns, ≥ 10k tokens, 5
repetitions, `python -m experiments.rq1_energy_growth.first_version.main data|collect`).
The repository holds no measurements from it; the results above come from the
LoCoMo pipeline.
