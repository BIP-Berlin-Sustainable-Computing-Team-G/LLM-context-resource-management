# RQ4: Summarisation break-even

What is the net energy cost of summarisation, and after how many turns does it
break even with full history?

**Data:** `data/processed/locomo/` (how it was measured: [`notes/data-collection.md`](../../notes/data-collection.md)). Three replays per arm, measured on two days; break-even is computed per round.

```sh
.venv/bin/python -m experiments.rq4_summary_breakeven.analyze
```

## Plan

- Cumulative `E(T)`, summary calls included, vs full history at the same cache
  setting and vs cached full history.
- A payback counts only if the strategy stays below the reference by more than
  the pilot CV until the last turn.
- `T* ≈ E_summary / (E_turn,full − E_turn,summary)` from measured per-turn
  energy, reported as an extrapolation.
- Rolling vs batch is compared with the cache off, the only setting rolling has.

## Result

| Summary strategy | Summary calls (medium / long) | Summary energy, cache off | Pays back vs uncached full history | vs cached full history |
|---|---|---|---|---|
| Batch | 4 / 8 | 329 / 746 J | from turn 35, 36, 36 / 43, 41, 42 | never |
| Periodic | 4 / 9 | 454 / 1204 J | from turn 35, 27‡, 35 / 45, 44, 45 | never |
| Rolling | 49 / 99 | 2101 / 5888† J | never† | never |

Summary energy: mean of the replays. Payback turns: rounds 1, 2, 3.
† Long, without round 3, whose idle baseline is wrong ([why](../../notes/data-collection.md#outcome-of-the-repeats-2026-12-21-written-after-the-measurement)).
`rq4_breakeven.csv` marks it as `disturbed`; before idle subtraction it used 14% more than full history.
‡ Replay with an idle flag (1.8 W, the highest baseline apart from †).

**H4 holds partly:** rolling summary never pays back, as expected. Against cached
full history no summary pays back within 100 turns.

## First version

[`first_version/`](first_version/) computes the same curves for the scripted conversations of
the [first RQ2 version](../rq2_strategies/first_version/reduced.md).
