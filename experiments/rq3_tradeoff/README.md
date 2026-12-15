# RQ3: Best combination

Which combination of context strategy and KV-cache reuse gives the best
trade-off between energy and answer quality?

**Data:** `data/processed/locomo/` (how it was measured: [`notes/data-collection.md`](../../notes/data-collection.md)). One replay per arm.

```sh
.venv/bin/python -m experiments.rq3_tradeoff.analyze
```

## Plan

- **Data:** all arms per length (10 medium, 10 long), from the filtered tables.
- **Metrics:** idle-adjusted energy per conversation including summary calls;
  accuracy = correct probes / probes (LLM judge); energy per correct answer,
  undefined with 0 correct.
- **Pareto front per length:** an arm is dominated if another arm has no
  more energy and no lower accuracy, and is strictly better in one.
- **Caveats in every claim:** energy differences below the pilot CV (5%
  cache on, 10% off) are not distinguishable; one probe is 11 (medium) or
  6 (long) accuracy points; sliding window and rolling summary have no
  cache-on arm; long accuracy rests mostly on
  temporal probes (13 of 18).

Scope change: lengths are 50 and 100 turns, not 10/20/40; shorter prefixes of a
run hold too few probes to grade.

## Result

| | medium (50 turns) | long (100 turns) |
|---|---|---|
| Pareto front | full / cache on only | full / cache on only |
| Energy per correct, best | full / on, 78 J (8/9) | full / on, 79 J (14/18) |
| Runner-up | batch / on, 120 J (8/9) | chunked window / on, 122 J (11/18) |

**H3 is not supported:** cached full history also wins at 100 turns. The front
is the same under all three grades in the [RQ2 table](../rq2_strategies/README.md#result). The 100-turn
context (≈ 6k tokens) is far below the configured 32,768 tokens. A summary could
win only where full history no longer fits or degrades, which we did not measure.

## First version

[`first_version/results/`](first_version/results/): the same script on the first version of RQ2 (40-turn
scripted conversation). There, too, cached full history is the only Pareto-optimal arm.

```sh
.venv/bin/python -m experiments.rq3_tradeoff.analyze \
    --input experiments/rq2_strategies/first_version/results/reduced/rq2_text_40/strategies.csv \
    --output experiments/rq3_tradeoff/first_version/results
```
