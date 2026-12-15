# RQ2: Strategies compared

How do context strategies compare in energy and answer quality, with the prompt
cache on and off?

**Data:** `data/processed/locomo/` (how it was measured: [`notes/data-collection.md`](../../notes/data-collection.md)). One replay per arm.

```sh
.venv/bin/python -m experiments.rq2_strategies.analyze
```

## Plan

- Idle-adjusted energy per conversation including summary calls, CodeCarbon
  total as a cross-check, probes correct (LLM judge) by distance class.
- Energy differences below the pilot CV (5% cache on, 10% off) are not
  distinguishable. Sliding window and rolling summary have no cache-on arm.

## Result

Energy in J; correct answers are the same with cache on and off.

| Strategy | medium: on | off | correct | long: on | off | correct |
|---|---|---|---|---|---|---|
| Full history | 621 | 2374 | **8/9** | 1105 | 7446 | **14/18** |
| Batch summary | 957 | 1745 | **8/9** | 1947 | 3676 | **11/18** |
| Chunked window | 704 | 1479 | **4/9** | 1338 | 2853 | **11/18** |
| Periodic summary | 1125 | 1733 | **6/9** | 2372 | 3700 | **9/18** |
| Sliding window | – | 1064 | **4/9** | – | 1977 | **9/18** |
| Rolling summary | – | 2997 | **0/9** | – | 7640 | **3/18** |

**H2 holds:** without the cache every strategy except rolling summary is
cheaper than full history (−26% to −73%); with the cache each measured one is
more expensive (+13% to +115%). Early facts: full history 3/3 and 4/7, batch
2/3 and 0/7, chunked window and periodic summary 0/3 and 0/7.

How far this depends on the grader (correct answers, medium / long):

| Strategy | judge | relative dates count as wrong | automatic token match |
|---|---|---|---|
| Full history | 8 / 14 | 8 / 8 | 8 / 7 |
| Batch summary | 8 / 11 | 7 / 7 | 6 / 7 |
| Chunked window | 4 / 11 | 4 / 6 | 5 / 6 |
| Periodic summary | 6 / 9 | 6 / 4 | 7 / 5 |
| Sliding window | 4 / 9 | 4 / 6 | 6 / 5 |
| Rolling summary | 0 / 3 | 0 / 3 | 1 / 3 |

- **Robust:** full history has the highest (or tied) accuracy under all three.
- **Not robust:** absolute accuracy in long and the order of the middle strategies.
- **Limitations:** one judge, one pass, no human second rater; differences of 1–3
  probes are not evidence of a real difference. Some credited answers are
  guessed dates: both early facts of the sliding window in long (turns 82 and
  92) and the only early one of rolling summary.

## First version

[`first_version/`](first_version/) compared full history, sliding window, batch and rolling
summary on scripted conversations ([what was run](first_version/reduced.md), [runbook](first_version/README.md)).
The LoCoMo pipeline builds on its harness and on the
[design revision](../../notes/design.md#design-revision-for-the-re-run-2026-12-13) it led to.
