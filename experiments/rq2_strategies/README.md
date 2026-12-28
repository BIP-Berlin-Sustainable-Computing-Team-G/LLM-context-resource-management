# RQ2: Strategies compared

How do context strategies compare in energy and answer quality, with the prompt
cache on and off?

**Data:** `data/processed/locomo/` (how it was measured: [`notes/data-collection.md`](../../notes/data-collection.md)). Three replays per arm, measured on two days.

```sh
.venv/bin/python -m experiments.rq2_strategies.analyze
```

## Plan

- Idle-adjusted energy per conversation including summary calls, CodeCarbon
  total as a cross-check, probes correct (LLM judge) by distance class.
- Energy differences below the pilot CV (5% cache on, 10% off) are not
  distinguishable. Sliding window and rolling summary have no cache-on arm.

## Result

Mean energy in J (range of 3 replays, † of 2); correct answers are the same in all replays, with cache on and off.

| Strategy | medium: on | off | correct | long: on | off | correct |
|---|---|---|---|---|---|---|
| Full history | 609 (595–621) | 2373 (2369–2376) | **8/9** | 1097 (1072–1115) | 7263 (7099–7446) | **14/18** |
| Batch summary | 990 (957–1008) | 1738 (1734–1745) | **8/9** | 1931 (1918–1947) | 3622 (3592–3676) | **11/18** |
| Chunked window | 723 (704–736) | 1495 (1479–1512) | **4/9** | 1311 (1292–1338) | 2955 (2811–3202) | **11/18** |
| Periodic summary | 1108 (1098–1125) | 1672 (1581–1733) | **6/9** | 2363 (2330–2387) | 3692 (3683–3700) | **9/18** |
| Sliding window | – | 1054 (1048–1064) | **4/9** | – | 1969 (1941–1989) | **9/18** |
| Rolling summary | – | 2993 (2980–3003) | **0/9** | – | 7646 (7640–7652)† | **3/18** |

† Round 3 is left out because of a wrong idle baseline ([why](../../notes/data-collection.md#outcome-of-the-repeats-2026-12-21-written-after-the-measurement)).
Before idle subtraction the three replays used 7731, 7776 and 8192 J.

Difference to full history of the same round, rounds 1 / 2 / 3:

| Strategy | medium: on | off | long: on | off |
|---|---|---|---|---|
| Batch summary | +54 / +65 / +69% | −26 / −27 / −27% | +76 / +80 / +72% | −51 / −50 / −49% |
| Chunked window | +13 / +20 / +22% | −38 / −36 / −37% | +21 / +20 / +17% | −62 / −61 / −55% |
| Periodic summary | +81 / +80 / +85% | −27 / −33 / −28% | +115 / +123 / +109% | −50 / −49 / −48% |
| Sliding window | – | −55 / −56 / −56% | – | −73 / −73 / −73% |
| Rolling summary | – | +26 / +26 / +26% | – | +3 / +6 / † |

**H2 holds in every round:** without the cache every strategy except rolling summary is
cheaper than full history (−26% to −73%); with the cache each measured one is
more expensive (+13% to +123%). The cache saves 74–75% (medium) and 84–85% (long) of the energy of full history.
Every replay with its idle flag: `results/*/rq2_replays.csv`. Early facts: full history 3/3 and 4/7, batch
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
