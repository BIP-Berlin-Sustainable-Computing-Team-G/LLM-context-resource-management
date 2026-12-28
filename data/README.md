# Data

| Folder | Content |
|---|---|
| `raw/locomo/` | 60 measured replays (20 arms, 3 rounds), one JSON each. **Never edit.** |
| `raw/locomo_pilot/`, `raw/locomo_incomplete/` | cache checks without energy; a run stopped after 3 arms. Not analysed. |
| `raw/rq1_cache/` | the first two RQ1 replays (cache off, cache on), without CodeCarbon |
| `raw/rq1_cache_repeats/` | two more rounds of the same RQ1 replays, with CodeCarbon; not pooled with the first |
| `raw/first_version/` | runs on the scripted conversations |
| `judge/locomo_grades.json` | 0/1 grades by Claude Sonnet 5.5 with the rules and a reason per answer |
| `judge/rq1_grades.json` | the same judge on the RQ1 answers |
| **`processed/locomo/`**, **`processed/rq1_cache/`** | **start here:** filtered tables with the grades joined |
| `workloads/` | the replayed conversations (LoCoMo, scripted, RQ1 long replies) |

`processed/locomo/` is written by `python -m experiments.pipeline.process`; do not edit it by
hand. Every row starts with `workload` (`locomo-conv-43` = medium, 50 turns;
`locomo-conv-48` = long, 100 turns), `strategy`, `cache` and `replay` (1 = 2026-12-14, 2 and 3 =
2026-12-21; filter on it, or you add up several replays of the same arm).

| Table | One row per | Main columns |
|---|---|---|
| `conversations.csv` (60) | replay | `started_at` (UTC), `idle_watts`, CodeCarbon energy and emissions, raw file and its SHA-256 |
| `requests.csv` (5094) | model call | `kind` (`turn` or `summary`), `prompt_n` (newly prefilled tokens), `cache_n` (reused), `predicted_n` (decoded), `energy_j` (measured), `energy_adjusted_j` (idle subtracted), `fixed_length` (false for probes) |
| `answers.csv` (870) | probe answer | `gold`, `answer`, **`correct`** (judge), `explicit` (relative dates count as wrong), `judge_reason`, `excluded` (reason; leave these rows out of accuracy), `auto_correct` (token match, for comparison), `position`, `category` (2 = date question) |

`processed/rq1_cache/` (`python -m experiments.rq1_energy_growth.process tables`) has the same three tables for
the RQ1 conversation (`rq1-text`, 40 turns, full history; 2 / 80 / 18 rows), plus `open_answers.csv` (62):
the answers without a gold answer, with **`on_task`** (judge) instead of `correct`.
All RQ1 answers are forced to 64 tokens, so every row has `fixed_length` = true.

Energy of a conversation = sum of `energy_adjusted_j`, summary calls included. Exception: long rolling summary,
replay 3, has a wrong idle baseline ([why](../notes/data-collection.md#outcome-of-the-repeats-2026-12-21-written-after-the-measurement)); use `energy_j` there.

**Licence:** the LoCoMo dialogues (`workloads/locomo/`, quoted in the raw runs and `answers.csv`) are by
Maharana et al., ACL 2024, [arXiv:2402.17753](https://arxiv.org/abs/2402.17753),
[source](https://github.com/snap-research/locomo), CC BY-NC 4.0: non-commercial use with attribution.
Our workloads are excerpts with added recall questions.
