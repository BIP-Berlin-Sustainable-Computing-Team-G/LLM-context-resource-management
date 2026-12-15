# Data

| Folder | Content |
|---|---|
| `raw/locomo/` | the 20 measured replays, one JSON each. **Never edit.** |
| `raw/locomo_pilot/`, `raw/locomo_incomplete/` | cache checks without energy; a run stopped after 3 arms. Not analysed. |
| `raw/rq1_cache/` | the two RQ1 replays (cache off, cache on) |
| `raw/first_version/` | runs on the scripted conversations |
| `judge/locomo_grades.json` | 0/1 grades by Claude Sonnet 5.5 with the rules and a reason per answer |
| **`processed/locomo/`** | **start here:** filtered tables with the grades joined |
| `workloads/` | the replayed conversations (LoCoMo, scripted, RQ1 long replies) |

`processed/locomo/` is written by `python -m experiments.pipeline.process`; do not edit it by
hand. Every row starts with `workload` (`locomo-conv-43` = medium, 50 turns;
`locomo-conv-48` = long, 100 turns), `strategy` and `cache`.

| Table | One row per | Main columns |
|---|---|---|
| `conversations.csv` (20) | replay | `idle_watts`, CodeCarbon energy and emissions, raw file and its SHA-256 |
| `requests.csv` (1698) | model call | `kind` (`turn` or `summary`), `prompt_n` (newly prefilled tokens), `cache_n` (reused), `predicted_n` (decoded), `energy_j` (measured), `energy_adjusted_j` (idle subtracted), `fixed_length` (false for probes) |
| `answers.csv` (290) | probe answer | `gold`, `answer`, **`correct`** (judge), `explicit` (relative dates count as wrong), `judge_reason`, `excluded` (reason; leave these rows out of accuracy), `auto_correct` (token match, for comparison), `position`, `category` (2 = date question) |

Energy of a conversation = sum of `energy_adjusted_j`, summary calls included.

**Licence:** the LoCoMo dialogues (`workloads/locomo/`, quoted in the raw runs and `answers.csv`) are by
Maharana et al., ACL 2024, [arXiv:2402.17753](https://arxiv.org/abs/2402.17753),
[source](https://github.com/snap-research/locomo), CC BY-NC 4.0: non-commercial use with attribution.
Our workloads are excerpts with added recall questions.
