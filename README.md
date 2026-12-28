# Context Windows & KV-Cache Reuse

Student research project (Sustainable Computing, TU Berlin, Erasmus, 2026/27).

> How much energy can context management and KV-cache reuse save in multi-turn
> conversations, and what does it cost in answer quality?

| Question | Plan, analysis, results |
|---|---|
| RQ1 Energy growth with conversation length | [`experiments/rq1_energy_growth/`](experiments/rq1_energy_growth/) |
| RQ2 Context strategies compared | [`experiments/rq2_strategies/`](experiments/rq2_strategies/) |
| RQ3 Best energy–quality combination | [`experiments/rq3_tradeoff/`](experiments/rq3_tradeoff/) |
| RQ4 Break-even of summaries | [`experiments/rq4_summary_breakeven/`](experiments/rq4_summary_breakeven/) |

| Folder | Content |
|---|---|
| [`notes/`](notes/) | [research questions](notes/research-questions.md), [design](notes/design.md), [data collection](notes/data-collection.md), [study guide](notes/study-guide.md) |
| [`data/`](data/) | raw runs, judge grades, **filtered tables to work with**, conversations |
| [`experiments/`](experiments/) | what was run and how to reproduce it |
| [`papers/`](papers/) | the four papers with our summaries |
| [`poster/`](poster/) | Phase 1 poster |
| [`report/`](report/) | Phase 2 report, see below |

## Report: where the current version is

| What | Where |
|---|---|
| **Text, edit only here** | [`report/report.md`](report/report.md). RQ1 and RQ3 are open TODO boxes for Lena and Valeriia. |
| LaTeX (Springer LNCS) | [`report/main.tex`](report/main.tex) and [`report/sections/`](report/sections/), generated from `report.md` by [`md_to_tex.py`](report/md_to_tex.py) |
| Tables and plots | [`report/tables/`](report/tables/) and `report/figures/*.pdf`, generated from `data/processed/` by [`build_assets.py`](report/build_assets.py). The diagrams in `report/figures/*.tex` are written by hand. |
| References | [`report/references.bib`](report/references.bib) |
| Numbers behind the text | READMEs of [RQ1](experiments/rq1_energy_growth/README.md), [RQ2](experiments/rq2_strategies/README.md), [RQ3](experiments/rq3_tradeoff/README.md), [RQ4](experiments/rq4_summary_breakeven/README.md); how they were measured: [`notes/data-collection.md`](notes/data-collection.md) |
| PDF | not in the repository; build it with step 3 of [Reproduce](experiments/README.md#reproduce), or upload `report/` to Overleaf |

After every change in `report.md`, run `python report/md_to_tex.py` and commit both. A test fails if they differ.

Course brief: [`BIP-note-topic-requirements.txt`](BIP-note-topic-requirements.txt). Repository rules: [`CLAUDE.md`](CLAUDE.md).
