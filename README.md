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
| [`report/`](report/) | Phase 2 report (LaTeX, Springer LNCS). Write in `report.md`; `md_to_tex.py` turns it into `sections/`. RQ1 and RQ3 are open boxes for Lena and Valeriia. |

Course brief: [`BIP-note-topic-requirements.txt`](BIP-note-topic-requirements.txt). Repository rules: [`CLAUDE.md`](CLAUDE.md).
