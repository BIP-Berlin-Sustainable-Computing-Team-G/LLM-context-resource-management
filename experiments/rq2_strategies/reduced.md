# Reduced RQ2 and RQ4 experiment

The original design scheduled 576 runs to cover four workload types, three
lengths, both cache settings, four strategies, and five repetitions of every
energy condition. The owner stopped the run after 68 completed records to
limit use of the measurement Mac. The reduced design selects one 40-turn
workload by existing energy and quality coverage before examining outcomes.
The `text` workload has all eight quality runs and five of eight energy runs.
Each arm represents one conversation replay, so the comparisons are descriptive.

## Regenerate the available results

From the repository root, render directly from the saved JSONs.

```sh
.venv/bin/python -m experiments.rq2_strategies.reduced
```

The [results directory](../../figures/rq2-rq4-reduced/) contains the complete
quality chart for `text` at 40 turns, a measured-energy coverage table, and a
matched RQ4 comparison on `tokenization` at 10 turns. The source manifest lists
every input and its SHA-256 digest. The RQ4 figure compares the summary
strategies against cached full history on the same workload. Rolling paid
no sustained energy cost back within 10 turns. Batch never triggered a
summary in that cohort, so the batch curves cannot establish payback.

## Complete the reduced 40-turn comparison

With the same Mac, model, power settings and stable 80% charge on AC, run
the following in Terminal. It collects only the missing cached energy arms
for full history, batch summary and rolling summary. It reuses any of those
arms already saved on a previous attempt. Once the eight energy arms are
present, it renders the 40-turn RQ2 and RQ4 comparisons automatically.

```sh
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq2_strategies.reduced --collect
```

The original calibrated pilot qualified the setup. The capture checks the
same model, workload, configuration and power state. One additional
measured run per missing arm keeps the comparison balanced. The reduced
design supports a case study on these workload prefixes. Treat a crossing
as an observed turn in one replay, with repeatability and generalization
left open.
