# Reduced RQ2 and RQ4 experiment

The original design scheduled 576 runs to cover four workload types, three
lengths, both cache settings, four strategies, and five repetitions of every
energy condition. The owner stopped the run after 68 completed records to
limit use of the measurement Mac. The reduced design selects one 40-turn
workload by existing energy and quality coverage before examining outcomes.
The saved `text` workload had all eight quality runs and five of eight energy
runs. Three supplemental runs completed the energy matrix on 2026-12-02
using the same M5 Pro, frozen history, model build, and stable 80% charge on AC.
Each arm represents one conversation replay, so the comparisons are descriptive.

## Regenerate the available results

From the repository root, render directly from the saved JSONs.

```sh
.venv/bin/python -m experiments.rq2_strategies.first_version.reduced
```

The [results directory](results/reduced/) contains RQ2 energy
and quality on `text` at 40 turns and RQ4 curves for `text` at 40 turns
and `tokenization` at 10 turns. The source manifest lists every input and
its SHA-256 digest. The RQ4 figures compare the summary strategies with
cached full history on the same workload.

On `text`, cached full history used 1,134 J of idle-adjusted energy and
scored 9/9 on the recall probes. Batch and rolling also scored 9/9 in both
cache arms. The window scored 4/9 in both arms. There was no crossing after
the first summary call for any summary arm through turn 40. On
`tokenization`, rolling reached turn 10 without sustained payback, and
batch made zero summary calls in that prefix.

## Recollect a missing 40-turn energy arm

With the same Mac, model, power settings and stable 80% charge on AC, run
the following in Terminal. It collects only the missing cached energy arms
for full history, batch summary and rolling summary. It reuses any of those
arms already saved on a previous attempt. Once the eight energy arms are
present, it renders the 40-turn RQ2 and RQ4 comparisons automatically.

```sh
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq2_strategies.first_version.reduced --collect
```

The original calibrated pilot qualified the setup. The capture checks the
same model, workload, configuration and power state. The original five
energy arms and the three supplemental arms were measured in separate
sessions, with an idle baseline paired to each run. Each energy value is
a single observation. The zero-width quartiles in the CSV reflect the
sample size of one. Energy uses fixed-length answers and quality uses
natural answers in separate replays. The findings cover these workload
prefixes. Repeatability and generalization remain open.
