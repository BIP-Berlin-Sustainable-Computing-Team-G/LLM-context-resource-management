"""RQ2: energy and answer quality of the context strategies.

Reads data/processed/locomo/. Every replay of an arm is reported; arms are compared within a round.
Plan and result: README.md in this folder.
"""

import argparse
from pathlib import Path

from experiments.harness.analysis import plot_axes, save_plot, write_csv
from experiments.pipeline.dataset import arm_row, arms, idle_unstable, length, load_replays, mean_range, replay_groups

RESULTS = Path("experiments/rq2_strategies/results")


def stable_prefix_turns(run):
    """Turns whose prompt extends the previous one: only these could reuse more than the system prompt."""
    turns = [r for r in run["records"] if r["kind"] == "turn"]
    return sum(r["extends_previous"] for r in turns), len(turns)


def summary_rows(groups):
    """One row per arm: every replay, mean and range, and the difference to full history of the same round."""
    tables = [{arm: arm_row(*arm, run) for arm, (_, run) in runs.items()} for _, runs in groups]
    rows = []
    for strategy, cache in arms(groups[0][1]):
        own = [table[strategy, cache] for table in tables]
        runs = [group[strategy, cache][1] for _, group in groups]
        energy = [row["energy_j"] for row in own]
        versus = [100 * (row["energy_j"] / table["full", cache]["energy_j"] - 1) for row, table in zip(own, tables)]
        disturbed = [run["metadata"].get("disturbed", False) for run in runs]
        used = [n for n, bad in enumerate(disturbed) if not bad]
        rows.append({
            "strategy": strategy, "cache": cache, "replays": len(own),
            **{f"energy_j_{n}": value for n, value in enumerate(energy, 1)},
            **{f"energy_j_{name}": value for name, value in mean_range([energy[n] for n in used]).items()},
            **{f"vs_full_pct_{n}": value for n, value in enumerate(versus, 1)},
            "same_sign": None if strategy == "full" else len({versus[n] > 0 for n in used}) == 1,
            **{f"codecarbon_over_powermetrics_{n}": row["codecarbon_energy_j"] / row["energy_j"]
               for n, row in enumerate(own, 1) if row["codecarbon_energy_j"]},
            **{f"raw_energy_j_{n}": row["raw_energy_j"] for n, row in enumerate(own, 1)},
            **{f"idle_watts_{n}": run["metadata"]["idle"]["raw_watts"] for n, run in enumerate(runs, 1)},
            **{f"idle_flag_{n}": idle_unstable(run) for n, run in enumerate(runs, 1)},
            **{f"disturbed_{n}": bad for n, bad in enumerate(disturbed, 1)},
            **{f"correct_{n}": row["correct"] for n, row in enumerate(own, 1)}, "probes": own[0]["probes"]})
    return rows


def plot(rows, output, title):
    """Mean energy with the range over the replays."""
    fig, ax = plot_axes()
    for row in rows:
        x, y = row["energy_j_mean"], row["correct_1"]
        ax.errorbar(x, y, xerr=[[x - row["energy_j_min"]], [row["energy_j_max"] - x]], capsize=2,
                    marker="o" if row["cache"] else "s")
        ax.annotate(f"{row['strategy']}\n{'on' if row['cache'] else 'off'}", (x, y),
                    fontsize="x-small", xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)", ylabel=f"Probes correct (of {rows[0]['probes']})",
           title=f"RQ2 · {title}, mean and range of {rows[0]['replays']} replay(s)")
    save_plot(fig, output / "rq2_energy_vs_correct.png")


def analyse(workload_id, groups, output):
    table = []
    for strategy, cache, replay, runs in ((*arm, n, runs) for arm in arms(groups[0][1]) for n, runs in groups):
        run = runs[strategy, cache][1]
        stable, total = stable_prefix_turns(run)
        table.append({**arm_row(strategy, cache, run), "replay": replay, "workload": workload_id,
                      "invocation": run["metadata"]["invocation_id"], "stable_prefix_turns": f"{stable}/{total}"})
    write_csv(output / "rq2_arms.csv", table, list(table[0]))
    summary = summary_rows(groups)
    write_csv(output / "rq2_replays.csv", summary, list(summary[0]))
    plot(summary, output, f"{workload_id}, {run['metadata']['turns']} turns")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for workload_id, replays in load_replays().items():
        groups = replay_groups(replays)
        analyse(workload_id, groups, args.output / length(groups[0][1]))


if __name__ == "__main__":
    main()
