"""RQ2: energy and answer quality of the context strategies.

Reads data/processed/locomo/. One replay per arm. Plan and result: README.md in this folder.
"""

import argparse
from pathlib import Path

from experiments.harness.analysis import plot_axes, save_plot, write_csv
from experiments.pipeline.dataset import arm_row, arms, length, load

RESULTS = Path("experiments/rq2_strategies/results")


def stable_prefix_turns(run):
    """Turns whose prompt extends the previous one: only these could reuse more than the system prompt."""
    turns = [r for r in run["records"] if r["kind"] == "turn"]
    return sum(r["extends_previous"] for r in turns), len(turns)


def plot(rows, output, title):
    fig, ax = plot_axes()
    for row in rows:
        ax.scatter(row["energy_j"], row["correct"], marker="o" if row["cache"] else "s")
        ax.annotate(f"{row['strategy']}\n{'on' if row['cache'] else 'off'}", (row["energy_j"], row["correct"]),
                    fontsize="x-small", xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)", ylabel=f"Probes correct (of {rows[0]['probes']})",
           title=f"RQ2 · {title}, one replay per arm")
    save_plot(fig, output / "rq2_energy_vs_correct.png")


def analyse(workload_id, runs, output):
    table = []
    for strategy, cache in arms(runs):
        run = runs[strategy, cache][1]
        stable, total = stable_prefix_turns(run)
        table.append({**arm_row(strategy, cache, run), "workload": workload_id,
                      "invocation": run["metadata"]["invocation_id"], "stable_prefix_turns": f"{stable}/{total}"})
    write_csv(output / "rq2_arms.csv", table, list(table[0]))
    plot(table, output, f"{workload_id}, {run['metadata']['turns']} turns")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for workload_id, runs in load().items():
        analyse(workload_id, runs, args.output / length(runs))


if __name__ == "__main__":
    main()
