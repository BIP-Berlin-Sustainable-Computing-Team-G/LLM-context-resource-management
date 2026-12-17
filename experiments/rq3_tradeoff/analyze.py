"""Analyze the RQ3 energy--accuracy trade-off.

Input: the filtered LoCoMo tables (data/processed/locomo/), or with --input an RQ2 ``strategies.csv``
of the first version.
"""

import argparse
from pathlib import Path
import pandas as pd

from experiments.harness.analysis import plot_axes, save_plot
from experiments.pipeline.dataset import CACHE_OFF_ONLY, arm_row, load


RESULTS = Path("experiments/rq3_tradeoff/results")

KEYS = ["length", "strategy", "cache"]
TRADEOFF_COLUMNS = [
    "length", "strategy", "cache", "energy_j", "correct", "graded", "accuracy",
    "energy_per_correct_j", "pareto_optimal",
]

COLORS = {
    "batch": "tab:blue",
    "full": "tab:orange",
    "rolling": "tab:green",
    "window": "tab:red",
    "batch_summary": "tab:blue",
    "rolling_summary": "tab:green",
    "sliding_window": "tab:red",
    "chunked_window": "tab:purple",
    "periodic_summary": "tab:brown",
}


def normalize_cache(values):
    """Convert the Boolean strings used by RQ2 CSV files to pandas booleans."""
    mapping = {"true": True, "1": True, "on": True,
               "false": False, "0": False, "off": False}
    normalized = values.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        invalid = values[normalized.isna()].unique().tolist()
        raise ValueError(f"Invalid cache values: {invalid}")
    return normalized.astype(bool)

def read_strategies_csv(path):
    """Read RQ2 results from ``strategies.csv`` file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"RQ2 strategies.csv not found: {path}")
    table = pd.read_csv(path)
    required = {"length", "strategy", "cache", "correct", "graded", "accuracy",
                "energy_median"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    return (table.assign(
        cache=normalize_cache(table["cache"]),
        energy_j=pd.to_numeric(table["energy_median"], errors="raise"),
    )[[*KEYS, "energy_j", "correct", "graded", "accuracy"]]
            .sort_values(KEYS)
            .reset_index(drop=True))

def read_filtered_data():
    """One row per measured arm of the LoCoMo runs, graded by the LLM judge."""
    rows = []
    for runs in load().values():
        for (strategy, cache), (_, run) in runs.items():
            arm = arm_row(strategy, cache, run)
            rows.append({"length": run["metadata"]["turns"], "strategy": strategy, "cache": cache,
                         "energy_j": arm["energy_j"], "correct": arm["correct"], "graded": arm["probes"],
                         "accuracy": arm["correct"] / arm["probes"]})
    return pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)

def add_rq3_metrics(data):
    """Add energy per correct answer and the length-specific Pareto label."""
    result = data.copy()
    result["energy_per_correct_j"] = result["energy_j"].div(
        result["correct"].where(result["correct"].ne(0))
    )
    result["pareto_optimal"] = False

    complete = result[result["energy_j"].notna() & result["accuracy"].notna()]
    for conversation_length in complete["length"].unique():
        front = pareto_optimal(result, conversation_length)
        result.loc[front.index, "pareto_optimal"] = True
    return result

def pareto_optimal(data, conversation_length):
    """Return Pareto optimal conditions. Energy is minimized and accuracy is maximized."""
    pareto_df = data.copy()
    pareto_df = pareto_df[pareto_df["length"].eq(conversation_length)]
    pareto_df = pareto_df[
        pareto_df["energy_j"].notna() & pareto_df["accuracy"].notna()
    ]

    pareto_indices = []
    for index, row in pareto_df.iterrows():
        is_dominated = False
        for other_index, other_row in pareto_df.iterrows():
            if index == other_index:
                continue
            no_worse = (
                other_row["energy_j"] <= row["energy_j"]
                and other_row["accuracy"] >= row["accuracy"]
            )
            strictly_better = (
                other_row["energy_j"] < row["energy_j"]
                or other_row["accuracy"] > row["accuracy"]
            )
            if no_worse and strictly_better:
                is_dominated = True
                break
        if not is_dominated:
            pareto_indices.append(index)

    return pareto_df.loc[pareto_indices]

def plot_pareto_front(data, conversation_length, output_path):
    subset = data[data["length"].eq(conversation_length)].dropna(
        subset=["energy_j", "accuracy"]
    )

    if subset.empty:
        return False

    fig, ax = plot_axes()

    for (strategy, cache), group in subset.groupby(["strategy", "cache"]):
        color = COLORS[strategy]
        ax.scatter(
            group["energy_j"],
            group["accuracy"],
            marker="o" if cache else "s",
            facecolors="none" if cache else color,
            edgecolors=color,
            s=65 if cache else 25,
            label=f"{strategy} / {'on' if cache else 'off'}",
            zorder=4 if cache else 3,
        )

    front = subset[subset["pareto_optimal"]].sort_values("energy_j")
    ax.plot(front["energy_j"], front["accuracy"], "k--", lw=1)

    for _, row in front.iterrows():
        ax.annotate(
            "Pareto-optimal",
            (row["energy_j"], row["accuracy"]),
            xytext=(16, -30),
            textcoords="offset points",
            fontsize=9,
            arrowprops=dict(arrowstyle="-", lw=0.8),
        )

    ax.set(
        xlabel="Idle-adjusted energy per conversation (J)",
        ylabel="Accuracy",
        title=f"{conversation_length} turns",
        ylim=(-0.02, 1.05),
    )
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8, ncol=2, frameon=False)

    save_plot(fig, output_path)
    return True

def coverage_table(data):
    """Summarize how many of the planned RQ3 conditions are complete (some strategies run only without cache)."""
    complete = data["energy_j"].notna() & data["accuracy"].notna()
    coverage = (data.assign(complete=complete)
                    .groupby("length", as_index=False)
                    .agg(conditions=("strategy", "size"),
                         complete_conditions=("complete", "sum")))
    strategies = data.groupby("length")["strategy"].unique()
    coverage["expected_conditions"] = [
        sum(1 if strategy in CACHE_OFF_ONLY else 2 for strategy in strategies[length])
        for length in coverage["length"]
    ]
    coverage["complete_for_pareto"] = (
        coverage["complete_conditions"] == coverage["expected_conditions"]
    )
    return coverage

def best_energy_per_correct(data):
    """Return conditions minimizing energy per correct answer."""
    valid = data.dropna(
        subset=[
            "energy_j",
            "accuracy",
            "energy_per_correct_j",
        ]
    ).copy()

    minimum = valid.groupby("length")[
        "energy_per_correct_j"
    ].transform("min")

    best = valid[
        valid["energy_per_correct_j"].eq(minimum)
    ]

    return best[
        [
            "length",
            "strategy",
            "cache",
            "energy_per_correct_j",
            "accuracy",
            "energy_j",
            "pareto_optimal",
        ]
    ].sort_values(KEYS)


def render(conditions, target):
    """Write RQ3 tables and one Pareto plot per available length."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    data = add_rq3_metrics(conditions)

    data[TRADEOFF_COLUMNS].to_csv(target / "tradeoffs.csv", index=False)
    coverage = coverage_table(data)
    coverage.to_csv(target / "coverage.csv", index=False)

    best = best_energy_per_correct(data)

    best.to_csv(
        target / "best_energy_per_correct.csv",
        index=False,
    )

    for conversation_length in sorted(data["length"].dropna().unique()):
        plot_pareto_front(data, int(conversation_length),
                          target / f"pareto_t{int(conversation_length)}.png")

    for _, row in coverage.iterrows():
        if not row["complete_for_pareto"]:
            print(f"RQ3 incomplete for T={int(row['length'])}: "
                  f"{int(row['complete_conditions'])}/{int(row['expected_conditions'])} complete conditions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="strategies.csv of the first version instead of the filtered data")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    render(read_strategies_csv(args.input) if args.input else read_filtered_data(), args.output)


if __name__ == "__main__":
    main()
