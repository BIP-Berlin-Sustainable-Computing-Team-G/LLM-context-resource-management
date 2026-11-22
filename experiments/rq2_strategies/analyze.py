"""Compare whole-conversation energy and exact-match accuracy across strategies."""

from experiments.harness.analysis import (
    SPREAD_FIELDS, analysis_cli, plot_axes, save_plot, strategy_metrics, write_csv,
)

EXPERIMENT = "rq2_strategies"


def main():
    runs, target = analysis_cli(EXPERIMENT, EXPERIMENT)
    metrics = strategy_metrics(runs)
    fields = ["length", "strategy", "cache", "correct", "graded", "accuracy", "quality_runs"]
    rows = [{
        **{key: entry[key] for key in fields},
        **{f"energy_{name}": entry["energy"][name] for name in SPREAD_FIELDS},
        **{f"accuracy_{name}": entry["accuracy_spread"][name] for name in ("median", "q1", "q3", "iqr")},
    } for entry in metrics]
    write_csv(target / "strategies.csv", rows,
              [*fields, *(f"energy_{name}" for name in SPREAD_FIELDS),
               *(f"accuracy_{name}" for name in ("median", "q1", "q3", "iqr"))])

    positions = []
    for entry in metrics:
        for position, (correct, graded) in entry["positions"].items():
            positions.append({
                **{key: entry[key] for key in ("length", "strategy", "cache")},
                "position": position, "correct": correct, "graded": graded,
                "accuracy": correct / graded if graded else None,
            })
    write_csv(target / "accuracy_by_position.csv", positions,
              ["length", "strategy", "cache", "position", "correct", "graded", "accuracy"])

    for length in sorted({entry["length"] for entry in metrics}):
        subset = [entry for entry in metrics if entry["length"] == length]
        for metric, ylabel in (("energy", "Conversation energy (J)"), ("accuracy", "Exact-match accuracy")):
            fig, ax = plot_axes()
            labels = [f"{r['strategy']}\n{'on' if r['cache'] else 'off'}" for r in subset]
            if metric == "energy":
                medians = [r["energy"]["median"] for r in subset]
                intervals = [[m - r["energy"]["q1"] for m, r in zip(medians, subset)],
                             [r["energy"]["q3"] - m for m, r in zip(medians, subset)]]
                ax.bar(labels, medians, yerr=intervals, capsize=3)
            else:
                ax.bar(labels, [r["accuracy"] for r in subset])
                ax.set_ylim(0, 1)
            ax.set(xlabel="Strategy and cache setting", ylabel=ylabel, title=f"T = {length}")
            save_plot(fig, target / f"{metric}_t{length}.png")


if __name__ == "__main__":
    main()
