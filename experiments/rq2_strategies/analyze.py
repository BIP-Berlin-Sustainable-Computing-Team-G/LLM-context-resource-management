"""Compare whole-conversation energy and exact-match accuracy across strategies."""

from experiments.harness.analysis import (
    SPREAD_FIELDS, analysis_cli, plot_axes, quality_metrics, save_plot, strategy_metrics, write_csv,
)

EXPERIMENT = "rq2_strategies"
QUALITY_EXPERIMENT = "rq2_quality"
ACCURACY_FIELDS = ("length", "strategy", "cache", "correct", "graded", "accuracy", "quality_runs")
ACCURACY_SPREAD = ("median", "q1", "q3", "iqr")


def accuracy_row(entry):
    return {
        **{key: entry[key] for key in ACCURACY_FIELDS},
        **{f"accuracy_{name}": entry["accuracy_spread"][name] for name in ACCURACY_SPREAD},
    }


def quality_outputs(runs, metrics, target):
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

    probes = []
    for run in runs:
        condition = run["metadata"]["condition"]
        if condition["mode"] != "quality":
            continue
        summary_calls = 0
        for record in run["records"]:
            if record["kind"] == "summary":
                summary_calls += 1
            elif record["graded"]:
                probes.append({
                    **{key: condition[key] for key in ("conversation", "strategy", "cache", "repetition")},
                    "length": condition["turns"], "turn": record["turn"], "position": record["fact_position"],
                    "correct": record["grade"], "expected": record["expected"], "answer": record["text"],
                    "summary_calls_before_probe": summary_calls,
                })
    write_csv(target / "probes.csv", probes,
              ["length", "conversation", "strategy", "cache", "repetition", "turn", "position", "correct",
               "expected", "answer", "summary_calls_before_probe"])

    plots(metrics, target, "accuracy", "Exact-match accuracy")


def plots(metrics, target, metric, ylabel):
    for length in sorted({entry["length"] for entry in metrics}):
        subset = [entry for entry in metrics if entry["length"] == length]
        fig, ax = plot_axes()
        labels = [f"{r['strategy']}\n{'on' if r['cache'] else 'off'}" for r in subset]
        colors = ["#14636c" if row["cache"] else "#8c6561" for row in subset]
        if metric == "energy":
            medians = [r["energy"]["median"] for r in subset]
            intervals = [[m - r["energy"]["q1"] for m, r in zip(medians, subset)],
                         [r["energy"]["q3"] - m for m, r in zip(medians, subset)]]
            ax.bar(labels, medians, yerr=intervals, capsize=3, color=colors)
        else:
            ax.bar(labels, [r["accuracy"] for r in subset], color=colors)
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.set(xlabel="Strategy and cache setting", ylabel=ylabel, title=f"RQ2 · {length} turns")
        save_plot(fig, target / f"{metric}_t{length}.png")


def render_quality(runs, target):
    metrics = quality_metrics(runs)
    if not metrics:
        raise ValueError("No quality runs to render")
    write_csv(target / "accuracy.csv", [accuracy_row(entry) for entry in metrics],
              [*ACCURACY_FIELDS, *(f"accuracy_{name}" for name in ACCURACY_SPREAD)])
    quality_outputs(runs, metrics, target)


def render(runs, target):
    metrics = strategy_metrics(runs)
    rows = [{
        **accuracy_row(entry),
        **{f"energy_{name}": entry["energy"][name] for name in SPREAD_FIELDS},
    } for entry in metrics]
    write_csv(target / "strategies.csv", rows,
              [*ACCURACY_FIELDS, *(f"energy_{name}" for name in SPREAD_FIELDS),
               *(f"accuracy_{name}" for name in ACCURACY_SPREAD)])
    quality_outputs(runs, metrics, target)
    plots(metrics, target, "energy", "Idle-adjusted conversation energy (J)")


if __name__ == "__main__":
    render(*analysis_cli(EXPERIMENT, EXPERIMENT))
