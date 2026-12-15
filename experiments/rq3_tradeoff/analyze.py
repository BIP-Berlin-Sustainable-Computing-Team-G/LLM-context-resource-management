"""RQ3: energy per correct answer and the energy-accuracy Pareto front.

Reads data/processed/locomo/. One replay per arm. Plan and result: README.md in this folder.
"""

import argparse
from pathlib import Path

from experiments.harness.analysis import plot_axes, save_plot, write_csv
from experiments.pipeline.dataset import CACHE_OFF_ONLY, PILOT_CV, STRATEGIES, arm_row, arms, length, load

RESULTS = Path("experiments/rq3_tradeoff/results")


def dominated_by(arms):
    """{label: sorted labels that dominate it}; arms = {label: (energy, accuracy)}, lower energy is better."""
    result = {}
    for label, (energy, accuracy) in arms.items():
        result[label] = sorted(
            other for other, (e, a) in arms.items()
            if other != label and e <= energy and a >= accuracy and (e < energy or a > accuracy))
    return result


def per_correct(value, correct):
    return value / correct if value is not None and correct else None


def analyse(workload_id, runs, output):
    rows = []
    for strategy, cache in arms(runs):
        path, run = runs[strategy, cache]
        arm = arm_row(strategy, cache, run)
        rows.append({
            "strategy": strategy, "cache": cache, "energy_j": arm["energy_j"],
            "accuracy": arm["correct"] / arm["probes"], "correct": arm["correct"], "probes": arm["probes"],
            "energy_per_correct_j": per_correct(arm["energy_j"], arm["correct"]),
            "codecarbon_energy_per_correct_j": per_correct(arm["codecarbon_energy_j"], arm["correct"]),
            "codecarbon_g_co2_per_correct": per_correct(arm["codecarbon_emissions_g"], arm["correct"]),
            "correct_temporal": arm["correct_temporal"], "correct_other": arm["correct_other"],
            "correct_explicit": arm["correct_explicit"], "correct_auto": arm["correct_auto"],
            "cache_on_measured": strategy not in CACHE_OFF_ONLY,
            "energy_noise_threshold_pct": 100 * PILOT_CV[cache],
            "invocation": run["metadata"]["invocation_id"], "raw_path": str(path)})
    label = lambda row: f"{row['strategy']}/{'on' if row['cache'] else 'off'}"
    dominance = dominated_by({label(r): (r["energy_j"], r["accuracy"]) for r in rows})
    for row in rows:
        row["pareto_optimal"] = not dominance[label(row)]
        row["dominated_by"] = " ".join(dominance[label(row)])
    write_csv(output / "rq3_tradeoff.csv", rows, list(rows[0]))

    fig, ax = plot_axes()
    for row in rows:
        color = f"C{STRATEGIES.index(row['strategy'])}"
        note = "" if row["cache_on_measured"] else " (off only)"
        ax.scatter(row["energy_j"], row["accuracy"], marker="o" if row["cache"] else "s", s=60 if row["cache"] else 40,
                   facecolors=color if row["pareto_optimal"] else "none", edgecolors=color,
                   label=label(row) + note)
    fig.legend(fontsize="x-small", ncol=3, loc="outside lower center")
    front = sorted((r for r in rows if r["pareto_optimal"]), key=lambda r: r["energy_j"])
    ax.step([r["energy_j"] for r in front], [r["accuracy"] for r in front], "k--", lw=0.8, where="post")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)",
           ylabel=f"Accuracy (of {rows[0]['probes']} probes, graded by Claude Sonnet 5.5)", ylim=(-0.05, 1.05),
           title=f"RQ3 · {workload_id}, one replay per arm")
    ax.text(0.99, 0.01, "filled = Pareto-optimal · circle = cache on · square = cache off",
            transform=ax.transAxes, ha="right", va="bottom", fontsize="x-small")
    save_plot(fig, output / "rq3_pareto.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for workload_id, runs in load().items():
        analyse(workload_id, runs, args.output / length(runs))


if __name__ == "__main__":
    main()
