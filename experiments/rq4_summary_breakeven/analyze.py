"""Find observed summary break-even turns against cached full history."""

from experiments.harness.analysis import (
    SPREAD_FIELDS, adjusted_energy, analysis_cli, cumulative_energy, first_crossing, grouped_runs, plot_axes,
    save_plot, spread, write_csv,
)

SOURCE = "rq2_strategies"
EXPERIMENT = "rq4_summary_breakeven"


def sustained_payback(candidate, baseline, eligible_turn):
    """First eligible turn cheaper through the observed end of the cohort."""
    if eligible_turn is None:
        return None
    start = None
    for turn in range(eligible_turn, len(baseline) + 1):
        if candidate[turn - 1] >= baseline[turn - 1]:
            start = None
        elif start is None:
            start = turn
    return start


def summary_cost_and_payback(group, medians, reference):
    t_star = first_crossing(medians, reference)
    status = "no_crossing" if t_star is None else ("already_below_at_t1" if t_star == 1 else "crossed")
    summaries = [[row for row in run["records"] if row["kind"] == "summary"] for run in group]
    eligible = max(rows[0]["turn"] for rows in summaries) if all(summaries) else None
    after_summary = None
    if eligible is not None:
        offset = first_crossing(medians[eligible - 1:], reference[eligible - 1:])
        if offset is not None:
            after_summary = eligible - 1 + offset
    costs = spread(
        sum(adjusted_energy(row, run["metadata"]["idle"]["raw_watts"]) for row in rows)
        for run, rows in zip(group, summaries)
    )
    return {
        "t_star": t_star, "status": status, "all_runs_summarized_by": eligible,
        "first_crossing_after_summary": after_summary,
        "sustained_payback": sustained_payback(medians, reference, eligible),
        "runs_with_summary": sum(map(bool, summaries)), "runs": len(group),
        "summary_calls_median": spread(map(len, summaries))["median"],
        "summary_energy_median_j": costs["median"],
        "summary_energy_q1_j": costs["q1"], "summary_energy_q3_j": costs["q3"],
        "final_delta_j": medians[-1] - reference[-1],
    }


def render(runs, target):
    groups = grouped_runs(runs)
    curves, crossings = [], []
    cohorts = sorted({length for length, _, _, mode in groups if mode == "energy"})
    for length in cohorts:
        cohorts_to_plot = [("full", True), ("batch", True), ("rolling", True),
                           ("batch", False), ("rolling", False)]
        fig, ax = plot_axes()
        reference = None
        for strategy, cache in cohorts_to_plot:
            group = groups.get((length, strategy, cache, "energy"))
            if not group:
                raise ValueError(f"Missing RQ4 comparison {strategy}, cache={cache}, T={length}")
            stats = [spread(series) for series in zip(*(cumulative_energy(run) for run in group))]
            medians = [stat["median"] for stat in stats]
            keys = {"length": length, "strategy": strategy, "cache": cache}
            turns = list(range(1, length + 1))
            curves.extend({**keys, "turn": turn, **stat} for turn, stat in zip(turns, stats))
            line, = ax.plot(turns, medians, linestyle="-" if cache else "--",
                            label=f"{strategy} / cache {'on' if cache else 'off'}")
            ax.fill_between(turns, [s["q1"] for s in stats], [s["q3"] for s in stats],
                            color=line.get_color(), alpha=0.12)
            if reference is None:
                reference = medians
                continue
            outcome = summary_cost_and_payback(group, medians, reference)
            crossings.append({**keys, **outcome})
            payback = outcome["sustained_payback"]
            if payback is not None:
                ax.scatter(payback, medians[payback - 1], color=line.get_color(), zorder=3)
        ax.set(xlabel="Turn", ylabel="Idle-adjusted cumulative energy (J)", title=f"RQ4 · {length} turns")
        ax.legend(fontsize="small")
        save_plot(fig, target / f"breakeven_t{length}.png")
    write_csv(target / "cumulative.csv", curves, ["length", "strategy", "cache", "turn", *SPREAD_FIELDS])
    write_csv(target / "breakeven.csv", crossings, ["length", "strategy", "cache", "t_star", "status",
                                               "all_runs_summarized_by", "first_crossing_after_summary",
                                               "sustained_payback", "runs_with_summary", "runs",
                                               "summary_calls_median", "summary_energy_median_j",
                                               "summary_energy_q1_j", "summary_energy_q3_j", "final_delta_j"])
    for row in crossings:
        if not runs[0]["metadata"]["dry_run"] and row["length"] == cohorts[-1] and row["status"] == "no_crossing":
            print(f"No crossing through T={row['length']} for {row['strategy']} (cache={row['cache']}). "
                  "Longer conversations are needed to test beyond this range.")


if __name__ == "__main__":
    render(*analysis_cli(SOURCE, EXPERIMENT))
