"""RQ4: cumulative energy of the strategies and the break-even of summaries.

Reads data/processed/locomo/. The break-even is computed separately for every round of replays.
Plan and result: README.md in this folder.
"""

import argparse
from itertools import accumulate
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, plot_axes, save_plot, write_csv
from experiments.pipeline.dataset import PILOT_CV, length, load_replays, per_turn, replay_groups

RESULTS = Path("experiments/rq4_summary_breakeven/results")


def answer_energy(run, turns):
    idle = run["metadata"]["idle"]["raw_watts"]
    return [adjusted_energy(r, idle) for r in run["records"] if r["kind"] == "turn" and r["turn"] in turns]


def sustained_payback(candidate, reference, cv):
    """First turn from which the candidate stays below the reference by more than cv x reference."""
    start = None
    for turn, (value, ref) in enumerate(zip(candidate, reference), 1):
        if ref - value > cv * ref:
            start = start or turn
        else:
            start = None
    return start


def t_star(summary_cost, turn_full, turn_summary):
    """Turns one summary needs to pay for itself: E_summary / (E_turn,full - E_turn,summary).

    An extrapolation from measured per-turn means, not an observation. None if there is no saving.
    """
    saving = turn_full - turn_summary
    return summary_cost / saving if saving > 0 else None


def breakeven(runs):
    curves = {key: list(accumulate(per_turn(run))) for key, (_, run) in runs.items()}
    rows = []
    for (strategy, cache), (_, run) in sorted(runs.items()):
        if strategy == "full":
            continue
        candidate = curves[strategy, cache]
        idle = run["metadata"]["idle"]["raw_watts"]
        summaries = [adjusted_energy(r, idle) for r in run["records"] if r["kind"] == "summary"]
        # Fixed-length answers after turn 10 (probes excluded): per-turn cost without summary calls.
        turns = {r["turn"] for r in run["records"] if r["kind"] == "turn" and r["turn"] > 10 and r["ignore_eos"]}
        mean_full = _mean(answer_energy(runs["full", cache][1], turns))
        mean_candidate = _mean(answer_energy(run, turns))
        for label, ref_cache in (("full, same cache", cache), ("full, cache on", True)):
            if label == "full, cache on" and cache:
                continue
            reference = curves["full", ref_cache]
            rows.append({
                "strategy": strategy, "cache": cache, "disturbed": run["metadata"].get("disturbed", False),
                "reference": label,
                "final_delta_j": candidate[-1] - reference[-1],
                "final_delta_pct": (100 * (candidate[-1] - reference[-1]) / reference[-1]
                                    if reference[-1] else None),
                "noise_threshold_pct": 100 * PILOT_CV[ref_cache],
                "sustained_payback_turn": sustained_payback(candidate, reference, PILOT_CV[ref_cache]),
                "summary_calls": len(summaries),
                "summary_energy_j": sum(summaries),
                "summary_energy_per_call_j": _mean(summaries) if summaries else None,
                "answer_energy_full_j": mean_full if label == "full, same cache" else None,
                "answer_energy_strategy_j": mean_candidate,
                "t_star_turns_extrapolated": (
                    t_star(_mean(summaries), mean_full, mean_candidate)
                    if summaries and label == "full, same cache" else None),
            })
    return rows, curves


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def plot(rounds, output, title):
    """rounds: the curves of every replay, without disturbed ones. Lines: mean; bands: range."""
    fig, ax = plot_axes()
    for strategy, cache in sorted(rounds[0]):
        points = list(zip(*(curves[strategy, cache] for curves in rounds if (strategy, cache) in curves)))
        turns = range(1, len(points) + 1)
        line, = ax.plot(turns, [_mean(p) for p in points], linestyle="-" if cache else "--",
                        label=f"{strategy} / cache {'on' if cache else 'off'}")
        ax.fill_between(turns, [min(p) for p in points], [max(p) for p in points], color=line.get_color(),
                        alpha=0.2, lw=0)
    ax.set(xlabel="Turn", ylabel="Idle-adjusted cumulative energy (J)", title=f"RQ4 · {title}")
    ax.legend(fontsize="x-small")
    save_plot(fig, output / "rq4_cumulative.png")


def analyse(workload_id, groups, output):
    results = [(replay, *breakeven(runs)) for replay, runs in groups]
    rows = [{"replay": replay, **row} for replay, table, _ in results for row in table]
    write_csv(output / "rq4_breakeven.csv", rows, list(rows[0]))
    write_csv(output / "rq4_cumulative.csv", [
        {"replay": replay, "strategy": s, "cache": c, "turn": t, "cumulative_j": v}
        for replay, _, curves in results for (s, c), curve in sorted(curves.items()) for t, v in enumerate(curve, 1)
    ], ["replay", "strategy", "cache", "turn", "cumulative_j"])
    rounds = [{arm: curve for arm, curve in curves.items() if not runs[arm][1]["metadata"].get("disturbed")}
              for (_, runs), (*_, curves) in zip(groups, results)]
    plot(rounds, output, f"{workload_id}, {len(rounds[0]['full', True])} turns, {len(rounds)} replay(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for workload_id, replays in load_replays().items():
        groups = replay_groups(replays)
        analyse(workload_id, groups, args.output / length(groups[0][1]))


if __name__ == "__main__":
    main()
