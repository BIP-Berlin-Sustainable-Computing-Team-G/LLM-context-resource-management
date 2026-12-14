"""RQ2 table and RQ4 break-even for one LoCoMo invocation; reads raw JSONs, writes figures/rq2-locomo/.

One replay per arm: differences below the pilot CV are reported as not distinguishable.
"""

import argparse
from itertools import accumulate
import json
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, plot_axes, save_plot, write_csv
from experiments.harness.records import sha256

# Pilot coefficient of variation of whole-conversation energy (implementation.md, "Scope (fixed)").
PILOT_CV = {True: 0.052, False: 0.104}
STRATEGIES = ("full", "chunked_window", "periodic_summary")


def load(raw_dir, invocation):
    runs = {}
    for path in sorted(Path(raw_dir).glob(f"{invocation}-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        meta = run["metadata"]
        if meta["measurement_mismatches"] or meta["mode"] not in {"measure", "dry-run"}:
            raise ValueError(f"Not a valid measured run: {path}")
        key = meta["strategy"], meta["cache"]
        if key in runs:
            raise ValueError(f"Duplicate arm {key}: {path}")
        runs[key] = (path, run)
    if set(runs) != {(s, c) for s in STRATEGIES for c in (True, False)}:
        raise ValueError(f"Invocation {invocation} is incomplete: {sorted(runs)}")
    return runs


def per_turn(run):
    """Idle-adjusted energy per turn; a summary call counts towards the turn it precedes."""
    idle = run["metadata"]["idle"]["raw_watts"]
    totals = [0.0] * run["metadata"]["turns"]
    for record in run["records"]:
        totals[record["turn"] - 1] += adjusted_energy(record, idle)
    return totals


def answer_energy(run, turns):
    idle = run["metadata"]["idle"]["raw_watts"]
    return [adjusted_energy(r, idle) for r in run["records"] if r["kind"] == "turn" and r["turn"] in turns]


def arm_row(strategy, cache, run):
    idle = run["metadata"]["idle"]["raw_watts"]
    records = run["records"]
    answers = [r for r in records if r["kind"] == "turn"]
    summaries = [r for r in records if r["kind"] == "summary"]
    probes = [r for r in answers if r["correct"] is not None]
    by_class = {pos: [r for r in probes if r["position"] == pos] for pos in ("recent", "middle", "early")}
    carbon = run["codecarbon"] or {}
    return {
        "strategy": strategy, "cache": cache,
        "energy_j": sum(per_turn(run)),
        "summary_energy_j": sum(adjusted_energy(r, idle) for r in summaries),
        "codecarbon_energy_j": carbon.get("energy_j"), "codecarbon_emissions_g": (
            carbon["emissions_kg"] * 1000 if carbon.get("emissions_kg") is not None else None),
        "raw_energy_j": sum(r["energy_j"] for r in records),
        "prompt_tokens": sum(r["timings"]["prompt_n"] for r in records),
        "cached_tokens": sum(r["timings"]["cache_n"] for r in records),
        "decoded_tokens": sum(r["timings"]["predicted_n"] for r in records),
        "wall_s": sum(r["wall_s"] for r in records),
        "summaries": len(summaries), "summaries_at_cap": sum(r["hit_cap"] for r in summaries),
        "correct": sum(r["correct"] for r in probes), "probes": len(probes),
        **{f"correct_{pos}": f"{sum(r['correct'] for r in rows)}/{len(rows)}" for pos, rows in by_class.items()},
        "mean_f1": sum(r["f1"] for r in probes) / len(probes),
        "energy_per_correct_j": sum(per_turn(run)) / max(1, sum(r["correct"] for r in probes)),
    }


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
    full_on = list(accumulate(per_turn(runs["full", True][1])))
    rows, curves = [], {}
    for (strategy, cache), (_, run) in runs.items():
        curves[strategy, cache] = list(accumulate(per_turn(run)))
    for strategy in ("chunked_window", "periodic_summary"):
        for cache in (True, False):
            candidate = curves[strategy, cache]
            run = runs[strategy, cache][1]
            idle = run["metadata"]["idle"]["raw_watts"]
            summaries = [adjusted_energy(r, idle) for r in run["records"] if r["kind"] == "summary"]
            # Per-turn answer energy after the first summary point (turns 11-50), probes excluded.
            turns = {r["turn"] for r in run["records"] if r["kind"] == "turn" and r["turn"] > 10 and r["ignore_eos"]}
            mean_full = _mean(answer_energy(runs["full", cache][1], turns))
            mean_candidate = _mean(answer_energy(run, turns))
            for label, reference, ref_cache in (("full, same cache", curves["full", cache], cache),
                                                ("full, cache on", full_on, True)):
                rows.append({
                    "strategy": strategy, "cache": cache, "reference": label,
                    "final_delta_j": candidate[-1] - reference[-1],
                    "final_delta_pct": (100 * (candidate[-1] - reference[-1]) / reference[-1]
                                        if reference[-1] else None),
                    "noise_threshold_pct": 100 * PILOT_CV[ref_cache],
                    "sustained_payback_turn": sustained_payback(candidate, reference, PILOT_CV[ref_cache]),
                    "summary_calls": len(summaries),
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
    return sum(values) / len(values)


def plot(curves, rows, output):
    fig, ax = plot_axes()
    for (strategy, cache), curve in sorted(curves.items()):
        ax.plot(range(1, len(curve) + 1), curve, linestyle="-" if cache else "--",
                label=f"{strategy} / cache {'on' if cache else 'off'}")
    ax.set(xlabel="Turn", ylabel="Idle-adjusted cumulative energy (J)", title="RQ4 · LoCoMo conv-43, 50 turns")
    ax.legend(fontsize="small")
    save_plot(fig, output / "rq4_cumulative.png")

    fig, ax = plot_axes()
    for row in rows:
        ax.scatter(row["energy_j"], row["correct"], marker="o" if row["cache"] else "s")
        ax.annotate(f"{row['strategy']}\n{'on' if row['cache'] else 'off'}", (row["energy_j"], row["correct"]),
                    fontsize="x-small", xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)", ylabel="Probes correct (of 10)",
           title="RQ2 · energy vs recall, one replay per arm")
    save_plot(fig, output / "rq2_energy_vs_recall.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("invocation")
    parser.add_argument("--raw-dir", type=Path, default=Path("experiments/results/raw/rq2_locomo"))
    parser.add_argument("--output", type=Path, default=Path("figures/rq2-locomo"))
    args = parser.parse_args()
    runs = load(args.raw_dir, args.invocation)
    table = [arm_row(s, c, runs[s, c][1]) for s in STRATEGIES for c in (True, False)]
    write_csv(args.output / "rq2_arms.csv", table, list(table[0]))
    rows, curves = breakeven(runs)
    write_csv(args.output / "rq4_breakeven.csv", rows, list(rows[0]))
    write_csv(args.output / "rq4_cumulative.csv", [
        {"strategy": s, "cache": c, "turn": t, "cumulative_j": v}
        for (s, c), curve in sorted(curves.items()) for t, v in enumerate(curve, 1)
    ], ["strategy", "cache", "turn", "cumulative_j"])
    write_csv(args.output / "probes.csv", [
        {"strategy": s, "cache": c, "turn": r["turn"], "position": r["position"], "expected": r["expected"],
         "answer": r["text"], "f1": r["f1"], "recall": r["recall"], "correct": r["correct"],
         "hand_check": ""}
        for s in STRATEGIES for c in (True, False) for r in runs[s, c][1]["records"] if r["correct"] is not None
    ], ["strategy", "cache", "turn", "position", "expected", "answer", "f1", "recall", "correct", "hand_check"])
    write_csv(args.output / "sources.csv", [
        {"raw_path": str(path), "sha256": sha256(path)} for path, _ in runs.values()
    ], ["raw_path", "sha256"])
    plot(curves, table, args.output)
    for row in table:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
