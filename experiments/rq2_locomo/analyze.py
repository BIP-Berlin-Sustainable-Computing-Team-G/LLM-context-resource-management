"""RQ2 tables and RQ4 break-even for the LoCoMo re-run; reads raw JSONs, writes figures/rq2-locomo/.

Several invocations can be combined (the medium arms were measured in two sessions).
One replay per arm: differences below the pilot CV are reported as not distinguishable.
"""

import argparse
from collections import defaultdict
from itertools import accumulate
import json
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, plot_axes, save_plot, write_csv
from experiments.harness.records import sha256
from experiments.rq2_locomo.judge import GRADES, apply_grades
from experiments.rq2_locomo.workload import f1, recall

CORRECT_RECALL = 0.5
TEMPORAL = 2  # LoCoMo category of date questions

# Pilot coefficient of variation of whole-conversation energy (implementation.md, "Scope (fixed)").
# Measured on the earlier scripted workload, not on LoCoMo.
PILOT_CV = {True: 0.052, False: 0.104}
STRATEGIES = ("full", "chunked_window", "sliding_window", "periodic_summary", "batch_summary", "rolling_summary")
SUMMARIES = ("periodic_summary", "batch_summary", "rolling_summary")
LENGTH = {50: "medium", 100: "long"}


def regrade(run):
    """Grade probes from the raw answers with the current metric (raw files stay unchanged)."""
    workload = json.loads(Path(run["metadata"]["workload_path"]).read_text(encoding="utf-8"))
    if workload["id"] != run["metadata"]["workload_id"]:
        raise ValueError("Workload file does not match the run")
    for record in run["records"]:
        if record["kind"] == "turn" and record["expected"] is not None:
            found = recall(record["text"], record["expected"])
            record.update(recall=found, f1=f1(record["text"], record["expected"]),
                          correct=found >= CORRECT_RECALL,
                          category=workload["turns"][record["turn"] - 1]["category"])


def load(raw_dirs, invocations, grades=GRADES):
    """{workload_id: {(strategy, cache): (path, run)}} from complete, check-passing runs.

    Probes carry the judge's grade; grades=None keeps the automatic one.
    """
    workloads = defaultdict(dict)
    for invocation in invocations:
        paths = sorted(path for raw_dir in raw_dirs for path in Path(raw_dir).glob(f"{invocation}-*.json"))
        if not paths:
            raise ValueError(f"No raw runs for invocation {invocation}")
        for path in paths:
            run = json.loads(path.read_text(encoding="utf-8"))
            meta = run["metadata"]
            if meta["measurement_mismatches"] or meta["mode"] not in {"measure", "dry-run"}:
                raise ValueError(f"Not a valid measured run: {path}")
            regrade(run)
            key = meta["strategy"], meta["cache"]
            if key in workloads[meta["workload_id"]]:
                raise ValueError(f"Duplicate arm {meta['workload_id']} {key}: {path}")
            workloads[meta["workload_id"]][key] = (path, run)
    for workload_id, runs in workloads.items():
        if ("full", True) not in runs or ("full", False) not in runs:
            raise ValueError(f"{workload_id}: full history with and without cache is required")
    if grades is not None:
        apply_grades(workloads, json.loads(Path(grades).read_text(encoding="utf-8"))["grades"])
    return dict(workloads)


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
    correct = sum(r["correct"] for r in probes)
    judged = any("auto_correct" in r for r in probes)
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
        "correct": correct, "probes": len(probes),
        **{f"correct_{pos}": f"{sum(r['correct'] for r in rows)}/{len(rows)}" for pos, rows in by_class.items()},
        "correct_temporal": f"{sum(r['correct'] for r in probes if r.get('category') == TEMPORAL)}"
                            f"/{sum(r.get('category') == TEMPORAL for r in probes)}",
        "correct_other": f"{sum(r['correct'] for r in probes if r.get('category') != TEMPORAL)}"
                         f"/{sum(r.get('category') != TEMPORAL for r in probes)}",
        "correct_explicit": sum(r["explicit"] for r in probes) if judged else None,
        "correct_auto": sum(r["auto_correct"] for r in probes) if judged else None,
        "mean_f1": sum(r["f1"] for r in probes) / len(probes),
        "energy_per_correct_j": sum(per_turn(run)) / correct if correct else None,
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


def stable_prefix_turns(run):
    """Turns whose prompt extends the previous one: only these could reuse more than the system prompt."""
    turns = [r for r in run["records"] if r["kind"] == "turn"]
    return sum(r["extends_previous"] for r in turns), len(turns)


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
                "strategy": strategy, "cache": cache, "reference": label,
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


def plot(curves, rows, output, title):
    fig, ax = plot_axes()
    for (strategy, cache), curve in sorted(curves.items()):
        ax.plot(range(1, len(curve) + 1), curve, linestyle="-" if cache else "--",
                label=f"{strategy} / cache {'on' if cache else 'off'}")
    ax.set(xlabel="Turn", ylabel="Idle-adjusted cumulative energy (J)", title=f"RQ4 · {title}")
    ax.legend(fontsize="x-small")
    save_plot(fig, output / "rq4_cumulative.png")

    fig, ax = plot_axes()
    for row in rows:
        ax.scatter(row["energy_j"], row["correct"], marker="o" if row["cache"] else "s")
        ax.annotate(f"{row['strategy']}\n{'on' if row['cache'] else 'off'}", (row["energy_j"], row["correct"]),
                    fontsize="x-small", xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)", ylabel=f"Probes correct (of {rows[0]['probes']})",
           title=f"RQ2 · {title}, one replay per arm")
    save_plot(fig, output / "rq2_energy_vs_recall.png")


def analyse(workload_id, runs, output):
    turns = next(iter(runs.values()))[1]["metadata"]["turns"]
    output = output / LENGTH.get(turns, f"t{turns}")
    keys = [(s, c) for s in STRATEGIES for c in (True, False) if (s, c) in runs]
    table = []
    for strategy, cache in keys:
        run = runs[strategy, cache][1]
        stable, total = stable_prefix_turns(run)
        table.append({**arm_row(strategy, cache, run), "workload": workload_id,
                      "invocation": run["metadata"]["invocation_id"], "stable_prefix_turns": f"{stable}/{total}"})
    write_csv(output / "rq2_arms.csv", table, list(table[0]))
    rows, curves = breakeven(runs)
    write_csv(output / "rq4_breakeven.csv", rows, list(rows[0]))
    write_csv(output / "rq4_cumulative.csv", [
        {"strategy": s, "cache": c, "turn": t, "cumulative_j": v}
        for (s, c), curve in sorted(curves.items()) for t, v in enumerate(curve, 1)
    ], ["strategy", "cache", "turn", "cumulative_j"])
    write_csv(output / "probes.csv", [
        {"strategy": s, "cache": c, "turn": r["turn"], "position": r["position"], "category": r["category"],
         "expected": r["expected"],
         "answer": r["text"], "f1": r["f1"], "recall": r["recall"], "correct": r["correct"],
         "explicit": r.get("explicit"), "auto_correct": r.get("auto_correct"), "judge_reason": r.get("judge_reason")}
        for s, c in keys for r in runs[s, c][1]["records"] if r["correct"] is not None
    ], ["strategy", "cache", "turn", "position", "category", "expected", "answer", "f1", "recall", "correct",
        "explicit", "auto_correct", "judge_reason"])
    write_csv(output / "sources.csv", [
        {"raw_path": str(path), "sha256": sha256(path)} for path, _ in runs.values()
    ], ["raw_path", "sha256"])
    plot(curves, table, output, f"{workload_id}, {turns} turns")
    return table, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("invocations", nargs="+")
    parser.add_argument("--raw-dir", type=Path, action="append",
                        help="default: experiments/results/raw/rq2_locomo; repeatable")
    parser.add_argument("--output", type=Path, default=Path("figures/rq2-locomo"))
    parser.add_argument("--auto-grade", action="store_true", help="token recall instead of the judge's grades")
    args = parser.parse_args()
    raw_dirs = args.raw_dir or [Path("experiments/results/raw/rq2_locomo")]
    for workload_id, runs in load(raw_dirs, args.invocations, None if args.auto_grade else GRADES).items():
        table, _ = analyse(workload_id, runs, args.output)
        print(f"== {workload_id}")
        for row in table:
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()
                   if k in ("strategy", "cache", "energy_j", "summary_energy_j", "codecarbon_energy_j",
                            "summaries", "summaries_at_cap", "correct", "probes", "correct_early",
                            "correct_middle", "correct_recent", "correct_temporal", "correct_other",
                            "stable_prefix_turns")})


if __name__ == "__main__":
    main()
