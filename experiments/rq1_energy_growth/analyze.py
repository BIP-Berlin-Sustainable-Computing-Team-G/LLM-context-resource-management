"""RQ1: energy per turn vs conversation length, full history, cache on and off.

Main data: the long-reply conversation measured by collect.py (data/raw/rq1_cache/).
Control: the full-history replays on LoCoMo (data/processed/locomo/). One replay per arm. Plan and result: README.md in this folder.
"""

import argparse
import json
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, plot_axes, save_plot, write_csv
from experiments.pipeline.dataset import length, load

RESULTS = Path("experiments/rq1_energy_growth/results")
LONG_REPLIES = Path("data/raw/rq1_cache")


def load_long_replies(raw=LONG_REPLIES):
    """{("full", cache): (path, run)} of the measured collection; None if it has not been measured yet."""
    runs = {}
    for path in sorted(Path(raw).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        meta = run["metadata"]
        key = meta["condition"]["strategy"], meta["condition"]["cache"]
        if meta["dry_run"] or meta["measurement_mismatches"] or key in runs:
            raise ValueError(f"Invalid or duplicate run: {path}")
        runs[key] = path, run
    if not runs:
        return None
    if (set(runs) != {("full", True), ("full", False)}
            or len({run["metadata"]["invocation_id"] for _, run in runs.values()}) != 1):
        raise ValueError(f"{raw} needs one run with and one without the cache, from one invocation")
    return runs


def linear_fit(xs, ys):
    """Least squares y = a + b x; returns (a, b, R²)."""
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if n < 2 or sxx == 0:
        raise ValueError("A fit needs at least two distinct x values")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    intercept = mean_y - slope * mean_x
    total = sum((y - mean_y) ** 2 for y in ys)
    residual = sum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys))
    return intercept, slope, 1 - residual / total if total else 1.0


def turn_rows(run):
    """One row per answer of a full-history run: history length, prefilled tokens, idle-adjusted energy."""
    idle = run["metadata"]["idle"]["raw_watts"]
    rows = []
    for record in run["records"]:
        if record["kind"] != "turn":
            raise ValueError("RQ1 uses full-history runs, which have no summary calls")
        timings = record["timings"]
        rows.append({"turn": record["turn"], "context_tokens": timings["prompt_n"] + timings["cache_n"],
                     "prefilled_tokens": timings["prompt_n"], "cached_tokens": timings["cache_n"],
                     "decoded_tokens": timings["predicted_n"], "energy_j": adjusted_energy(record, idle),
                     "fixed_length": record["ignore_eos"]})
    return rows


def analyse(workload_id, runs, output):
    per_turn, fits, totals = [], [], {}
    for cache in (True, False):
        path, run = runs["full", cache]
        rows = turn_rows(run)
        per_turn += [{"workload": workload_id, "cache": cache, **row} for row in rows]
        fixed = [row for row in rows if row["fixed_length"]]
        a, b, r2 = linear_fit([r["context_tokens"] for r in fixed], [r["energy_j"] for r in fixed])
        _, b_new, r2_new = linear_fit([r["prefilled_tokens"] for r in fixed], [r["energy_j"] for r in fixed])
        totals[cache] = sum(row["energy_j"] for row in rows)
        carbon = (run["codecarbon"] or {}).get("energy_j")
        fits.append({"workload": workload_id, "cache": cache, "turns": len(rows), "turns_fitted": len(fixed),
                     "intercept_j": a, "slope_mj_per_context_token": 1000 * b, "r2_context": r2,
                     "slope_mj_per_prefilled_token": 1000 * b_new, "r2_prefilled": r2_new,
                     "max_context_tokens": max(r["context_tokens"] for r in rows),
                     "first_turn_j": fixed[0]["energy_j"], "last_fixed_turn_j": fixed[-1]["energy_j"],
                     "total_j": totals[cache], "codecarbon_total_j": carbon,
                     "codecarbon_over_powermetrics": carbon / totals[cache] if carbon is not None else None,
                     "invocation": run["metadata"]["invocation_id"], "raw_path": str(path)})
    for row in fits:
        row["total_off_over_on"] = totals[False] / totals[True]
    write_csv(output / "rq1_per_turn.csv", per_turn, list(per_turn[0]))
    write_csv(output / "rq1_fit.csv", fits, list(fits[0]))

    fig, ax = plot_axes()
    for fit in fits:
        cache = fit["cache"]
        rows = [r for r in per_turn if r["cache"] == cache]
        color = "tab:blue" if cache else "tab:red"
        name = f"cache {'on' if cache else 'off'}"
        fixed = [r for r in rows if r["fixed_length"]]
        probes = [r for r in rows if not r["fixed_length"]]
        ax.plot([r["turn"] for r in fixed], [r["energy_j"] for r in fixed], "o", ms=3, color=color,
                label=f"{name}: {fit['slope_mj_per_context_token']:.2f} mJ/token, R² = {fit['r2_context']:.2f}")
        ax.plot([r["turn"] for r in fixed],
                [fit["intercept_j"] + fit["slope_mj_per_context_token"] / 1000 * r["context_tokens"] for r in fixed],
                "-", lw=1, color=color)
        if probes:
            ax.plot([r["turn"] for r in probes], [r["energy_j"] for r in probes], "x", color=color,
                    label=f"{name}: probe turns (natural length, not fitted)")
    ax.set(xlabel="Turn", ylabel="Idle-adjusted energy per turn (J)",
           title=f"RQ1 · {workload_id}, full history, one replay per arm")
    ax.legend(fontsize="x-small")
    save_plot(fig, output / "rq1_energy_per_turn.png")
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for workload_id, runs in load().items():
        analyse(workload_id, runs, args.output / "locomo" / length(runs))
    long_replies = load_long_replies()
    if long_replies is None:
        print(f"No measurement in {LONG_REPLIES} yet: only the LoCoMo control was analysed")
    else:
        conversation = long_replies["full", True][1]["metadata"]["condition"]["conversation"]
        analyse(f"long replies ({conversation})", long_replies, args.output / "long_replies")


if __name__ == "__main__":
    main()
