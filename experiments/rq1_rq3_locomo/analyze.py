"""RQ1 energy growth and RQ3 energy-accuracy trade-off from the LoCoMo raw runs.

Reads the same raw JSONs as experiments.rq2_locomo.analyze; writes figures/rq1-locomo/ and figures/rq3-locomo/.
One replay per arm: fits describe that replay, and accuracy uses the LLM judge's 0/1 grades.
"""

import argparse
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, plot_axes, save_plot, write_csv
from experiments.harness.records import sha256
from experiments.rq2_locomo.analyze import GRADES, LENGTH, PILOT_CV, STRATEGIES, arm_row, load

CACHE_OFF_ONLY = ("sliding_window", "rolling_summary")  # prompt changes every turn; no cache-on replay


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


def rq1(workload_id, runs, output):
    output = output / LENGTH[next(iter(runs.values()))[1]["metadata"]["turns"]]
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
                     "invocation": run["metadata"]["invocation_id"], "raw_path": str(path),
                     "raw_sha256": sha256(path)})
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
        ax.plot([r["turn"] for r in probes], [r["energy_j"] for r in probes], "x", color=color,
                label=f"{name}: probe turns (natural length, not fitted)")
    ax.set(xlabel="Turn", ylabel="Idle-adjusted energy per turn (J)",
           title=f"RQ1 · {workload_id}, full history, one replay per arm")
    ax.legend(fontsize="x-small")
    save_plot(fig, output / "rq1_energy_per_turn.png")
    return fits


def rq3(workload_id, runs, output):
    output = output / LENGTH[next(iter(runs.values()))[1]["metadata"]["turns"]]
    rows = []
    for strategy, cache in [(s, c) for s in STRATEGIES for c in (True, False) if (s, c) in runs]:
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
            "invocation": run["metadata"]["invocation_id"], "raw_path": str(path), "raw_sha256": sha256(path)})
    grader = "automatic grade" if rows[0]["correct_auto"] is None else "graded by Claude Sonnet 5.5"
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
    ax.legend(fontsize="x-small", ncol=2, loc="upper right")
    front = sorted((r for r in rows if r["pareto_optimal"]), key=lambda r: r["energy_j"])
    ax.step([r["energy_j"] for r in front], [r["accuracy"] for r in front], "k--", lw=0.8, where="post")
    ax.set(xlabel="Idle-adjusted energy per conversation (J)",
           ylabel=f"Accuracy (of {rows[0]['probes']} probes, {grader})", ylim=(-0.05, 1.05),
           title=f"RQ3 · {workload_id}, one replay per arm")
    ax.text(0.99, 0.01, "filled = Pareto-optimal · circle = cache on · square = cache off",
            transform=ax.transAxes, ha="right", va="bottom", fontsize="x-small")
    save_plot(fig, output / "rq3_pareto.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("invocations", nargs="+")
    parser.add_argument("--raw-dir", type=Path, action="append",
                        help="default: experiments/results/raw/rq2_locomo; repeatable")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    parser.add_argument("--auto-grade", action="store_true", help="token recall instead of the judge's grades")
    args = parser.parse_args()
    raw_dirs = args.raw_dir or [Path("experiments/results/raw/rq2_locomo")]
    for workload_id, runs in load(raw_dirs, args.invocations, None if args.auto_grade else GRADES).items():
        print(f"== {workload_id}")
        for fit in rq1(workload_id, runs, args.output / "rq1-locomo"):
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in fit.items()
                   if k in ("cache", "turns_fitted", "intercept_j", "slope_mj_per_context_token", "r2_context",
                            "total_j", "total_off_over_on", "codecarbon_over_powermetrics")})
        for row in rq3(workload_id, runs, args.output / "rq3-locomo"):
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()
                   if k in ("strategy", "cache", "energy_j", "correct", "energy_per_correct_j",
                            "pareto_optimal", "dominated_by")})


if __name__ == "__main__":
    main()
