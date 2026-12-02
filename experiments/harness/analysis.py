"""Aggregate immutable runs and publish derived data and figures."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import accumulate
import csv
import json
from pathlib import Path
from statistics import median, quantiles

from experiments.harness.runner import make_schedule


def adjusted_energy(record, idle_watts):
    duration = (
        record["ended_unix_s"] - record["started_unix_s"]
        if "started_unix_s" in record else record["wall_s"]
    )
    return record["energy_j"] - idle_watts * duration


def spread(values):
    values = list(values)
    middle = median(values)
    q1, q3 = (middle, middle) if len(values) == 1 else quantiles(values, n=4, method="inclusive")[::2]
    return {"n": len(values), "median": middle, "q1": q1, "q3": q3, "iqr": q3 - q1}


def per_turn_energy(run):
    idle = run["metadata"]["idle"]["raw_watts"]
    totals = [0.0] * run["metadata"]["condition"]["turns"]
    answer_turns = []
    for record in run["records"]:
        turn = record["turn"]
        if not 1 <= turn <= len(totals) or record["kind"] not in {"turn", "summary"}:
            raise ValueError("Invalid raw turn index or request kind")
        totals[turn - 1] += adjusted_energy(record, idle)
        if record["kind"] == "turn":
            answer_turns.append(turn)
    if answer_turns != list(range(1, len(totals) + 1)):
        raise ValueError("Run must contain one answer per turn in order")
    return totals


def cumulative_energy(run):
    return list(accumulate(per_turn_energy(run)))


def first_crossing(candidate, baseline):
    """Return the first observed turn when the candidate is strictly cheaper."""
    if len(candidate) != len(baseline):
        raise ValueError("Crossing requires curves over the same turns")
    return next((t for t, (value, ref) in enumerate(zip(candidate, baseline), 1) if value < ref), None)


def grouped_runs(runs):
    groups = defaultdict(list)
    for run in runs:
        cond = run["metadata"]["condition"]
        groups[cond["turns"], cond["strategy"], cond["cache"], cond["mode"]].append(run)
    return groups


def load_runs(directory, experiment, *, dry_run=False, invocation=None):
    by_invocation = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        meta = run["metadata"]
        if meta["dry_run"] is not dry_run or meta["experiment"] != experiment or meta["schema_version"] != 1:
            raise ValueError(f"Unexpected run provenance: {path}")
        by_invocation[meta["invocation_id"]].append(run)
    if not by_invocation:
        raise ValueError(f"No raw runs in {directory}")
    if invocation is None:
        if len(by_invocation) != 1:
            raise ValueError("Select --invocation from: " + ", ".join(by_invocation))
        invocation = next(iter(by_invocation))
    if invocation not in by_invocation:
        raise ValueError(f"No raw runs for invocation {invocation}")
    runs = by_invocation[invocation]
    first = runs[0]["metadata"]
    reps = first["config"]["experiment"]["repetitions"]
    expected_blocks = 1 if dry_run else max(reps.values())
    config = first["config"]["experiment"]
    conversations = first["workload_order"]
    schedule = make_schedule(
        conversations, config["strategies"], config["turns"], config["cache"],
        dict.fromkeys(reps, 1) if dry_run else reps, first["seed"],
    )
    expected = {i: block for i, block in enumerate(schedule, 1)}
    actual = defaultdict(dict)
    for run in runs:
        meta = run["metadata"]
        if meta.get("measurement_mismatches"):
            raise ValueError(f"Invocation {invocation} includes a failed measurement")
        block, index = meta["block"], meta["condition_index"]
        if index in actual[block] or block not in expected or not 1 <= index <= len(expected[block]):
            raise ValueError(f"Duplicate or invalid run position {block}/{index}")
        # TOML key order is retained in the JSON copy of the config.
        order = [asdict(condition) for condition in expected[block]]
        keys = ("config_sha256", "model_sha256", "llama_version", "git_commit", "workload_order")
        if (meta["condition"] != order[index - 1] or meta["condition_order"] != order or
            any(meta[key] != first[key] for key in keys)):
            raise ValueError(f"Inconsistent run metadata at {block}/{index}")
        actual[block][index] = run
    if len(actual) != expected_blocks or any(len(actual[i]) != len(block) for i, block in expected.items()):
        raise ValueError(f"Invocation {invocation} is incomplete")
    return runs, invocation


def analysis_cli(source, destination):
    parser = argparse.ArgumentParser(description=f"Analyze {source} raw runs for {destination}")
    parser.add_argument("--invocation", help="Use this run invocation when multiple collections exist")
    parser.add_argument("--dry-run", action="store_true", help="Analyze mock files entirely inside scratch")
    args = parser.parse_args()
    if args.dry_run:
        root = Path("scratch/dry-run").resolve()
        target = (root / "derived" / destination).resolve()
        if root != Path.cwd() / "scratch/dry-run" or not target.is_relative_to(root):
            raise ValueError("Dry-run analysis must stay inside scratch/dry-run")
        directory = root / source
    else:
        root = Path("experiments/results")
        directory, target = root / "raw" / source, root / "derived" / destination
    runs, invocation = load_runs(directory, source, dry_run=args.dry_run, invocation=args.invocation)
    target = (target / invocation).resolve()
    if args.dry_run and not target.is_relative_to(root):
        raise ValueError("Dry-run analysis must stay inside scratch/dry-run")
    return runs, target


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def plot_axes():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    return plt.subplots(layout="constrained")


def save_plot(fig, path):
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


SPREAD_FIELDS = ("n", "median", "q1", "q3", "iqr")


def quality_metrics(runs):
    metrics = []
    for (length, strategy, cache, mode), quality_runs in sorted(grouped_runs(runs).items()):
        if mode != "quality":
            continue
        counts = {position: [0, 0] for position in ("early", "middle", "recent")}
        per_run_accuracy = []
        for run in quality_runs:
            grades = [row for row in run["records"] if row["kind"] == "turn" and row["graded"]]
            if not grades or any(not isinstance(row["grade"], bool) for row in grades):
                raise ValueError("Expected Boolean grades on natural-answer probes")
            per_run_accuracy.append(sum(row["grade"] for row in grades) / len(grades))
            for row in grades:
                count = counts[row["fact_position"]]
                count[0] += int(row["grade"])
                count[1] += 1
        correct = sum(count[0] for count in counts.values())
        graded = sum(count[1] for count in counts.values())
        metrics.append({
            "length": length, "strategy": strategy, "cache": cache,
            "accuracy": correct / graded, "correct": correct, "graded": graded,
            "quality_runs": len(quality_runs), "accuracy_spread": spread(per_run_accuracy),
            "positions": counts,
        })
    return metrics


def strategy_metrics(runs):
    """Join energy and natural-quality arms at the strategy/cache/length level."""
    groups = grouped_runs(runs)
    metrics = quality_metrics(runs)
    expected = {(length, strategy, cache) for length, strategy, cache, mode in groups if mode == "energy"}
    if {(row["length"], row["strategy"], row["cache"]) for row in metrics} != expected:
        raise ValueError("Energy and quality must cover the same strategy, cache and length conditions")
    for row in metrics:
        key = row["length"], row["strategy"], row["cache"]
        energy_runs = groups[*key, "energy"]
        energy_ids = {run["metadata"]["condition"]["conversation"] for run in energy_runs}
        quality_ids = {run["metadata"]["condition"]["conversation"] for run in groups[*key, "quality"]}
        if energy_ids != quality_ids:
            raise ValueError("Energy and quality run different conversation sets")
        row["energy"] = spread(cumulative_energy(run)[-1] for run in energy_runs)
    return metrics
