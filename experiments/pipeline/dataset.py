"""The filtered LoCoMo tables (data/processed/locomo/) as input for the four RQ analyses."""

from collections import defaultdict
import csv
from pathlib import Path

from experiments.harness.analysis import adjusted_energy

TABLES = Path("data/processed/locomo")
TEMPORAL = 2  # LoCoMo category of date questions

# Pilot coefficient of variation of whole-conversation energy (notes/design.md, "Scope (fixed)").
# Measured on the earlier scripted workload, not on LoCoMo.
PILOT_CV = {True: 0.052, False: 0.104}
MAX_IDLE_DRIFT_WATTS = 0.5  # notes/data-collection.md, "Repeated measurements"
# Wrong idle baseline (notes/data-collection.md, "Outcome of the repeats"): shown in the tables, left out of means and plots.
DISTURBED = {("locomo-conv-48", "rolling_summary", False, 3)}
STRATEGIES = ("full", "chunked_window", "sliding_window", "periodic_summary", "batch_summary", "rolling_summary")
CACHE_OFF_ONLY = ("sliding_window", "rolling_summary")  # prompt changes every turn; no cache-on replay
LENGTH = {50: "medium", 100: "long"}
ANSWER_KEY = ("workload", "strategy", "cache", "replay", "turn")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def flag(text):
    return {"True": True, "False": False, "": None}[text]


def number(text, kind=float):
    return kind(text) if text else None


def load(tables=TABLES, replay=1):
    """{workload_id: {(strategy, cache): (raw_path, run)}} of one replay per arm.

    Default: the first replay, which RQ3 and the RQ1 control are based on. All replays: load_replays().
    """
    return {workload: {arm: replays[replay - 1] for arm, replays in arms.items()}
            for workload, arms in load_replays(tables).items()}


def load_replays(tables=TABLES):
    """{workload_id: {(strategy, cache): [(raw_path, run) of replay 1, 2, ...]}}; excluded questions: correct = None."""
    tables = Path(tables)
    workloads = defaultdict(dict)
    runs = {}
    for row in read_csv(tables / "conversations.csv"):
        key = row["workload"], row["strategy"], flag(row["cache"]), int(row["replay"])
        runs[key] = {
            "metadata": {"turns": int(row["turns"]), "invocation_id": row["invocation"], "replay": key[3],
                         "disturbed": key in DISTURBED,
                         "idle": {"raw_watts": float(row["idle_watts"]),
                                  "first_half_watts": number(row["idle_first_half_watts"]),
                                  "second_half_watts": number(row["idle_second_half_watts"])}},
            "codecarbon": ({"energy_j": number(row["codecarbon_energy_j"]),
                            "emissions_kg": number(row["codecarbon_emissions_kg"])}
                           if row["codecarbon_energy_j"] else None),
            "records": []}
        replays = workloads[key[0]].setdefault(key[1:3], [])
        if key[3] != len(replays) + 1:
            raise ValueError(f"Replays of {key[:3]} are not numbered 1, 2, ... in order")
        replays.append((row["raw_path"], runs[key]))
    answers = {tuple(r[name] for name in ANSWER_KEY): r for r in read_csv(tables / "answers.csv")}
    for row in read_csv(tables / "requests.csv"):
        record = {
            "turn": int(row["turn"]), "kind": row["kind"], "energy_j": float(row["energy_j"]),
            "started_unix_s": float(row["started_unix_s"]), "ended_unix_s": float(row["ended_unix_s"]),
            "wall_s": float(row["wall_s"]),
            "timings": {name: int(row[name]) for name in ("prompt_n", "cache_n", "predicted_n")},
            "ignore_eos": flag(row["fixed_length"]), "hit_cap": flag(row["hit_cap"]),
            "extends_previous": flag(row["extends_previous"]), "correct": None}
        answer = answers.get(tuple(row[name] for name in ANSWER_KEY))
        if answer and row["kind"] == "turn":
            record.update(position=answer["position"], category=number(answer["category"], int),
                          expected=answer["gold"], text=answer["answer"], f1=float(answer["token_f1"]),
                          explicit=flag(answer["explicit"]), auto_correct=flag(answer["auto_correct"]))
            if not answer["excluded"]:
                record["correct"] = flag(answer["correct"])
        runs[row["workload"], row["strategy"], flag(row["cache"]), int(row["replay"])]["records"].append(record)
    return dict(workloads)


def replay_groups(arms):
    """[(replay, {(strategy, cache): (raw_path, run)})]: the arms of one round, to be compared with each other."""
    counts = {len(replays) for replays in arms.values()}
    if len(counts) != 1:
        raise ValueError(f"Every arm needs the same number of replays, got {sorted(counts)}")
    return [(n, {arm: replays[n - 1] for arm, replays in arms.items()}) for n in range(1, counts.pop() + 1)]


def undisturbed(replays):
    """[(raw_path, run)] without the replays whose energy is not usable."""
    return [(path, run) for path, run in replays if not run["metadata"].get("disturbed")]


def mean_range(values):
    """Mean and range. No standard deviation: two or three replays do not give a usable one."""
    mean = sum(values) / len(values)
    return {"mean": mean, "min": min(values), "max": max(values),
            "range_pct": 100 * (max(values) - min(values)) / mean if mean else None}


def idle_unstable(run):
    """The idle sample drifted: flagged, not dropped. The subtracted baseline may then be wrong."""
    first, second = (run["metadata"]["idle"].get(half) for half in ("first_half_watts", "second_half_watts"))
    return first is not None and second is not None and abs(first - second) > MAX_IDLE_DRIFT_WATTS


def arms(runs):
    return [(s, c) for s in STRATEGIES for c in (True, False) if (s, c) in runs]


def length(runs):
    return LENGTH[next(iter(runs.values()))[1]["metadata"]["turns"]]


def per_turn(run):
    """Idle-adjusted energy per turn; a summary call counts towards the turn it precedes."""
    idle = run["metadata"]["idle"]["raw_watts"]
    totals = [0.0] * run["metadata"]["turns"]
    for record in run["records"]:
        totals[record["turn"] - 1] += adjusted_energy(record, idle)
    return totals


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
