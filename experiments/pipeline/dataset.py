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
STRATEGIES = ("full", "chunked_window", "sliding_window", "periodic_summary", "batch_summary", "rolling_summary")
CACHE_OFF_ONLY = ("sliding_window", "rolling_summary")  # prompt changes every turn; no cache-on replay
LENGTH = {50: "medium", 100: "long"}


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def flag(text):
    return {"True": True, "False": False, "": None}[text]


def number(text, kind=float):
    return kind(text) if text else None


def load(tables=TABLES):
    """{workload_id: {(strategy, cache): (raw_path, run)}}; excluded questions have correct = None."""
    tables = Path(tables)
    workloads = defaultdict(dict)
    runs = {}
    for row in read_csv(tables / "conversations.csv"):
        key = row["workload"], row["strategy"], flag(row["cache"])
        runs[key] = {
            "metadata": {"turns": int(row["turns"]), "invocation_id": row["invocation"],
                         "idle": {"raw_watts": float(row["idle_watts"])}},
            "codecarbon": ({"energy_j": number(row["codecarbon_energy_j"]),
                            "emissions_kg": number(row["codecarbon_emissions_kg"])}
                           if row["codecarbon_energy_j"] else None),
            "records": []}
        workloads[key[0]][key[1:]] = (row["raw_path"], runs[key])
    answers = {(r["workload"], r["strategy"], r["cache"], r["turn"]): r for r in read_csv(tables / "answers.csv")}
    for row in read_csv(tables / "requests.csv"):
        record = {
            "turn": int(row["turn"]), "kind": row["kind"], "energy_j": float(row["energy_j"]),
            "started_unix_s": float(row["started_unix_s"]), "ended_unix_s": float(row["ended_unix_s"]),
            "wall_s": float(row["wall_s"]),
            "timings": {name: int(row[name]) for name in ("prompt_n", "cache_n", "predicted_n")},
            "ignore_eos": flag(row["fixed_length"]), "hit_cap": flag(row["hit_cap"]),
            "extends_previous": flag(row["extends_previous"]), "correct": None}
        answer = answers.get((row["workload"], row["strategy"], row["cache"], row["turn"]))
        if answer and row["kind"] == "turn":
            record.update(position=answer["position"], category=number(answer["category"], int),
                          expected=answer["gold"], text=answer["answer"], f1=float(answer["token_f1"]),
                          explicit=flag(answer["explicit"]), auto_correct=flag(answer["auto_correct"]))
            if not answer["excluded"]:
                record["correct"] = flag(answer["correct"])
        runs[row["workload"], row["strategy"], flag(row["cache"])]["records"].append(record)
    return dict(workloads)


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
