"""First filtering step: raw LoCoMo runs -> three tables in data/processed/locomo/.

Keeps complete, check-passing runs, drops prompts, hashes and power samples, and joins the judge's
0/1 grade to every answer. Excluded questions stay in the table with their reason. All RQ analyses
read these tables, not the raw files. Columns: data/README.md.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.harness.analysis import adjusted_energy, write_csv
from experiments.harness.records import sha256
from experiments.pipeline.build_workload import f1, recall
from experiments.pipeline.dataset import TABLES
from experiments.pipeline.judge import GRADES, apply_grades

RAW = Path("data/raw/locomo")
WORKLOADS = (Path("data/workloads/locomo/workload.json"), Path("data/workloads/locomo/workload-long.json"))
INVOCATIONS = ("859db2653cf24f6fbcb8ea67cc43e56b", "782ec9cfe4704d94977a9fd0a4ccfc85")
CORRECT_RECALL = 0.5

# Decided 2026-12-15, after grading: the LoCoMo key is wrong for our excerpt. Excluded for every arm.
EXCLUDED = {
    ("locomo-conv-43", 50): "gold 'June 2023' contradicts the dialogue: on 16 July John scored 40 points 'last week'",
    ("locomo-conv-48", 32): "gold 'Phuket' is first mentioned in September 2023; our excerpt ends in February 2023",
}


def definitions():
    """{workload_id: (workload, sha256)}"""
    return {(w := json.loads(path.read_text(encoding="utf-8")))["id"]: (w, sha256(path)) for path in WORKLOADS}


def auto_grade(run, workload):
    """Automatic grade from the raw answer text (raw files stay unchanged)."""
    for record in run["records"]:
        if record["kind"] == "turn" and record["expected"] is not None:
            found = recall(record["text"], record["expected"])
            record.update(recall=found, f1=f1(record["text"], record["expected"]),
                          correct=found >= CORRECT_RECALL,
                          category=workload["turns"][record["turn"] - 1]["category"])


def load_raw(raw=RAW, invocations=INVOCATIONS):
    """{workload_id: {(strategy, cache): (path, run)}} from complete, check-passing runs."""
    known = definitions()
    workloads = defaultdict(dict)
    for invocation in invocations:
        paths = sorted(Path(raw).glob(f"{invocation}-*.json"))
        if not paths:
            raise ValueError(f"No raw runs for invocation {invocation}")
        for path in paths:
            run = json.loads(path.read_text(encoding="utf-8"))
            meta = run["metadata"]
            if meta["measurement_mismatches"] or meta["mode"] != "measure":
                raise ValueError(f"Not a valid measured run: {path}")
            workload, digest = known[meta["workload_id"]]
            if digest != meta["workload_sha256"]:
                raise ValueError(f"Workload file does not match the run: {path}")
            auto_grade(run, workload)
            key = meta["strategy"], meta["cache"]
            if key in workloads[meta["workload_id"]]:
                raise ValueError(f"Duplicate arm {meta['workload_id']} {key}: {path}")
            workloads[meta["workload_id"]][key] = (path, run)
    return dict(workloads)


def write_tables(workloads, output=TABLES, excluded=EXCLUDED):
    conversations, requests, answers = [], [], []
    for workload_id, runs in workloads.items():
        for (strategy, cache), (path, run) in runs.items():
            meta, carbon = run["metadata"], run["codecarbon"] or {}
            idle = meta["idle"]["raw_watts"]
            arm = {"workload": workload_id, "strategy": strategy, "cache": cache}
            conversations.append({
                **arm, "turns": meta["turns"], "idle_watts": idle, "codecarbon_energy_j": carbon.get("energy_j"),
                "codecarbon_emissions_kg": carbon.get("emissions_kg"), "invocation": meta["invocation_id"],
                "raw_path": Path(path).as_posix(), "raw_sha256": sha256(path)})
            for r in run["records"]:
                requests.append({
                    **arm, "turn": r["turn"], "kind": r["kind"], "prompt_n": r["timings"]["prompt_n"],
                    "cache_n": r["timings"]["cache_n"], "predicted_n": r["timings"]["predicted_n"],
                    "energy_j": r["energy_j"], "energy_adjusted_j": adjusted_energy(r, idle),
                    "started_unix_s": r["started_unix_s"], "ended_unix_s": r["ended_unix_s"], "wall_s": r["wall_s"],
                    "fixed_length": r["ignore_eos"], "hit_cap": r["hit_cap"] if r["kind"] == "summary" else None,
                    "extends_previous": r.get("extends_previous")})
                if r["kind"] == "turn" and r["expected"] is not None:
                    answers.append({
                        **arm, "turn": r["turn"], "position": r["position"], "category": r["category"],
                        "gold": r["expected"], "answer": r["text"], "correct": r["correct"],
                        "explicit": r["explicit"], "judge_reason": r["judge_reason"],
                        "excluded": excluded.get((workload_id, r["turn"])), "auto_correct": r["auto_correct"],
                        "token_recall": r["recall"], "token_f1": r["f1"]})
    asked = {(a["workload"], a["turn"]) for a in answers}
    if set(excluded) - asked:
        raise ValueError(f"Excluded questions not found: {set(excluded) - asked}")
    for name, rows in (("conversations", conversations), ("requests", requests), ("answers", answers)):
        write_csv(Path(output) / f"{name}.csv", rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--invocation", action="append", help="default: the two published invocations")
    parser.add_argument("--output", type=Path, default=TABLES)
    args = parser.parse_args()
    workloads = load_raw(args.raw_dir, args.invocation or INVOCATIONS)
    apply_grades(workloads, json.loads(GRADES.read_text(encoding="utf-8"))["grades"])
    write_tables(workloads, args.output)


if __name__ == "__main__":
    main()
