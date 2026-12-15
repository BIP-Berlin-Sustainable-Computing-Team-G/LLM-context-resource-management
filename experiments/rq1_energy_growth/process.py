"""First filtering step for RQ1: the two raw runs -> tables in data/processed/rq1_cache/, with the judge's grades.

    process sheet  <sheet.json>                    blind items for the judge
    process import <sheet.json> <verdicts.json>    check the verdicts and store the grades
    process tables                                 write the tables (columns: data/README.md)

Protocol: notes/data-collection.md, "RQ1 answers".
"""

import argparse
import json
from pathlib import Path
import random
import re

from experiments.harness.analysis import write_csv
from experiments.harness.records import sha256
from experiments.pipeline.build_workload import f1, recall
from experiments.pipeline.judge import JUDGE, SEED, collect_grades
from experiments.pipeline.process import write_tables

RAW = Path("data/raw/rq1_cache")
WORKLOAD = Path("data/workloads/rq1_cache/text.frozen.json")
WORKLOAD_ID = "rq1-text"
GRADES = Path("data/judge/rq1_grades.json")
TABLES = Path("data/processed/rq1_cache")

RULES = """\
Each item has a request that was sent to a language model during a conversation, and the model's answer. Every
answer was forced to exactly 64 tokens: the model could neither stop earlier nor finish later. Grade every item
on its own, by reading it.

task "recall": the request asks for a code given earlier ("evidence"); "gold" is that code.
- correct = 1 if the answer first gives exactly the gold code for the card asked about.
- correct = 0 if it first gives another code, an incomplete code, or says that it does not know.
- Ignore what follows the first answer (repetitions, stray tags, new text): it exists only because the model was
  not allowed to stop. Mention it in the reason if it contradicts the first answer.
task "open": a general request, sometimes with a code to remember.
- correct = 1 if the visible part addresses this request, contains no false statement, and, if the request gives a
  code, any repetition of that code is exact.
- correct = 0 otherwise. Do not mark it down because it is cut off or has not yet reached a part of the request.
reason: one short sentence."""


def load_raw(raw=RAW, workload_sha256=None):
    """{("full", cache): (path, run)}; needs one valid run per cache setting, from one invocation."""
    runs = {}
    for path in sorted(Path(raw).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        meta = run["metadata"]
        key = meta["condition"]["strategy"], meta["condition"]["cache"]
        if meta["dry_run"] or meta["measurement_mismatches"] or key in runs:
            raise ValueError(f"Invalid or duplicate run: {path}")
        if meta["workload_sha256"] != workload_sha256:
            raise ValueError(f"Workload file does not match the run: {path}")
        runs[key] = path, run
    if (set(runs) != {("full", True), ("full", False)}
            or len({run["metadata"]["invocation_id"] for _, run in runs.values()}) != 1):
        raise ValueError(f"{raw} needs one run with and one without the cache, from one invocation")
    return runs


def build_sheet(runs, workload):
    """One item per distinct (turn, answer), shuffled, without the cache setting."""
    turns = workload["turns"]
    keys = sorted({(r["turn"], r["text"]) for _, run in runs.values() for r in run["records"]})
    random.Random(SEED).shuffle(keys)
    items = []
    for number, (turn, answer) in enumerate(keys, 1):
        gold = turns[turn - 1]["expected"]
        items.append({
            "id": number, "workload": WORKLOAD_ID, "turn": turn, "task": "open" if gold is None else "recall",
            "request": turns[turn - 1]["user"], "gold": gold,
            "evidence": None if gold is None else next(t["user"] for t in turns if gold in t["user"]),
            "answer": answer})
    return items


def grade_items(sheet, verdicts):
    # The answers contain no dates, so the stricter `explicit` grade equals `correct`.
    grades = collect_grades(sheet, [{**v, "explicit": v["correct"]} for v in verdicts])
    return [{**g, "task": "open" if g["gold"] is None else "recall"} for g in grades]


def write_rq1_tables(runs, workload, grades, output=TABLES):
    """Same tables as LoCoMo, plus open_answers.csv for the requests without a gold answer."""
    lookup = {(g["turn"], g["answer"]): g for g in grades}
    opened = []
    for (strategy, cache), (_, run) in runs.items():
        meta = run["metadata"]
        meta.update(turns=meta["condition"]["turns"])
        for r in run["records"]:
            grade = lookup[r["turn"], r["text"]]
            r["expected"] = workload["turns"][r["turn"] - 1]["expected"]  # not stored in energy runs
            if r["expected"] is None:
                opened.append({"workload": WORKLOAD_ID, "strategy": strategy, "cache": cache, "turn": r["turn"],
                               "request": workload["turns"][r["turn"] - 1]["user"], "answer": r["text"],
                               "on_task": bool(grade["correct"]), "judge_reason": grade["reason"]})
            else:
                first_line = re.split(r"\n", r["text"].strip())[0]
                r.update(position=r["fact_position"], category=None, correct=bool(grade["correct"]),
                         explicit=bool(grade["explicit"]), judge_reason=grade["reason"],
                         auto_correct=first_line == r["expected"], recall=recall(first_line, r["expected"]),
                         f1=f1(first_line, r["expected"]))
    write_tables({WORKLOAD_ID: runs}, output, excluded={})
    write_csv(Path(output) / "open_answers.csv", opened, list(opened[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sheet").add_argument("sheet", type=Path)
    grades = commands.add_parser("import")
    grades.add_argument("sheet", type=Path)
    grades.add_argument("verdicts", type=Path)
    commands.add_parser("tables")
    args = parser.parse_args()
    if args.command == "import":
        collected = grade_items(json.loads(args.sheet.read_text(encoding="utf-8"))["items"],
                                json.loads(args.verdicts.read_text(encoding="utf-8")))
        GRADES.write_text(json.dumps({"judge": JUDGE, "rules": RULES, "sheet_sha256": sha256(args.sheet),
                                      "grades": collected}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        for task in ("recall", "open"):
            rows = [g for g in collected if g["task"] == task]
            print(f"{task}: {sum(g['correct'] for g in rows)} of {len(rows)} -> {GRADES}")
        return
    runs = load_raw(workload_sha256=sha256(WORKLOAD))
    workload = json.loads(WORKLOAD.read_text(encoding="utf-8"))
    if args.command == "sheet":
        items = build_sheet(runs, workload)
        args.sheet.write_text(json.dumps({"rules": RULES, "items": items}, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        print(f"{len(items)} items -> {args.sheet}")
    else:
        write_rq1_tables(runs, workload, json.loads(GRADES.read_text(encoding="utf-8"))["grades"])


if __name__ == "__main__":
    main()
