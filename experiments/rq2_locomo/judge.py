"""LLM-judge grading of the LoCoMo probes: blind sheet out, 0/1 grades in.

Protocol: notes/implementation.md, "Quality grading by an LLM judge".
    judge sheet  <sheet.json> <invocation-id> [...]   # items for the judge, without arm names
    judge import <sheet.json> <verdicts.json>         # checks the verdicts and stores the grades
"""

import argparse
import json
from pathlib import Path
import random
import re

from experiments.harness.records import sha256
from experiments.rq2_locomo.workload import PROBE_PREFIX, PROBE_SUFFIX

GRADES = Path("experiments/results/judge/rq2_locomo.json")
JUDGE = "Claude Sonnet 5.5 (claude-sonnet-5-5), Claude Code subagent, one pass"
SEED = 20261215

RULES = """\
Each item has a question about an earlier conversation, the gold answer, the exchange the gold answer comes
from (with its session date), the session date when the question was asked, and an answer to grade.
Judge only whether the fact asked for is in the answer. Grade every item on its own, by reading it.

correct (0 or 1):
- 1 if the answer conveys the gold fact. Paraphrases, other formats and extra correct detail are fine.
- 1 if the answer is more specific than the gold answer and necessarily implies it.
- 0 if an essential part of the gold answer is missing (for a list: any item), if the answer contradicts the
  gold answer, names something else, or says that it does not know.
- Dates: the answer must identify the same date or period as the gold answer, at the gold answer's precision.
  A relative date ("yesterday", "last year") is 1 only if, counted from session_date_at_question, it gives the
  gold date. Do not count it from the date of the evidence.
explicit (0 or 1):
- Same as correct, but 0 whenever the answer gives the date only in relative form. Never 1 if correct is 0.
reason: one short sentence."""


def session_date(turns, number):
    """Date in the last session header up to and including this turn (1-based)."""
    dates = [d for turn in turns[:number] for d in re.findall(r"\[New session: (.*?)\]", turn["user"])]
    return dates[-1] if dates else None


def graded_records(runs):
    for _, run in runs.values():
        for record in run["records"]:
            if record["kind"] == "turn" and record["expected"] is not None:
                yield record


def build_sheet(workloads, definitions):
    """One item per distinct (conversation, probe, answer), shuffled; definitions = {workload_id: workload}."""
    keys = sorted({(w, r["turn"], r["text"]) for w, runs in workloads.items() for r in graded_records(runs)})
    random.Random(SEED).shuffle(keys)
    items = []
    for number, (workload_id, turn, answer) in enumerate(keys, 1):
        turns = definitions[workload_id]["turns"]
        probe = turns[turn - 1]
        items.append({
            "id": number, "workload": workload_id, "turn": turn,
            "question": probe["user"].removeprefix(PROBE_PREFIX).removesuffix(PROBE_SUFFIX),
            "gold": probe["expected"],
            "evidence": [{"session_date": session_date(turns, t),
                          "exchange": f"{turns[t - 1]['user']}\n---\n{turns[t - 1]['assistant']}"}
                         for t in sorted(set(probe["evidence_turns"]))],
            "session_date_at_question": session_date(turns, turn),
            "answer": answer})
    return items


def collect_grades(sheet, verdicts):
    """Join verdicts to the sheet; every item needs exactly one consistent 0/1 verdict."""
    by_id = {v["id"]: v for v in verdicts}
    if len(by_id) != len(verdicts) or set(by_id) != {item["id"] for item in sheet}:
        raise ValueError("Every sheet item needs exactly one verdict")
    grades = []
    for item in sheet:
        verdict = by_id[item["id"]]
        correct, explicit = verdict["correct"], verdict["explicit"]
        if correct not in (0, 1) or explicit not in (0, 1) or explicit > correct:
            raise ValueError(f"Invalid verdict: {verdict}")
        grades.append({"workload": item["workload"], "turn": item["turn"], "gold": item["gold"],
                       "answer": item["answer"], "correct": correct, "explicit": explicit,
                       "reason": verdict["reason"]})
    return sorted(grades, key=lambda g: (g["workload"], g["turn"], g["answer"]))


def apply_grades(workloads, grades):
    """Use the judge's grade as `correct`; the automatic grade stays in `auto_correct`."""
    lookup = {(g["workload"], g["turn"], g["answer"]): g for g in grades}
    for workload_id, runs in workloads.items():
        for record in graded_records(runs):
            grade = lookup.get((workload_id, record["turn"], record["text"]))
            if grade is None:
                raise ValueError(f"No judge grade for {workload_id} turn {record['turn']}: {record['text']!r}")
            record.update(auto_correct=record["correct"], correct=bool(grade["correct"]),
                          explicit=bool(grade["explicit"]), judge_reason=grade["reason"])


def main():
    from experiments.rq2_locomo.analyze import load  # analyze imports this module

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet")
    sheet.add_argument("sheet", type=Path)
    sheet.add_argument("invocations", nargs="+")
    sheet.add_argument("--raw-dir", type=Path, default=Path("experiments/results/raw/rq2_locomo"))
    grades = commands.add_parser("import")
    grades.add_argument("sheet", type=Path)
    grades.add_argument("verdicts", type=Path)
    grades.add_argument("--output", type=Path, default=GRADES)
    args = parser.parse_args()
    if args.command == "sheet":
        workloads = load([args.raw_dir], args.invocations, grades=None)
        definitions = {w: json.loads(Path(next(iter(runs.values()))[1]["metadata"]["workload_path"])
                                     .read_text(encoding="utf-8")) for w, runs in workloads.items()}
        items = build_sheet(workloads, definitions)
        # Conversation and turn are only needed to join the grades; the judge gets the rules and the items.
        args.sheet.write_text(json.dumps({"rules": RULES, "items": items}, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        print(f"{len(items)} items -> {args.sheet}")
    else:
        items = json.loads(args.sheet.read_text(encoding="utf-8"))["items"]
        collected = collect_grades(items, json.loads(args.verdicts.read_text(encoding="utf-8")))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"judge": JUDGE, "rules": RULES, "sheet_sha256": sha256(args.sheet),
                                           "grades": collected}, indent=1, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(f"{len(collected)} grades, {sum(g['correct'] for g in collected)} correct -> {args.output}")


if __name__ == "__main__":
    main()
