"""Blind judge sheet and import of its grades."""

import json
import unittest

from experiments.pipeline.judge import add_grades, apply_grades, build_sheet, collect_grades

WORKLOAD = {"id": "w", "turns": [
    {"user": "[New session: 1 May]\nHi", "assistant": "I ran yesterday", "expected": None},
    {"user": "Bye\n[New session: 9 May]", "assistant": "Hello", "expected": None},
    {"user": "[Memory check] When did I run? Answer with only the fact.", "assistant": "30 April",
     "expected": "30 April", "evidence_turns": [1], "category": 2},
]}


def run(answer):
    return {"records": [{"kind": "turn", "turn": 1, "expected": None, "text": "x", "correct": None},
                        {"kind": "turn", "turn": 3, "expected": "30 April", "text": answer, "correct": True}]}


def runs():
    return {"w": {("full", True): [("a", run("Yesterday"))], ("full", False): [("b", run("Yesterday"))],
                  ("chunked_window", True): [("c", run("30 April"))]}}


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.sheet = build_sheet(runs(), {"w": WORKLOAD})

    def grades(self):
        return collect_grades(self.sheet, [
            {"id": i["id"], "correct": int(i["answer"] == "30 April"), "explicit": int(i["answer"] == "30 April"),
             "reason": "r"} for i in self.sheet])

    def test_identical_answers_are_graded_once(self):
        self.assertEqual(sorted(i["answer"] for i in self.sheet), ["30 April", "Yesterday"])

    def test_sheet_does_not_reveal_the_arm(self):
        text = json.dumps(self.sheet)
        for word in ("full", "chunked", "cache", "strategy"):
            self.assertNotIn(word, text)

    def test_session_dates_at_evidence_and_probe(self):
        item = self.sheet[0]
        self.assertEqual(item["session_date_at_question"], "9 May")
        self.assertEqual(item["question"], "When did I run?")
        self.assertEqual(item["evidence"][0]["session_date"], "1 May")
        self.assertIn("I ran yesterday", item["evidence"][0]["exchange"])

    def test_grades_replace_correct_and_keep_the_automatic_grade(self):
        data = runs()
        apply_grades(data, self.grades())
        record = data["w"]["full", False][0][1]["records"][1]
        self.assertEqual((record["correct"], record["explicit"], record["auto_correct"]), (False, False, True))
        self.assertTrue(data["w"]["chunked_window", True][0][1]["records"][1]["correct"])
        self.assertIsNone(data["w"]["full", True][0][1]["records"][0]["correct"])

    def test_ungraded_answer_is_an_error(self):
        data = runs()
        data["w"]["full", True][0][1]["records"][1]["text"] = "new"
        with self.assertRaises(ValueError):
            apply_grades(data, self.grades())

    def test_only_new_answers_are_sent_to_the_judge_and_old_grades_stay(self):
        old, data = self.grades(), runs()
        self.assertEqual(build_sheet(data, {"w": WORKLOAD}, graded=old), [])
        data["w"]["full", True].append(("a2", run("In April")))
        sheet = build_sheet(data, {"w": WORKLOAD}, graded=old)
        self.assertEqual([i["answer"] for i in sheet], ["In April"])
        new = collect_grades(sheet, [{"id": 1, "correct": 0, "explicit": 0, "reason": "r"}])
        store = add_grades({"judge": "j", "sheet_sha256": "s1", "grades": old}, new, "s2", "2026-12-22")
        self.assertEqual([g for g in store["grades"] if g["answer"] != "In April"], old)
        self.assertEqual(store["additions"], [{"date": "2026-12-22", "sheet_sha256": "s2", "grades": 1}])
        apply_grades(data, store["grades"])
        with self.assertRaises(ValueError):
            add_grades(store, new, "s2", "2026-12-22")  # an answer is graded once

    def test_incomplete_duplicate_or_non_binary_verdicts_are_errors(self):
        ok = [{"id": i["id"], "correct": 1, "explicit": 0, "reason": ""} for i in self.sheet]
        for bad in (ok[:1], ok + ok[:1], [{**ok[0], "correct": 2}, ok[1]], [{**ok[0], "correct": 0, "explicit": 1}, ok[1]]):
            with self.assertRaises(ValueError):
                collect_grades(self.sheet, bad)


if __name__ == "__main__":
    unittest.main()
