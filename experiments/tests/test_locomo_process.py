"""Raw runs -> filtered tables -> analysis input, including excluded questions and repeated replays."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from experiments.pipeline.dataset import arm_row, load, load_replays, per_turn
from experiments.pipeline.process import EXCLUDED, RAW, load_raw, write_tables


def record(turn, kind="turn", **extra):
    return {"turn": turn, "kind": kind, "energy_j": 10.123456789012345, "started_unix_s": 100.0,
            "ended_unix_s": 101.5, "wall_s": 1.4, "timings": {"prompt_n": 5, "cache_n": 1, "predicted_n": 3},
            "ignore_eos": True, "hit_cap": None, "extends_previous": True, "position": None, "category": None,
            "expected": None, "correct": None, "text": "x", **extra}


def probe(turn, correct):
    return record(turn, ignore_eos=False, position="early", category=2, expected="gold", text='a "b"\nc',
                  correct=correct, explicit=False, auto_correct=True, recall=1.0, f1=0.5, judge_reason="r")


def runs(cache):
    return {"metadata": {"turns": 3, "idle": {"raw_watts": 0.3}, "invocation_id": "i"},
            "codecarbon": {"energy_j": 9.5, "emissions_kg": 0.001},
            "records": [record(1), record(2, "summary", hit_cap=False), probe(2, True), probe(3, False)]}


class ProcessTest(unittest.TestCase):
    def roundtrip(self, excluded):
        workloads = {"w": {("full", c): [(Path(__file__), runs(c))] for c in (True, False)}}
        with tempfile.TemporaryDirectory() as directory:
            write_tables(workloads, Path(directory), excluded)
            return workloads, load(Path(directory))

    def test_tables_preserve_the_energy_and_grades(self):
        before, after = self.roundtrip({})
        for key, [(_, run)] in before["w"].items():
            path, loaded = after["w"][key]
            self.assertEqual(per_turn(loaded), per_turn(run))
            self.assertEqual(arm_row(*key, loaded), arm_row(*key, run))
            self.assertEqual(loaded["records"][2]["text"], 'a "b"\nc')

    def test_excluded_question_leaves_accuracy_but_not_energy(self):
        _, full = self.roundtrip({})
        _, after = self.roundtrip({("w", 3): "wrong gold answer"})
        a, b = full["w"]["full", True][1], after["w"]["full", True][1]
        self.assertEqual((arm_row("full", True, a)["correct"], arm_row("full", True, a)["probes"]), (1, 2))
        self.assertEqual((arm_row("full", True, b)["correct"], arm_row("full", True, b)["probes"]), (1, 1))
        self.assertEqual(per_turn(a), per_turn(b))

    def test_excluded_question_must_exist(self):
        with self.assertRaises(ValueError):
            self.roundtrip({("w", 1): "not a probe"})

    def test_the_two_questions_with_a_wrong_key_are_excluded(self):
        self.assertEqual(set(EXCLUDED), {("locomo-conv-43", 50), ("locomo-conv-48", 32)})


class ReplayTest(unittest.TestCase):
    """Two replays of one arm stay separate; RQ1 control and RQ3 keep reading the first one."""

    def test_replays_are_kept_apart_and_load_returns_the_first(self):
        first, second = runs(True), runs(True)
        second["records"][0]["energy_j"] = 99.0
        second["records"][3]["correct"] = True
        with tempfile.TemporaryDirectory() as directory:
            write_tables({"w": {("full", True): [(Path(__file__), first), (Path(__file__), second)]}}, directory, {})
            both = [run for _, run in load_replays(directory)["w"]["full", True]]
            self.assertEqual([per_turn(run) for run in both], [per_turn(first), per_turn(second)])
            self.assertEqual([arm_row("full", True, run)["correct"] for run in both], [1, 2])
            self.assertEqual(per_turn(load(directory)["w"]["full", True][1]), per_turn(first))
            self.assertEqual(per_turn(load(directory, replay=2)["w"]["full", True][1]), per_turn(second))

    def copy(self, root, change, drop=()):
        """A second round made from the raw files of the first."""
        for path in RAW.glob("*.json"):
            run = json.loads(path.read_text(encoding="utf-8"))
            meta = run["metadata"]
            if meta.get("round", 1) != 1:
                continue
            shutil.copy(path, root / path.name)
            if (meta["strategy"], meta["cache"]) not in drop:
                meta.update(round=2)
                change(run)
                (root / f"second-{path.name}").write_text(json.dumps(run), encoding="utf-8")

    def test_raw_rounds_become_replays_of_every_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            self.copy(Path(directory), lambda run: None)
            loaded = load_raw(directory)
            self.assertEqual(sorted(len(arms) for arms in loaded.values()), [10, 10])
            for arms in loaded.values():
                for replays in arms.values():
                    self.assertEqual([run["metadata"].get("round", 1) for _, run in replays], [1, 2])

    def test_incomplete_round_duplicate_arm_and_missing_codecarbon_are_errors(self):
        def no_carbon(run):
            run["codecarbon"] = None

        def same_round(run):
            run["metadata"]["round"] = 1

        for message, change, drop in (("incomplete", lambda run: None, [("full", True)]),
                                      ("CodeCarbon", no_carbon, ()), ("Duplicate", same_round, ())):
            with self.subTest(message), tempfile.TemporaryDirectory() as directory:
                self.copy(Path(directory), change, drop)
                with self.assertRaisesRegex(ValueError, message):
                    load_raw(directory)


if __name__ == "__main__":
    unittest.main()
