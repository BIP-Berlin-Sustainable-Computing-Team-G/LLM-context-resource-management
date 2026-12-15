"""Raw runs -> filtered tables -> analysis input, including excluded questions."""

from pathlib import Path
import tempfile
import unittest

from experiments.pipeline.dataset import arm_row, load, per_turn
from experiments.pipeline.process import EXCLUDED, write_tables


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
        workloads = {"w": {("full", c): (Path(__file__), runs(c)) for c in (True, False)}}
        with tempfile.TemporaryDirectory() as directory:
            write_tables(workloads, Path(directory), excluded)
            return workloads, load(Path(directory))

    def test_tables_preserve_the_energy_and_grades(self):
        before, after = self.roundtrip({})
        for key, (_, run) in before["w"].items():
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


if __name__ == "__main__":
    unittest.main()
