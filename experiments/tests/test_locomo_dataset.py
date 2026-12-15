"""Aggregation for the LoCoMo re-run."""

import unittest

from experiments.pipeline.dataset import arm_row, per_turn
from experiments.rq4_summary_breakeven.analyze import sustained_payback, t_star


def record(turn, kind="turn", energy=10.0, seconds=1.0, **extra):
    return {"turn": turn, "kind": kind, "energy_j": energy, "started_unix_s": 0.0, "ended_unix_s": seconds,
            "wall_s": seconds, "timings": {"prompt_n": 5, "cache_n": 1, "predicted_n": 3},
            "correct": None, "f1": None, "position": None, "ignore_eos": True, **extra}


def run(records, turns=3, idle=2.0):
    return {"metadata": {"turns": turns, "idle": {"raw_watts": idle}}, "records": records, "codecarbon": None}


class AnalyzeTest(unittest.TestCase):
    def test_summary_energy_counts_towards_its_turn_and_idle_is_subtracted(self):
        data = run([record(1), record(2, "summary", 20.0, hit_cap=False), record(2), record(3)])
        self.assertEqual(per_turn(data), [8.0, 26.0, 8.0])

    def test_arm_row(self):
        data = run([record(1), record(2, "summary", 20.0, hit_cap=True),
                    record(2, correct=True, f1=0.5, position="early", ignore_eos=False),
                    record(3, correct=False, f1=0.0, position="recent", ignore_eos=False)])
        row = arm_row("periodic_summary", True, data)
        self.assertEqual(row["energy_j"], 42.0)
        self.assertEqual(row["summary_energy_j"], 18.0)
        self.assertEqual((row["summaries"], row["summaries_at_cap"]), (1, 1))
        self.assertEqual((row["correct"], row["correct_early"], row["correct_recent"]), (1, "1/1", "0/1"))
        self.assertEqual(row["mean_f1"], 0.25)

    def test_energy_per_correct_is_undefined_without_correct_answers(self):
        data = run([record(1, correct=False, f1=0.0, position="early")], turns=1)
        self.assertIsNone(arm_row("rolling_summary", False, data)["energy_per_correct_j"])

    def test_payback_needs_to_exceed_noise_and_last(self):
        reference = [100, 200, 300, 400]
        self.assertIsNone(sustained_payback([99, 198, 297, 396], reference, 0.05))
        self.assertEqual(sustained_payback([99, 180, 270, 360], reference, 0.05), 2)
        self.assertIsNone(sustained_payback([90, 180, 270, 399], reference, 0.05))

    def test_t_star(self):
        self.assertEqual(t_star(110, 31, 30), 110)
        self.assertIsNone(t_star(110, 30, 31))


if __name__ == "__main__":
    unittest.main()
