"""RQ1 fit and RQ3 Pareto front for the LoCoMo runs."""

import unittest

from experiments.rq1_energy_growth.analyze import linear_fit, turn_rows
from experiments.rq3_tradeoff.analyze import dominated_by, per_correct


def record(turn, prompt_n, cache_n, energy=10.0, seconds=1.0, ignore_eos=True, kind="turn"):
    return {"turn": turn, "kind": kind, "energy_j": energy, "started_unix_s": 0.0, "ended_unix_s": seconds,
            "wall_s": seconds, "ignore_eos": ignore_eos,
            "timings": {"prompt_n": prompt_n, "cache_n": cache_n, "predicted_n": 3}}


class LinearFitTest(unittest.TestCase):
    def test_exact_line(self):
        intercept, slope, r2 = linear_fit([0, 1, 2, 3], [1.0, 3.0, 5.0, 7.0])
        self.assertAlmostEqual(intercept, 1.0)
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(r2, 1.0)

    def test_noise_lowers_r2(self):
        _, slope, r2 = linear_fit([0, 1, 2, 3], [1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(slope, -0.2)
        self.assertAlmostEqual(r2, 0.2)

    def test_needs_two_distinct_x(self):
        with self.assertRaises(ValueError):
            linear_fit([1, 1], [1.0, 2.0])


class TurnRowsTest(unittest.TestCase):
    def test_context_idle_and_probe_flag(self):
        run = {"metadata": {"idle": {"raw_watts": 2.0}}, "records": [
            record(1, 100, 0), record(2, 40, 100, energy=12.0), record(3, 30, 140, ignore_eos=False)]}
        rows = turn_rows(run)
        self.assertEqual([r["context_tokens"] for r in rows], [100, 140, 170])
        self.assertEqual([r["prefilled_tokens"] for r in rows], [100, 40, 30])
        self.assertEqual([r["energy_j"] for r in rows], [8.0, 10.0, 8.0])
        self.assertEqual([r["fixed_length"] for r in rows], [True, True, False])

    def test_rejects_summary_calls(self):
        run = {"metadata": {"idle": {"raw_watts": 0.0}}, "records": [record(1, 10, 0, kind="summary")]}
        with self.assertRaises(ValueError):
            turn_rows(run)


class ParetoTest(unittest.TestCase):
    def test_dominance(self):
        arms = {"cheap_bad": (100.0, 0.5), "dear_good": (300.0, 0.8), "dominated": (200.0, 0.5),
                "tie": (100.0, 0.5), "worst": (400.0, 0.4)}
        result = dominated_by(arms)
        self.assertEqual(result["cheap_bad"], [])
        self.assertEqual(result["tie"], [])
        self.assertEqual(result["dear_good"], [])
        self.assertEqual(result["dominated"], ["cheap_bad", "tie"])
        self.assertEqual(result["worst"], ["cheap_bad", "dear_good", "dominated", "tie"])

    def test_per_correct(self):
        self.assertEqual(per_correct(90.0, 3), 30.0)
        self.assertIsNone(per_correct(90.0, 0))
        self.assertIsNone(per_correct(None, 3))


if __name__ == "__main__":
    unittest.main()
