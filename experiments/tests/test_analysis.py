import unittest

from experiments.harness.analysis import adjusted_energy, cumulative_energy, first_crossing, spread


class AnalysisTests(unittest.TestCase):
    def test_idle_subtraction_preserves_raw_and_signed_values(self):
        record = {"energy_j": 1, "wall_s": 2, "started_unix_s": 10, "ended_unix_s": 12}
        self.assertEqual(adjusted_energy(record, 0.75), -0.5)
        self.assertEqual(record["energy_j"], 1)

    def test_median_and_iqr(self):
        self.assertEqual(spread([9, 1, 5, 3, 7]), {"n": 5, "median": 5, "q1": 3, "q3": 7, "iqr": 4})
        self.assertEqual(spread([2])["iqr"], 0)
        with self.assertRaises(ValueError):
            spread([])

    def test_cumulative_counts_summary_before_answer(self):
        run = {"metadata": {"idle": {"raw_watts": 1}, "condition": {"turns": 2}}, "records": [
            {"turn": 1, "kind": "turn", "energy_j": 2, "wall_s": 1},
            {"turn": 2, "kind": "summary", "energy_j": 4, "wall_s": 1},
            {"turn": 2, "kind": "turn", "energy_j": 3, "wall_s": 1},
        ]}
        self.assertEqual(cumulative_energy(run), [1, 6])

    def test_crossing(self):
        self.assertEqual(first_crossing([1, 3, 4, 5], [1, 2, 4, 6]), 4)
        self.assertEqual(first_crossing([1, 2, 3], [1, 2, 3]), None)
        self.assertEqual(first_crossing([1, 4], [2, 3]), 1)
        with self.assertRaises(ValueError):
            first_crossing([1], [2, 3])

    def test_summary_payback_must_follow_summary_and_persist_to_horizon(self):
        from experiments.rq4_summary_breakeven.first_version.analyze import sustained_payback

        reference = [5, 10, 15, 20, 25]
        self.assertEqual(sustained_payback([4, 9, 16, 19, 24], reference, 2), 4)
        self.assertEqual(sustained_payback([4, 9, 14, 19, 24], reference, 3), 3)
        self.assertIsNone(sustained_payback([4, 9, 14, 19, 26], reference, 2))
        self.assertIsNone(sustained_payback([4, 9, 14, 19, 24], reference, None))

    def test_figures_reject_simulated_measurements(self):
        import tempfile
        import json
        from pathlib import Path
        from experiments.rq2_strategies.first_version.generate import generate

        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "mock.json").write_text(json.dumps({"metadata": {"dry_run": True}}))
            with self.assertRaisesRegex(ValueError, "provenance"):
                generate(raw, raw / "figures", None)
            self.assertFalse((raw / "figures").exists())

    def test_quality_can_be_aggregated_without_energy(self):
        from experiments.harness import analysis

        self.assertTrue(hasattr(analysis, "quality_metrics"))
        run = {"metadata": {"condition": {"turns": 10, "strategy": "full", "cache": True,
                                         "mode": "quality", "conversation": "demo"}},
               "records": [
                   {"kind": "turn", "graded": True, "grade": True, "fact_position": "early"},
                   {"kind": "turn", "graded": True, "grade": False, "fact_position": "recent"},
               ]}
        [result] = analysis.quality_metrics([run])
        self.assertEqual((result["correct"], result["graded"], result["accuracy"]), (1, 2, 0.5))
        self.assertEqual(result["positions"], {"early": [1, 1], "middle": [0, 0], "recent": [0, 1]})

    def test_quality_report_contains_every_probe_and_summary_count(self):
        import csv
        import tempfile
        from pathlib import Path
        from experiments.rq2_strategies.first_version import analyze

        self.assertTrue(hasattr(analyze, "render_quality"))
        with tempfile.TemporaryDirectory() as output:
            target = Path(output)
            run = {"metadata": {"condition": {"turns": 10, "strategy": "rolling", "cache": True,
                                             "mode": "quality", "conversation": "demo", "repetition": 1}},
                   "records": [
                       {"kind": "summary", "turn": 2},
                       {"kind": "turn", "turn": 2, "graded": True, "grade": False, "fact_position": "early",
                        "expected": "code1", "text": "code2"},
                   ]}
            analyze.render_quality([run], target)
            self.assertNotIn(b"\r\n", (target / "probes.csv").read_bytes())
            with (target / "probes.csv").open(newline="") as file:
                [probe] = csv.DictReader(file)
            self.assertEqual((probe["conversation"], probe["expected"], probe["answer"], probe["correct"]),
                             ("demo", "code1", "code2", "False"))
            self.assertEqual(probe["summary_calls_before_probe"], "1")
            self.assertTrue((target / "accuracy_t10.png").exists())
            self.assertFalse((target / "energy_t10.png").exists())

    def test_rq4_quantifies_summary_overhead_and_qualifies_early_crossing(self):
        from experiments.rq4_summary_breakeven.first_version import analyze

        self.assertTrue(hasattr(analyze, "summary_cost_and_payback"))
        run = {"metadata": {"idle": {"raw_watts": 1}, "condition": {"turns": 3}}, "records": [
            {"turn": 1, "kind": "turn", "energy_j": 2, "wall_s": 1},
            {"turn": 2, "kind": "summary", "energy_j": 3, "wall_s": 1},
            {"turn": 2, "kind": "turn", "energy_j": 3, "wall_s": 1},
            {"turn": 3, "kind": "turn", "energy_j": 2, "wall_s": 1},
        ]}
        result = analyze.summary_cost_and_payback([run], [1, 5, 6], [2, 4, 7])
        self.assertEqual(result["t_star"], 1)
        self.assertEqual(result["first_crossing_after_summary"], 3)
        self.assertEqual(result["sustained_payback"], 3)
        self.assertEqual(result["summary_energy_median_j"], 2)
        self.assertEqual(result["final_delta_j"], -1)
