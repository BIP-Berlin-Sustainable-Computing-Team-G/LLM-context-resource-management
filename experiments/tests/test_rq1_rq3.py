"""RQ1 fit and RQ3 Pareto front for the LoCoMo runs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from experiments.rq1_energy_growth.analyze import linear_fit, turn_rows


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


class TradeoffTest(unittest.TestCase):
    """Valeriia's RQ3 script on the filtered LoCoMo tables."""

    def table(self, rows):
        return pd.DataFrame([{"length": 50, "strategy": s, "cache": c, "energy_j": e, "correct": k, "graded": 4,
                              "accuracy": k / 4} for s, c, e, k in rows])

    def test_pareto_front_and_energy_per_correct(self):
        from experiments.rq3_tradeoff.analyze import add_rq3_metrics

        result = add_rq3_metrics(self.table([
            ("full", True, 300.0, 4), ("batch_summary", True, 200.0, 2), ("chunked_window", True, 250.0, 2),
            ("rolling_summary", False, 400.0, 0)]))
        self.assertEqual(result["pareto_optimal"].tolist(), [True, True, False, False])
        self.assertEqual(result["energy_per_correct_j"].tolist()[:3], [75.0, 100.0, 125.0])
        self.assertTrue(pd.isna(result["energy_per_correct_j"].iloc[3]))

    def test_filtered_data_has_every_measured_arm_and_coverage_is_complete(self):
        from experiments.rq3_tradeoff.analyze import coverage_table, read_filtered_data

        data = read_filtered_data()
        self.assertEqual(sorted(data.groupby("length").size().to_dict().items()), [(50, 10), (100, 10)])
        self.assertEqual(sorted(set(zip(data["length"], data["graded"]))), [(50, 9), (100, 18)])
        self.assertTrue(coverage_table(data)["complete_for_pareto"].all())


class CollectTest(unittest.TestCase):
    """Lena's RQ1 collection, reduced to one replay per cache setting."""

    def test_schedule_is_one_conversation_with_and_without_cache(self):
        from experiments.harness.runner import load_config, make_schedule
        from experiments.rq1_energy_growth.collect import CONFIG

        run = load_config(CONFIG)[0]["experiment"]
        blocks = make_schedule(run["conversations"], run["strategies"], run["turns"], run["cache"],
                               run["repetitions"], run["seed"])
        self.assertEqual(sorted((c.strategy, c.cache, c.turns) for b in blocks for c in b),
                         [("full", False, 40), ("full", True, 40)])

    def test_short_conversations_are_rejected(self):
        from experiments.rq1_energy_growth.collect import workload_failures

        limits = {"min_prompt_tokens": 100, "min_median_reply_tokens": 10}
        good = [{"prompt_tokens": 50, "reply_tokens": 12}, {"prompt_tokens": 120, "reply_tokens": 12}]
        self.assertEqual(workload_failures("x", good, limits), [])
        self.assertEqual(len(workload_failures("x", [{"prompt_tokens": 50, "reply_tokens": 5}], limits)), 2)

    def test_collection_stops_before_sudo_when_the_workload_is_missing(self):
        from experiments.rq1_energy_growth import collect

        with tempfile.TemporaryDirectory() as empty, patch.object(collect, "DATA", Path(empty)), \
                patch.object(collect, "STATS_DIR", Path(empty)), \
                patch.object(collect, "sudo_session", side_effect=AssertionError("asked for sudo")):
            with self.assertRaises(ValueError):
                collect.rq1_pipeline(battery_percent=80)


class RunLoadingTest(unittest.TestCase):
    def test_both_cache_settings_of_one_invocation_are_required(self):
        from experiments.rq1_energy_growth.analyze import load_long_replies

        def write(directory, name, cache, mismatches=()):
            (Path(directory) / name).write_text(json.dumps({"metadata": {
                "condition": {"strategy": "full", "cache": cache, "conversation": "text"}, "dry_run": False,
                "measurement_mismatches": list(mismatches), "invocation_id": "i"}, "records": []}))

        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(load_long_replies(Path(directory)))
            write(directory, "a.json", True)
            with self.assertRaises(ValueError):
                load_long_replies(Path(directory))
            write(directory, "b.json", False)
            self.assertEqual(set(load_long_replies(Path(directory))), {("full", True), ("full", False)})
            write(directory, "c.json", False)
            with self.assertRaises(ValueError):
                load_long_replies(Path(directory))


if __name__ == "__main__":
    unittest.main()
