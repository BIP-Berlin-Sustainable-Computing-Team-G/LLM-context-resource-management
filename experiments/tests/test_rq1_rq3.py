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
    """Lena's RQ1 collection: two rounds of both cache settings, CodeCarbon on."""

    def test_schedule_is_two_rounds_with_reversed_cache_order(self):
        from experiments.harness.runner import load_config, make_schedule
        from experiments.rq1_energy_growth.collect import CONFIG

        run = load_config(CONFIG)[0]["experiment"]
        blocks = make_schedule(run["conversations"], run["strategies"], run["turns"], run["cache"],
                               run["repetitions"], run["order_seed"])
        self.assertEqual([[(c.strategy, c.cache, c.turns) for c in block] for block in blocks],
                         [[("full", False, 40), ("full", True, 40)], [("full", True, 40), ("full", False, 40)]])
        self.assertEqual(run["seed"], 42)

    def test_codecarbon_settings_match_locomo(self):
        from experiments.harness.runner import load_config
        from experiments.pipeline.run import CONFIG as LOCOMO
        from experiments.rq1_energy_growth.collect import CONFIG

        rq1, locomo = (load_config(path)[0]["measurement"] for path in (CONFIG, LOCOMO))
        self.assertIs(rq1["codecarbon_enabled"], True)
        for key in ("codecarbon_country", "codecarbon_interval_seconds", "interval_ms", "idle_seconds",
                    "cooldown_seconds", "warmup_turns"):
            self.assertEqual(rq1[key], locomo[key])

    def test_collection_refuses_to_run_without_codecarbon(self):
        from experiments.rq1_energy_growth import collect

        config, digest = collect.load_config(collect.CONFIG)
        config["measurement"]["codecarbon_enabled"] = False
        with patch.object(collect, "load_config", return_value=(config, digest)), \
                patch.object(collect, "sudo_session", side_effect=AssertionError("asked for sudo")):
            with self.assertRaisesRegex(ValueError, "CodeCarbon"):
                collect.rq1_pipeline(battery_percent=80)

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


class Rq1ProcessTest(unittest.TestCase):
    WORKLOAD = {"turns": [
        {"user": "The code is A1. Explain x.", "assistant": "Noted.", "expected": None, "position": None},
        {"user": "What is the code?", "assistant": "A1", "expected": "A1", "position": "early"}]}

    def run_with(self, cache, probe="A1\n</think>"):
        records = [{"kind": "turn", "turn": t, "text": text, "expected": None, "fact_position": pos,  # energy runs store no gold
                    "timings": {"prompt_n": 5, "cache_n": 0, "predicted_n": 64}, "energy_j": 2.0, "wall_s": 1.0,
                    "started_unix_s": 0.0, "ended_unix_s": 1.0, "ignore_eos": True}
                   for t, text, pos in ((1, "x is", None), (2, probe, "early"))]
        return {"metadata": {"condition": {"strategy": "full", "cache": cache, "conversation": "text", "turns": 2},
                             "dry_run": False, "measurement_mismatches": [], "invocation_id": "i",
                             "idle": {"raw_watts": 0.5}, "workload_sha256": "w"},
                "codecarbon": None, "records": records}

    def write(self, directory, name, run):
        (Path(directory) / name).write_text(json.dumps(run), encoding="utf-8")

    def test_one_run_per_cache_setting_is_required(self):
        from experiments.rq1_energy_growth.process import load_raw

        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, "a.json", self.run_with(True))
            with self.assertRaises(ValueError):
                load_raw(directory, "w")
            self.write(directory, "b.json", self.run_with(False))
            self.assertEqual(set(load_raw(directory, "w")), {("full", True), ("full", False)})
            with self.assertRaises(ValueError):
                load_raw(directory, "other workload")
            self.write(directory, "c.json", self.run_with(False))
            with self.assertRaises(ValueError):
                load_raw(directory, "w")

    def test_repeats_need_codecarbon_and_complete_rounds(self):
        from experiments.rq1_energy_growth.process import load_raw

        def repeat(cache, repetition, carbon={"energy_j": 5.0, "emissions_kg": 0.001}):
            run = self.run_with(cache)
            run["metadata"]["condition"]["repetition"] = repetition
            return {**run, "codecarbon": carbon}

        with tempfile.TemporaryDirectory() as directory:
            for repetition in (1, 2):
                for cache in (True, False):
                    self.write(directory, f"{repetition}{cache}.json", repeat(cache, repetition))
            loaded = load_raw(directory, "w", rounds=2, codecarbon=True)
            self.assertEqual({key: len(runs) for key, runs in loaded.items()}, {("full", True): 2, ("full", False): 2})
            self.write(directory, "2True.json", repeat(True, 2, None))
            with self.assertRaisesRegex(ValueError, "CodeCarbon"):
                load_raw(directory, "w", rounds=2, codecarbon=True)
            (Path(directory) / "2True.json").unlink()
            with self.assertRaises(ValueError):
                load_raw(directory, "w", rounds=2, codecarbon=True)

    def test_sheet_is_blind_and_grades_equal_answers_once(self):
        from experiments.rq1_energy_growth.process import build_sheet

        runs = {("full", c): [("p", self.run_with(c))] for c in (True, False)}
        items = build_sheet(runs, self.WORKLOAD)
        self.assertEqual(sorted((i["task"], i["turn"], i["gold"]) for i in items),
                         [("open", 1, None), ("recall", 2, "A1")])
        self.assertNotIn("cache", json.dumps(items))
        recall = next(i for i in items if i["task"] == "recall")
        self.assertEqual(recall["evidence"], "The code is A1. Explain x.")
        runs["full", True] = [("p", self.run_with(True, "B2"))]
        self.assertEqual(len(build_sheet(runs, self.WORKLOAD)), 3)

    def test_recall_and_open_grades_land_in_separate_tables(self):
        from experiments.pipeline.dataset import load, read_csv
        from experiments.rq1_energy_growth.process import build_sheet, grade_items, write_rq1_tables

        with tempfile.TemporaryDirectory() as directory:
            for cache in (True, False):
                self.write(directory, f"{cache}.json", self.run_with(cache))
            runs = {("full", c): [(Path(directory) / f"{c}.json", self.run_with(c))] for c in (True, False)}
            sheet = build_sheet(runs, self.WORKLOAD)
            grades = grade_items(sheet, [{"id": i["id"], "correct": 1, "reason": "r"} for i in sheet])
            with self.assertRaises(ValueError):
                grade_items(sheet, [{"id": 1, "correct": 1, "reason": "r"}])
            write_rq1_tables(runs, self.WORKLOAD, grades, directory)
            answers = read_csv(Path(directory) / "answers.csv")
            self.assertEqual([(a["turn"], a["correct"], a["auto_correct"]) for a in answers], [("2", "True", "True")] * 2)
            opened = read_csv(Path(directory) / "open_answers.csv")
            self.assertEqual([(a["turn"], a["on_task"]) for a in opened], [("1", "True")] * 2)
            loaded = load(directory)["rq1-text"]["full", True][1]
            self.assertEqual([r["correct"] for r in loaded["records"]], [None, True])


if __name__ == "__main__":
    unittest.main()
