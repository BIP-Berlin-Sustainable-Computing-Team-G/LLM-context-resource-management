"""LoCoMo replay against the in-memory mock server."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.harness.energy import CodeCarbonRun, FakeMeter
from experiments.harness.llama_client import LlamaClient
from experiments.tests.mock_llama_server import MockLlama
from experiments.pipeline import run as pipeline
from experiments.pipeline.run import (
    CONFIG, Settings, arm_order, load_config, load_workload, plan_arms, replay, token_counts, validate,
)
from experiments.pipeline.build_workload import PROBES, TOTAL_TURNS

SETTINGS = Settings(
    probe_max_tokens=64, summary_max_tokens=512, summary_every=10, window_k=10, window_step=5,
    summary_prompt="memory", cooldown_seconds=0, idle_seconds=1, interval_ms=100,
    codecarbon_country="DEU", codecarbon_interval_seconds=10, warmup_turns=3,
)
PROBE_TURNS = {turn for turn, _ in PROBES}


def workload():
    turns = [
        {"user": f"[Memory check] q{t}", "assistant": f"gold {t}", "expected": f"gold {t}", "position": "early"}
        if t in PROBE_TURNS else
        {"user": f"user line {t}", "assistant": f"tim line {t}", "expected": None, "position": None}
        for t in range(1, TOTAL_TURNS + 1)
    ]
    return {"id": "w", "names": ["John", "Tim"], "system": "You are Tim.", "turns": turns,
            "probes": [list(p) for p in PROBES]}


def run(strategy, cache, settings=SETTINGS):
    mock = MockLlama(cache=cache, slots=2)
    client = LlamaClient("http://mock", opener=mock)
    data = workload()
    result = replay(client, FakeMeter(100), CodeCarbonRun("DEU", 10, dry_run=True),
                    data, strategy, settings, 42, 30, counts=token_counts(client, data))
    return mock, result["records"]


class ReplayTest(unittest.TestCase):
    def test_summary_every_ten_turns_in_slot_one(self):
        mock, records = run("periodic_summary", True)
        summaries = [r for r in records if r["kind"] == "summary"]
        self.assertEqual([r["turn"] for r in summaries], [11, 21, 31, 41])
        self.assertEqual([r["summarizes_through_turn"] for r in summaries], [10, 20, 30, 40])
        self.assertTrue(all(r["slot"] == 1 for r in summaries))
        self.assertTrue(all(r["slot"] == 0 for r in records if r["kind"] == "turn"))
        self.assertEqual([p.get("id_slot") for p in mock.requests if p["max_tokens"] == 512], [1] * 4)

    def test_probes_answer_naturally_and_other_turns_have_fixed_length(self):
        _, records = run("full", True)
        turns = [r for r in records if r["kind"] == "turn"]
        self.assertEqual(len(turns), TOTAL_TURNS)
        for record in turns:
            probe = record["turn"] in PROBE_TURNS
            self.assertEqual(record["ignore_eos"], not probe)
            self.assertEqual(record["max_tokens"], 64 if probe else 30)
            self.assertEqual(record["f1"] is not None, probe)

    def test_checks_pass_with_and_without_cache(self):
        for strategy in ("full", "chunked_window", "periodic_summary", "sliding_window",
                         "batch_summary", "rolling_summary"):
            for cache in (True, False):
                with self.subTest(strategy=strategy, cache=cache):
                    self.assertEqual(validate(run(strategy, cache)[1], cache), [])

    def test_window_prefix_breaks_only_at_drops(self):
        _, records = run("chunked_window", True)
        broken = [r["turn"] for r in records if r["kind"] == "turn" and not r["extends_previous"]]
        self.assertEqual(broken, [1, 17, 22, 27, 32, 37, 42, 47])

    def test_lost_reuse_is_reported(self):
        _, records = run("full", True)
        records[5]["timings"]["cache_n"] = 1
        self.assertTrue(any("Prefix reuse lost" in m for m in validate(records, True)))

    def test_arm_order_alternates_cache(self):
        arms = arm_order(["full", "chunked_window", "periodic_summary"], 42)
        self.assertEqual(sorted(arms), sorted((s, c) for s in ("full", "chunked_window", "periodic_summary")
                                              for c in (True, False)))
        self.assertTrue(all(a[1] != b[1] for a, b in zip(arms, arms[1:])))

    def test_rolling_summarises_after_every_turn(self):
        _, records = run("rolling_summary", False)
        summaries = [r["turn"] for r in records if r["kind"] == "summary"]
        self.assertEqual(summaries, list(range(2, TOTAL_TURNS + 1)))

    def test_batch_summarises_when_the_backlog_is_large(self):
        from dataclasses import replace
        _, records = run("batch_summary", True, replace(SETTINGS, batch_token_budget=60))  # mock: 3 tokens/message
        summaries = [r for r in records if r["kind"] == "summary"]
        self.assertTrue(summaries)
        self.assertTrue(all(r["slot"] == 1 for r in summaries))
        self.assertTrue(all(r["summarizes_through_turn"] <= r["turn"] - 6 for r in summaries))

    def test_cache_off_only_strategies_get_one_arm(self):
        arms = arm_order(["full", "sliding_window", "rolling_summary"], 42,
                         cache_off_only=("sliding_window", "rolling_summary"))
        self.assertEqual(sorted(arms), sorted([("full", True), ("full", False),
                                               ("sliding_window", False), ("rolling_summary", False)]))

    def test_workloads_load(self):
        for path in ("data/workloads/locomo/workload.json", "data/workloads/locomo/workload-long.json"):
            data = load_workload(path)
            self.assertEqual(len(data["turns"]), {"workload.json": 50, "workload-long.json": 100}[path.split("/")[-1]])


class RoundTest(unittest.TestCase):
    """Repeated measurements: every round measures all arms in its own order."""

    def arms(self, number):
        return [arm[:3] for arm in plan_arms(load_config(CONFIG)[0]["experiment"], "measure", number)]

    def test_every_round_has_the_twenty_arms_of_the_first_one(self):
        first = set()
        for path in Path("data/raw/locomo").glob("*.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))["metadata"]
            if meta.get("round", 1) == 1:
                first.add((meta["workload_id"], meta["strategy"], meta["cache"]))
        self.assertEqual(len(first), 20)
        for number in (2, 3):
            arms = [(load_workload(path)["id"], strategy, cache) for path, strategy, cache in self.arms(number)]
            self.assertEqual(len(arms), 20)
            self.assertEqual(set(arms), first)

    def test_order_changes_between_rounds_and_conversations_and_is_reproducible(self):
        def strategies(arms):
            return [list(dict.fromkeys(s for path, s, _ in arms if path == wanted))
                    for wanted in dict.fromkeys(path for path, *_ in arms)]

        second, third = strategies(self.arms(2)), strategies(self.arms(3))
        self.assertEqual(self.arms(2), self.arms(2))
        self.assertNotEqual(second, third)
        self.assertNotEqual(second[0], second[1])

    def test_cache_order_is_reversed_from_round_to_round(self):
        for number, first in ((2, False), (3, True)):
            arms = [arm for arm in self.arms(number) if arm[1] not in ("sliding_window", "rolling_summary")]
            self.assertEqual([cache for *_, cache in arms], [first, not first] * 8)


CARBON = {"energy_j": 12.5, "emissions_kg": 0.001}


class MeasureTest(unittest.TestCase):
    """The measuring loop with mock server and meters: failures, and continuing a stopped round."""

    def measure(self, root, readings, number=2):
        """readings: CodeCarbon total of each replay, in order."""
        config = root / "config.toml"
        config.write_text("""
[server]
binary = "x"
build = 1
model_path = "x"
model_sha256 = "x"
port = 1
slots = 2
flags = []
cache_on_flags = []
cache_off_flags = ["--no-cache-prompt"]
[measurement]
probe_max_tokens = 64
summary_max_tokens = 512
summary_every = 10
window_k = 10
window_step = 5
summary_prompt = "memory"
cooldown_seconds = 0
idle_seconds = 0.01
interval_ms = 100
codecarbon_country = "DEU"
codecarbon_interval_seconds = 10
warmup_turns = 3
[experiment]
seed = 42
[[experiment.runs]]
workload = "data/workloads/locomo/workload.json"
strategies = ["full"]
""", encoding="utf-8")
        readings = iter(readings)

        class Tracker(CodeCarbonRun):
            def __init__(self, country, interval, *, dry_run=False):
                super().__init__(country, interval, dry_run=True)
                if not dry_run:
                    self.total = next(readings)

        @contextmanager
        def server(config, cache, verified, *, dry_run):
            yield LlamaClient("http://mock", opener=MockLlama(cache=cache, slots=2)), {"cache_enabled": cache}

        power = {"power_state": "AC", "power_mode": "0"}
        with patch.multiple(
                pipeline, running_server=server, CodeCarbonRun=Tracker, PowermetricsMeter=FakeMeter,
                RAW_ROOT=root, sudo_probe=lambda *_: None, check_power_state=lambda *_: None,
                environment=lambda: {"git_dirty": False}, environment_power=lambda: power,
                validate_power_measurement=lambda *_: []), \
                patch.object(pipeline.ServerConfig, "verify", lambda _: {}):
            return pipeline.run("measure", config_path=config, battery_percent=80, round_number=number,
                                log=lambda _: None)

    def caches(self, folder):
        runs = [json.loads(p.read_text(encoding="utf-8"))["metadata"] for p in folder.glob("*.json")]
        return sorted((meta["round"], meta["cache"]) for meta in runs)

    def test_replay_without_codecarbon_fails_and_the_round_can_be_completed(self):
        for missing in (None, {}, {"energy_j": None}, {"energy_j": 0.0}):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with self.assertRaisesRegex(RuntimeError, "CodeCarbon"):
                    self.measure(root, [CARBON, missing])
                self.assertEqual(self.caches(root / "locomo"), [(2, False)])
                self.assertEqual(self.caches(root / "locomo_incomplete"), [(2, True)])
                self.measure(root, [CARBON])  # only the missing arm is measured
                self.assertEqual(self.caches(root / "locomo"), [(2, False), (2, True)])
                with self.assertRaisesRegex(ValueError, "complete"):
                    self.measure(root, [])
                self.measure(root, [CARBON, CARBON], number=3)
                self.assertEqual(len(self.caches(root / "locomo")), 4)


if __name__ == "__main__":
    unittest.main()
