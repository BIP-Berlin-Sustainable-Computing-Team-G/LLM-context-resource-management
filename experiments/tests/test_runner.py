import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.harness.context_strategies import Message
from experiments.harness.energy import CodeCarbonRun, FakeMeter
from experiments.harness.llama_client import LlamaClient
from experiments.harness.runner import Condition, Settings, make_schedule, replay, validate_measurement
from experiments.harness.server import ServerConfig
from experiments.tests.mock_llama_server import MockLlama
from experiments.harness.workload import Conversation, Turn


class RunnerTests(unittest.TestCase):
    def test_resume_rejects_noncontiguous_or_invalid_results(self):
        from experiments.harness import runner
        from experiments.harness.records import write_json

        self.assertTrue(hasattr(runner, "resume_positions"))
        with TemporaryDirectory() as output:
            root = Path(output)
            run_id = "a" * 32
            first = Condition("full", True, 10, "quality", "code", 1)
            second = Condition("batch", True, 10, "quality", "code", 1)
            shared = {"invocation_id": run_id, "git_dirty": False, "git_commit": "test", "config": {}}
            side = {"model_sha256": "test-model", "llama_version": "test-server"}
            args = (root, [[first, second]], {"code": "frozen"}, shared, side, None)
            base = {**shared, **side, "block": 1, "workload_sha256": "frozen",
                    "expected_battery_percent": None}
            write_json(root / f"{run_id}-01-002.json", {"metadata": {
                **base, "condition": vars(second), "condition_index": 2, "measurement_mismatches": [],
            }})
            with self.assertRaisesRegex(ValueError, "contiguous"):
                runner.resume_positions(*args)
            write_json(root / f"{run_id}-01-001.json", {"metadata": {
                **base, "condition": vars(first), "condition_index": 1,
                "measurement_mismatches": ["fixed length mismatch"],
            }})
            with self.assertRaisesRegex(ValueError, "failed measurement"):
                runner.resume_positions(*args)
    def test_quality_smoke_records_selected_design(self):
        from experiments.harness import runner

        self.assertTrue(hasattr(runner, "quality_design"))
        original = {"turns": [10, 20, 40], "repetitions": {"energy": 5, "quality": 1}}
        chosen = runner.quality_design(original, ["code", "text"], ["code"], [10])
        self.assertEqual(chosen, {**original, "turns": [10], "repetitions": {"quality": 1},
                                  "conversations": ["code"]})
        with self.assertRaises(ValueError):
            runner.quality_design(original, ["code", "text"], ["unknown"], [10])
    def test_missing_cache_timing_invalidates_run(self):
        condition = Condition("full", True, 1, "energy", "demo", 1)
        rows = [{"turn": 1, "timings": {"cache_n": None, "predicted_n": 64},
                 "ignore_eos": True, "max_tokens": 64, "reasoning": None, "text": "answer"}]
        self.assertIn("Missing cache_n at turn 1", validate_measurement(rows, condition))

    def test_unmetered_replay_keeps_grade_without_energy(self):
        from experiments.harness import energy

        self.assertTrue(hasattr(energy, "Unmetered"))
        client = LlamaClient("http://mock", opener=MockLlama(True))
        conversation = Conversation("demo", "System", (Turn("alpha", "frozen", "mock reply", "early"),))
        condition = Condition("full", True, 1, "quality", "demo", 1)
        with_meter = replay(client, energy.Unmetered(), CodeCarbonRun("DEU", 15, dry_run=True),
                            conversation, condition, Settings(), 42, {})
        self.assertIs(with_meter["records"][0]["grade"], True)
        self.assertIsNone(with_meter["records"][0]["energy_j"])
        self.assertIsNone(with_meter["codecarbon"])

    def test_replay_uses_frozen_history_and_measures_summaries(self):
        mock = MockLlama(cache=True)
        client = LlamaClient("http://mock", opener=mock)
        conversation = Conversation("demo", "System", (
            Turn("alpha", "frozen one"),
            Turn("beta", "frozen two", "mock reply", "early"),
        ))
        condition = Condition("rolling", True, 2, "quality", "demo", 1)
        result = replay(
            client, FakeMeter(100), CodeCarbonRun("DEU", 15, dry_run=True),
            conversation, condition, Settings(), 42, {},
        )
        self.assertEqual([row["kind"] for row in result["records"]], ["turn", "summary", "turn"])
        self.assertTrue(all(row["energy_j"] > 0 for row in result["records"]))
        self.assertEqual(result["records"][-1]["grade"], True)
        self.assertIsNone(result["records"][1]["grade"])
        self.assertEqual(mock.requests[-1]["messages"][-2]["content"], "frozen one")
        self.assertEqual(mock.requests[1]["messages"][0]["content"], Settings().summary_prompt)
        self.assertTrue(all(not request["ignore_eos"] for request in mock.requests))

    def test_cache_behavior_erase_and_extension_payload(self):
        for cache in (True, False):
            with self.subTest(cache=cache):
                mock = MockLlama(cache)
                client = LlamaClient("http://mock", opener=mock)
                messages = [Message("system", "fixed system"), Message("user", "first")]
                self.assertTrue(client.health())
                self.assertEqual(client.props()["total_slots"], 1)
                self.assertEqual(client.token_count("one two"), 2)
                first = client.complete(messages, seed=42, max_tokens=7, fixed=True)
                second = client.complete(messages + [Message("user", "second")],
                                         seed=42, max_tokens=7, fixed=True)
                self.assertEqual(first.timings["cache_n"], 0)
                self.assertEqual(second.timings["cache_n"] > 0, cache)
                self.assertEqual(second.timings["predicted_n"], 7)
                self.assertEqual(mock.requests[-1]["chat_template_kwargs"], {"enable_thinking": False})
                self.assertNotIn("cache_prompt", mock.requests[-1])
                client.erase()
                self.assertEqual(client.complete(messages, seed=42, max_tokens=7, fixed=True).timings["cache_n"], 0)

    def test_missing_timings_warn_and_remain_null(self):
        class MissingTimingMock(MockLlama):
            def handle(self, *args):
                response = super().handle(*args)
                del response["timings"]["cache_n"]
                return response

        client = LlamaClient("http://mock", opener=MissingTimingMock(True))
        with self.assertWarnsRegex(UserWarning, "cache_n"):
            response = client.complete([Message("user", "hello")], seed=42, max_tokens=4, fixed=False)
        self.assertIsNone(response.timings["cache_n"])

    def test_seeded_schedule_and_cache_flags(self):
        schedule = make_schedule(["a", "b"], ["full", "batch"], [10, 20], [True, False],
                                 {"energy": 5, "quality": 1}, 42)
        self.assertEqual(len(schedule), 5)
        self.assertEqual(len(schedule[0]), 32)
        self.assertTrue(all(len(block) == 16 for block in schedule[1:]))
        other = make_schedule(["a", "b"], ["full", "batch"], [10, 20], [True, False],
                              {"energy": 5, "quality": 1}, 42)
        self.assertEqual(schedule, other)
        config = ServerConfig("llama-server", "model.gguf", "", 12359, 18403, ("--no-mmproj",),
                              (), ("--no-cache-prompt",))
        verified = {"model_path": "/model.gguf"}
        self.assertEqual(config.command(False, verified, False),
                         config.command(True, verified, False) + ["--no-cache-prompt"])

    def collect(self, output, carbon, *, blocks=None, enabled=True):
        """Measured (not dry-run) collection with mock server and meters; returns (runs, server starts)."""
        from contextlib import contextmanager
        from unittest.mock import patch
        from experiments.harness import runner

        starts = []

        @contextmanager
        def server(config, cache, verified, *, dry_run):
            starts.append(cache)
            yield LlamaClient("http://mock", opener=MockLlama(cache)), {"cache_enabled": cache}

        class Tracker(CodeCarbonRun):
            def __init__(self, country, interval, *, dry_run=False):
                super().__init__(country, interval, dry_run=True)
                self.total = None if dry_run else carbon

        conversation = Conversation("demo", "System", (Turn("alpha", "one"), Turn("beta", "two")))
        blocks = blocks or [[Condition("full", True, 2, "energy", "demo", 1)]]
        shared = {"dry_run": False, "seed": 42, "invocation_id": "a" * 32}
        settings = Settings(cooldown_seconds=0, idle_seconds=0.01, codecarbon_enabled=enabled)
        with patch.multiple(runner, running_server=server, CodeCarbonRun=Tracker,
                            PowermetricsMeter=lambda *_: FakeMeter(100), environment_power=lambda: {}):
            return list(runner.collect_runs(blocks, {"demo": conversation}, {"demo": "h"}, None, {}, settings,
                                            shared, Path(output))), starts

    def test_stable_charge_is_accepted_and_charging_is_not(self):
        from experiments.harness.runner import check_power_state

        state = "Now drawing from '{}'\n -InternalBattery-0 (id=1)\t{} present: true"
        for percent, text in ((80, "80%; AC attached; not charging"), (100, "100%; charged; 0:00 remaining")):
            check_power_state(state.format("AC Power", text), percent)
        for source, text in (("AC Power", "100%; charging; 0:10 remaining"), ("AC Power", "99%; charged; 0:00 remaining"),
                             ("AC Power", "100%; finishing charge; 0:00 remaining"),
                             ("Battery Power", "100%; discharging; 9:00 remaining")):
            with self.assertRaises(ValueError):
                check_power_state(state.format(source, text), 100)

    def test_replay_without_codecarbon_reading_fails(self):
        with TemporaryDirectory() as directory:
            raw = Path(directory) / "rq1"
            with self.assertRaisesRegex(RuntimeError, "CodeCarbon"):
                self.collect(raw, None)
            self.assertEqual(list(raw.glob("*.json")), [])  # kept apart from the valid runs
            self.assertEqual(len(list((Path(directory) / "rq1_incomplete").glob("*.json"))), 1)
            self.assertEqual(len(self.collect(raw, {"energy_j": 3.0})[0]), 1)

    def test_disabled_codecarbon_is_not_an_error_in_the_shared_runner(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(len(self.collect(Path(directory) / "x", None, enabled=False)[0]), 1)

    def test_every_block_starts_with_a_fresh_server(self):
        blocks = [[Condition("full", cache, 2, "energy", "demo", rep) for cache in order]
                  for rep, order in ((1, (False, True)), (2, (True, False)))]
        with TemporaryDirectory() as directory:
            _, starts = self.collect(Path(directory) / "x", {"energy_j": 3.0}, blocks=blocks)
        self.assertEqual(starts, [False, True, True, False])

    def test_real_server_enables_slot_erase(self):
        config = ServerConfig("llama-server", "model.gguf", "", 12359, 18403, (), (), ("--no-cache-prompt",))
        self.assertIn("--slot-save-path", config.command(True, {"model_path": "/model.gguf"}, False))
