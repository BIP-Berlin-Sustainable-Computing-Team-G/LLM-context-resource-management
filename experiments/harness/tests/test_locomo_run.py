"""LoCoMo replay against the in-memory mock server."""

import unittest

from experiments.harness.energy import CodeCarbonRun, FakeMeter
from experiments.harness.llama_client import LlamaClient
from experiments.harness.tests.mock_llama_server import MockLlama
from experiments.rq2_locomo.run import Settings, arm_order, load_workload, replay, token_counts, validate
from experiments.rq2_locomo.workload import PROBES, TOTAL_TURNS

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
        for path in ("experiments/workload/locomo/workload.json", "experiments/workload/locomo/workload-long.json"):
            data = load_workload(path)
            self.assertEqual(len(data["turns"]), {"workload.json": 50, "workload-long.json": 100}[path.split("/")[-1]])


if __name__ == "__main__":
    unittest.main()
