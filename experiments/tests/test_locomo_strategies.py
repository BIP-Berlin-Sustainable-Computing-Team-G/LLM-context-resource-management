"""Strategies of the LoCoMo re-run: chunked window and periodic summary."""

import unittest

from experiments.harness.context_strategies import (
    ChunkedWindowStrategy, Message, PeriodicSummaryStrategy, STRATEGIES,
)


def history(turns):
    messages = []
    for turn in range(1, turns + 1):
        messages += [Message("user", f"u{turn}"), Message("assistant", f"a{turn}")]
    return messages


def kept_turns(request):
    return [int(m.content[1:]) for m in request[1:-1] if m.role == "user"]


class ChunkedWindowTest(unittest.TestCase):
    def setUp(self):
        self.window = ChunkedWindowStrategy(k_turns=10, step=5)

    def test_keeps_everything_up_to_k_plus_step(self):
        for n in (1, 10, 15):
            self.assertEqual(kept_turns(self.window.format_request("s", history(n), "q")), list(range(1, n + 1)))

    def test_drops_the_oldest_step_at_once(self):
        self.assertEqual(kept_turns(self.window.format_request("s", history(16), "q")), list(range(6, 17)))
        self.assertEqual(kept_turns(self.window.format_request("s", history(20), "q")), list(range(6, 21)))
        self.assertEqual(kept_turns(self.window.format_request("s", history(21), "q")), list(range(11, 22)))

    def test_window_size_stays_between_k_plus_one_and_k_plus_step(self):
        for n in range(16, 60):
            self.assertIn(len(kept_turns(self.window.format_request("s", history(n), "q"))), range(11, 16))

    def test_prefix_is_stable_between_drops(self):
        first = [self.window.format_request("s", history(n), "q")[1] for n in range(16, 21)]
        self.assertEqual(len(set(first)), 1)

    def test_rejects_invalid_sizes(self):
        with self.assertRaises(ValueError):
            ChunkedWindowStrategy(k_turns=0)
        with self.assertRaises(ValueError):
            ChunkedWindowStrategy(step=0)


class PeriodicSummaryTest(unittest.TestCase):
    def setUp(self):
        self.summary = PeriodicSummaryStrategy(every=10, names=("Caroline", "Melanie"))

    def test_no_summary_before_the_first_block(self):
        for n in range(0, 10):
            self.assertIsNone(self.summary.summary_request(history(n), "instr"))
        self.assertEqual(kept_turns(self.summary.format_request("s", history(9), "q")), list(range(1, 10)))

    def test_first_summary_covers_turns_one_to_ten(self):
        request = self.summary.summary_request(history(10), "instr")
        self.assertEqual(request.through_turn, 10)
        self.assertEqual(request.messages[0], Message("system", "instr"))
        content = request.messages[1].content
        self.assertIn("Caroline: u1", content)
        self.assertIn("Melanie: a10", content)
        self.assertIn("(none)", content)

    def test_keeps_new_turns_verbatim_after_the_memory(self):
        self.summary.apply_summary(self.summary.summary_request(history(10), "instr"), "MEM1")
        request = self.summary.format_request("s", history(15), "q")
        self.assertEqual(request[0].role, "system")
        self.assertIn("MEM1", request[0].content)
        self.assertEqual(kept_turns(request), list(range(11, 16)))
        self.assertIsNone(self.summary.summary_request(history(19), "instr"))

    def test_second_summary_rewrites_memory_with_only_new_turns(self):
        self.summary.apply_summary(self.summary.summary_request(history(10), "instr"), "MEM1")
        request = self.summary.summary_request(history(20), "instr")
        self.assertEqual(request.through_turn, 20)
        content = request.messages[1].content
        self.assertLess(content.index("MEM1"), content.index("Caroline: u11"))
        self.assertNotIn("Caroline: u10\n", content)
        self.assertIn("authoritative", content)

    def test_memory_prefix_is_stable_between_summaries(self):
        self.summary.apply_summary(self.summary.summary_request(history(10), "instr"), "MEM1")
        prefixes = {self.summary.format_request("s", history(n), "q")[0] for n in range(11, 20)}
        self.assertEqual(len(prefixes), 1)

    def test_registered(self):
        self.assertIs(STRATEGIES["chunked_window"], ChunkedWindowStrategy)
        self.assertIs(STRATEGIES["periodic_summary"], PeriodicSummaryStrategy)


if __name__ == "__main__":
    unittest.main()


class BatchMemoryTest(unittest.TestCase):
    def setUp(self):
        from experiments.harness.context_strategies import BatchMemoryStrategy
        # Every message counts 10 tokens: one turn = 20 tokens.
        self.batch = BatchMemoryStrategy(k_recent_turns=5, token_budget=100, names=("A", "B"),
                                         count_tokens=lambda messages: 10 * len(messages))

    def test_waits_until_the_old_backlog_exceeds_the_budget(self):
        # 10 completed turns: backlog of 5 turns = 100 tokens, not above the budget.
        self.assertIsNone(self.batch.summary_request(history(10), "instr"))
        request = self.batch.summary_request(history(11), "instr")
        self.assertEqual(request.through_turn, 6)
        self.assertIn("A: u1", request.messages[1].content)
        self.assertIn("PREVIOUS MEMORY", request.messages[1].content)

    def test_keeps_unsummarised_turns_verbatim(self):
        self.batch.apply_summary(self.batch.summary_request(history(11), "instr"), "MEM")
        request = self.batch.format_request("s", history(14), "q")
        self.assertIn("MEM", request[0].content)
        self.assertEqual(kept_turns(request), list(range(7, 15)))
        self.assertIsNone(self.batch.summary_request(history(16), "instr"))
        self.assertEqual(self.batch.summary_request(history(17), "instr").through_turn, 12)


class RollingMemoryTest(unittest.TestCase):
    def setUp(self):
        from experiments.harness.context_strategies import RollingMemoryStrategy
        self.rolling = RollingMemoryStrategy(names=("A", "B"))

    def test_rewrites_after_every_turn_and_keeps_the_latest(self):
        self.assertIsNone(self.rolling.summary_request(history(0), "instr"))
        for n in range(1, 6):
            request = self.rolling.summary_request(history(n), "instr")
            self.assertEqual(request.through_turn, n)
            self.assertIn(f"A: u{n}", request.messages[1].content)
            self.assertNotIn(f"A: u{n - 1}\n", request.messages[1].content)
            self.rolling.apply_summary(request, f"MEM{n}")
            self.assertEqual(kept_turns(self.rolling.format_request("s", history(n), "q")), [n])


class RegistryTest(unittest.TestCase):
    def test_new_names(self):
        from experiments.harness.context_strategies import BatchMemoryStrategy, RollingMemoryStrategy, SlidingWindowStrategy
        self.assertIs(STRATEGIES["sliding_window"], SlidingWindowStrategy)
        self.assertIs(STRATEGIES["batch_summary"], BatchMemoryStrategy)
        self.assertIs(STRATEGIES["rolling_summary"], RollingMemoryStrategy)
