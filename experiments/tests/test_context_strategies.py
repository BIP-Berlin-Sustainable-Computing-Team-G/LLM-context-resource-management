"""Unit tests for Context Management Strategies (RQ2).

Run via: python3 -m unittest experiments/harness/test_context_strategies.py
"""

import unittest
from experiments.harness.context_strategies import (
    Message,
    FullHistoryStrategy,
    SlidingWindowStrategy,
    BatchSummaryStrategy,
    RollingSummaryStrategy,
)


def make_turn(turn_idx: int):
    return [
        Message(role="user", content=f"User question {turn_idx}"),
        Message(role="assistant", content=f"Assistant reply {turn_idx}"),
    ]


class TestContextStrategies(unittest.TestCase):
    def setUp(self):
        self.sys = "You are a helpful assistant."
        self.query = "What is the capital of France?"

    def test_full_history(self):
        strategy = FullHistoryStrategy()
        history = []
        for t in range(1, 10):
            history.extend(make_turn(t))

        req = strategy.format_request(self.sys, history, self.query)
        self.assertEqual(req[0].role, "system")
        self.assertEqual(req[0].content, self.sys)
        # 1 sys + 18 history messages (9 turns) + 1 current user query = 20 messages
        self.assertEqual(len(req), 20)
        self.assertEqual(req[1].content, "User question 1")
        self.assertEqual(req[-1].content, self.query)

    def test_sliding_window(self):
        strategy = SlidingWindowStrategy(k_turns=5)
        history = []
        for t in range(1, 11):  # 10 turns
            history.extend(make_turn(t))

        req = strategy.format_request(self.sys, history, self.query)
        # 1 sys + 10 msgs (last 5 turns: turns 6, 7, 8, 9, 10) + 1 query = 12 messages
        self.assertEqual(len(req), 12)
        self.assertEqual(req[1].content, "User question 6")
        self.assertEqual(req[-2].content, "Assistant reply 10")
        self.assertEqual(req[-1].content, self.query)

    def test_sliding_window_short_history(self):
        strategy = SlidingWindowStrategy(k_turns=5)
        history = []
        for t in range(1, 4):  # only 3 turns
            history.extend(make_turn(t))

        req = strategy.format_request(self.sys, history, self.query)
        # 1 sys + 6 msgs (3 turns) + 1 query = 8 messages
        self.assertEqual(len(req), 8)
        self.assertEqual(req[1].content, "User question 1")

    def test_sliding_window_at_boundary(self):
        history = sum((make_turn(i) for i in range(1, 6)), [])
        self.assertEqual(
            SlidingWindowStrategy(5).format_request(self.sys, history, self.query)[1:-1],
            history,
        )

    def test_batch_budget_and_stable_prefix(self):
        import json

        strategy = BatchSummaryStrategy(k_recent_turns=3, token_budget=8)
        history = sum((make_turn(i) for i in range(1, 5)), [])
        self.assertIsNone(strategy.summary_request(history, "Summarize"))
        history += make_turn(5)
        pending = strategy.summary_request(history, "Summarize")
        self.assertEqual(pending.through_turn, 2)
        self.assertIn("User question 1", pending.messages[-1].content)
        strategy.apply_summary(pending, "Condensed two turns")
        first = strategy.format_request(self.sys, history, self.query)
        history += make_turn(6)
        self.assertIsNone(strategy.summary_request(history, "Summarize"))
        second = strategy.format_request(self.sys, history, self.query)
        self.assertEqual(
            json.dumps([m.to_dict() for m in first[:1]]).encode(),
            json.dumps([m.to_dict() for m in second[:1]]).encode(),
        )
        self.assertEqual([m.role for m in second].count("system"), 1)
        self.assertIn("Condensed two turns", second[0].content)
        self.assertEqual(second[1:-1], history[4:])
        history += make_turn(7)
        self.assertEqual(strategy.summary_request(history, "Summarize").through_turn, 4)

    def test_explicit_rolling_summary(self):
        strategy = RollingSummaryStrategy()
        history = []
        self.assertIsNone(strategy.summary_request(history, "Summarize"))
        for t in range(1, 4):
            history += make_turn(t)
            pending = strategy.summary_request(history, "Summarize")
            self.assertEqual(pending.through_turn, t)
            self.assertEqual(pending.messages[0], Message("system", "Summarize"))
            if t > 1:
                self.assertIn(f"Summary {t-1}", pending.messages[-1].content)
            strategy.apply_summary(pending, f"Summary {t}")
            self.assertIsNone(strategy.summary_request(history, "Summarize"))
        req = strategy.format_request(self.sys, history, self.query)
        self.assertIn("Summary 3", req[0].content)
        self.assertEqual(req[1:-1], make_turn(3))
