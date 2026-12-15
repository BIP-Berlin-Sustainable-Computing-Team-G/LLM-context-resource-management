"""LoCoMo role-play workload: exchanges, probe selection, grading."""

import unittest

from experiments.pipeline.build_workload import (
    PROBES, build, classify, exchanges, f1, recall, select_conversation,
)


def utterance(speaker, session, n, text=None, **extra):
    return {"speaker": speaker, "dia_id": f"D{session}:{n}", "text": text or f"{speaker} {session}.{n}", **extra}


def sample(sample_id="conv-x", sessions=6, per_session=20, qa=()):
    conversation = {"speaker_a": "Ann", "speaker_b": "Bob"}
    for s in range(1, sessions + 1):
        conversation[f"session_{s}_date_time"] = f"day {s}"
        conversation[f"session_{s}"] = [
            utterance("Ann" if n % 2 else "Bob", s, n) for n in range(1, per_session + 1)
        ]
    return {"sample_id": sample_id, "conversation": conversation, "qa": list(qa)}


class ExchangesTest(unittest.TestCase):
    def test_pairs_user_and_assistant_lines_with_session_dates(self):
        pairs = exchanges(sample(sessions=2, per_session=4))
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[0].user, "[New session: day 1]\nAnn 1.1")
        self.assertEqual(pairs[0].assistant, "Bob 1.2")
        self.assertEqual(pairs[2].user, "[New session: day 2]\nAnn 2.1")
        self.assertEqual(pairs[0].dia_ids, ("D1:1", "D1:2"))

    def test_session_starting_with_the_assistant_moves_the_date_to_the_user(self):
        data = sample(sessions=2, per_session=4)
        conv = data["conversation"]
        conv["session_1"] = conv["session_1"][:3]  # ends with Ann
        conv["session_2"] = [utterance("Bob", 2, 1), utterance("Ann", 2, 2), utterance("Bob", 2, 3)]
        pairs = exchanges(data)
        self.assertEqual(pairs[1].user, "Ann 1.3\n[New session: day 2]")
        self.assertEqual(pairs[1].assistant, "Bob 2.1")
        self.assertEqual(pairs[2].user, "Ann 2.2")

    def test_consecutive_assistant_sessions_get_a_date_only_user_turn(self):
        data = sample(sessions=2, per_session=2)  # each session ends with Bob
        conv = data["conversation"]
        conv["session_2"] = [utterance("Bob", 2, 1), utterance("Ann", 2, 2)]
        pairs = exchanges(data)
        self.assertEqual(pairs[1].user, "[New session: day 2]")
        self.assertEqual(pairs[1].assistant, "Bob 2.1")

    def test_photos_become_captions(self):
        data = sample(sessions=1, per_session=2)
        data["conversation"]["session_1"][0].update(img_url=["x"], blip_caption="a dog on a beach")
        self.assertEqual(exchanges(data)[0].user, "[New session: day 1]\nAnn 1.1 [shares a photo: a dog on a beach]")

    def test_user_is_whoever_speaks_first(self):
        data = sample(sessions=1, per_session=4)
        data["conversation"]["session_1"] = data["conversation"]["session_1"][1:] + [utterance("Ann", 1, 9)]
        self.assertTrue(exchanges(data)[0].user.endswith("Bob 1.2"))


class GradingTest(unittest.TestCase):
    def test_f1(self):
        self.assertEqual(f1("7 May 2023", "7 May 2023"), 1.0)
        self.assertAlmostEqual(f1("On the 7th of May", "7 May 2023"), 2 / 7)  # P = 1/4, R = 1/3
        self.assertEqual(f1("The adoption agencies.", "adoption agencies"), 1.0)
        self.assertEqual(f1("", "x"), 0.0)
        self.assertEqual(f1("2022", 2022), 1.0)

    def test_recall_ignores_extra_words(self):
        self.assertEqual(recall("John is a shooting guard for the Minnesota Wolves.", "shooting guard"), 1.0)
        self.assertEqual(recall("guard", "shooting guard"), 0.5)
        self.assertEqual(recall("", "x"), 0.0)

    def test_recall_ignores_function_words(self):
        self.assertEqual(recall("I don't have any information in our conversation.", "in 2010"), 0.0)
        self.assertEqual(recall("1993", "in 1993"), 1.0)
        self.assertEqual(recall("in", "in"), 1.0)  # gold with only function words falls back to all tokens

    def test_classify(self):
        self.assertEqual([classify(b) for b in (1, 4, 5, 11, 12, 15, 16, 40)],
                         ["recent", "recent", "middle", "middle", None, None, "early", "early"])

    def test_matching_beats_greedy(self):
        from experiments.pipeline.build_workload import max_matching
        # Greedy gives question 0 to slot A and leaves slot B empty.
        self.assertEqual(max_matching({"A": [0, 1], "B": [0]}), {"A": 1, "B": 0})


def probe_qa():
    # Exchange k (1-based) holds D<s>:<2k-1>, D<s>:<2k> with 10 exchanges per session.
    def dia(k):
        return f"D{(k - 1) // 10 + 1}:{2 * ((k - 1) % 10) + 1}"
    return [{"question": f"q{k}", "answer": f"a{k}", "evidence": [dia(k)], "category": 4} for k in range(1, 41)]


class BuildTest(unittest.TestCase):
    def test_build_places_ten_probes_with_their_distance_class(self):
        workload = build(sample(qa=probe_qa()))
        turns = workload["turns"]
        self.assertEqual(len(turns), 50)
        probes = [(i, t) for i, t in enumerate(turns, 1) if t["expected"] is not None]
        self.assertEqual([i for i, _ in probes], [turn for turn, _ in PROBES])
        for (index, turn), (_, position) in zip(probes, PROBES):
            self.assertEqual(turn["position"], position)
            self.assertEqual(classify(index - max(turn["evidence_turns"])), position)
            self.assertEqual(classify(index - min(turn["evidence_turns"])), position)
            self.assertTrue(turn["user"].startswith("[Memory check] "))
            self.assertTrue(turn["user"].endswith(" Answer with only the fact."))
            self.assertEqual(turn["assistant"], turn["expected"])
        self.assertEqual(len({t["question_index"] for _, t in probes}), 10)
        self.assertEqual(workload["names"], ["Ann", "Bob"])
        self.assertIn("You are Bob", workload["system"])

    def test_excluded_categories_are_not_used(self):
        qa = [{**q, "category": 5} for q in probe_qa()]
        with self.assertRaises(ValueError):
            build(sample(qa=qa))

    def test_selects_conversation_that_fills_most_slots(self):
        weak = sample("weak", qa=probe_qa()[:5])
        strong = sample("strong", qa=probe_qa())
        self.assertEqual(select_conversation([weak, strong])["sample_id"], "strong")


if __name__ == "__main__":
    unittest.main()


class LongBuildTest(unittest.TestCase):
    def test_long_layout_has_100_turns_and_20_probes(self):
        from experiments.pipeline.build_workload import PROBES_LONG, layout
        plan = layout(PROBES_LONG)
        self.assertEqual(len(plan), 100)
        self.assertEqual(sum(kind == "probe" for kind, _ in plan.values()), 20)
        self.assertEqual(plan[100][0], "probe")

    def test_long_build_and_exclusion(self):
        from experiments.pipeline.build_workload import PROBES_LONG
        qa = [{"question": f"q{k}", "answer": f"a{k}", "evidence": [f"D{(k - 1) // 10 + 1}:{2 * ((k - 1) % 10) + 1}"],
               "category": 4} for k in range(1, 81)]
        long = sample("long", sessions=9, qa=qa)
        workload = build(long, PROBES_LONG)
        self.assertEqual(len(workload["turns"]), 100)
        self.assertEqual(sum(t["expected"] is not None for t in workload["turns"]), 20)
        other = sample("other", sessions=9, qa=qa)
        self.assertEqual(select_conversation([long, other], PROBES_LONG, exclude=("long",))["sample_id"], "other")


class MissingSlotTest(unittest.TestCase):
    def test_unfilled_slot_becomes_dialogue_and_length_stays(self):
        from experiments.pipeline.build_workload import PROBES_LONG
        qa = [{"question": f"q{k}", "answer": f"a{k}", "evidence": [f"D{(k - 1) // 10 + 1}:{2 * ((k - 1) % 10) + 1}"],
               "category": 4} for k in range(1, 81)]
        del qa[1:5]  # exchanges 2-5 are the only ones 1-4 turns before the first probe (turn 6)
        data = sample("x", sessions=9, qa=qa)
        with self.assertRaises(ValueError):
            build(data, PROBES_LONG)
        workload = build(data, PROBES_LONG, allow_missing=True)
        self.assertEqual(len(workload["turns"]), 100)
        probes = [t for t in workload["turns"] if t["expected"] is not None]
        self.assertEqual(len(probes), len(workload["probes"]))
        self.assertLess(len(probes), 20)
        for turn, (index, position) in zip(probes, workload["probes"]):
            self.assertEqual(turn["position"], position)
