"""Aggregation for the LoCoMo re-run."""

import unittest

from experiments.pipeline.dataset import (DISTURBED, arm_row, idle_unstable, load_replays, mean_range, per_turn,
                                          replay_groups, undisturbed)
from experiments.rq2_strategies.analyze import summary_rows
from experiments.rq4_summary_breakeven.analyze import breakeven, sustained_payback, t_star


def record(turn, kind="turn", energy=10.0, seconds=1.0, **extra):
    return {"turn": turn, "kind": kind, "energy_j": energy, "started_unix_s": 0.0, "ended_unix_s": seconds,
            "wall_s": seconds, "timings": {"prompt_n": 5, "cache_n": 1, "predicted_n": 3},
            "correct": None, "f1": None, "position": None, "ignore_eos": True, **extra}


def run(records, turns=3, idle=2.0):
    return {"metadata": {"turns": turns, "idle": {"raw_watts": idle}}, "records": records, "codecarbon": None}


class AnalyzeTest(unittest.TestCase):
    def test_summary_energy_counts_towards_its_turn_and_idle_is_subtracted(self):
        data = run([record(1), record(2, "summary", 20.0, hit_cap=False), record(2), record(3)])
        self.assertEqual(per_turn(data), [8.0, 26.0, 8.0])

    def test_arm_row(self):
        data = run([record(1), record(2, "summary", 20.0, hit_cap=True),
                    record(2, correct=True, f1=0.5, position="early", ignore_eos=False),
                    record(3, correct=False, f1=0.0, position="recent", ignore_eos=False)])
        row = arm_row("periodic_summary", True, data)
        self.assertEqual(row["energy_j"], 42.0)
        self.assertEqual(row["summary_energy_j"], 18.0)
        self.assertEqual((row["summaries"], row["summaries_at_cap"]), (1, 1))
        self.assertEqual((row["correct"], row["correct_early"], row["correct_recent"]), (1, "1/1", "0/1"))
        self.assertEqual(row["mean_f1"], 0.25)

    def test_energy_per_correct_is_undefined_without_correct_answers(self):
        data = run([record(1, correct=False, f1=0.0, position="early")], turns=1)
        self.assertIsNone(arm_row("rolling_summary", False, data)["energy_per_correct_j"])

    def test_payback_needs_to_exceed_noise_and_last(self):
        reference = [100, 200, 300, 400]
        self.assertIsNone(sustained_payback([99, 198, 297, 396], reference, 0.05))
        self.assertEqual(sustained_payback([99, 180, 270, 360], reference, 0.05), 2)
        self.assertIsNone(sustained_payback([90, 180, 270, 399], reference, 0.05))

    def test_t_star(self):
        self.assertEqual(t_star(110, 31, 30), 110)
        self.assertIsNone(t_star(110, 30, 31))


class ReplaysTest(unittest.TestCase):
    """Two replays give both values, the mean and the range; strategies are compared within a round."""

    def workload(self):
        def replay(energy):
            probe = record(13, energy=energy, correct=True, f1=1.0, position="early", ignore_eos=False)
            return "p", run([record(11, energy=energy), record(12, "summary", 2.0, hit_cap=False),
                             record(12, energy=energy), probe], turns=13, idle=0.0)
        return {("full", True): [replay(10.0), replay(20.0)], ("full", False): [replay(50.0), replay(60.0)],
                ("batch_summary", True): [replay(12.0), replay(18.0)]}

    def test_mean_range(self):
        self.assertEqual(mean_range([4.0, 2.0]), {"mean": 3.0, "min": 2.0, "max": 4.0, "range_pct": 200 / 3})
        self.assertEqual(mean_range([2.0]), {"mean": 2.0, "min": 2.0, "max": 2.0, "range_pct": 0.0})

    def test_groups_pair_the_arms_of_one_round(self):
        groups = replay_groups(self.workload())
        self.assertEqual([number for number, _ in groups], [1, 2])
        self.assertEqual(per_turn(groups[1][1]["full", True][1])[10], 20.0)

    def test_summary_compares_with_full_history_of_the_same_round(self):
        rows = {(r["strategy"], r["cache"]): r for r in summary_rows(replay_groups(self.workload()))}
        row = rows["batch_summary", True]
        self.assertEqual(row["replays"], 2)
        self.assertEqual((row["energy_j_1"], row["energy_j_2"], row["energy_j_mean"]), (38.0, 56.0, 47.0))
        self.assertAlmostEqual(row["vs_full_pct_1"], 100 * (38 / 32 - 1))
        self.assertAlmostEqual(row["vs_full_pct_2"], 100 * (56 / 62 - 1))
        self.assertIs(row["same_sign"], False)
        self.assertNotIn("sd", " ".join(row))

    def test_unstable_idle_power_is_flagged_and_the_raw_energy_shown(self):
        workload = self.workload()
        workload["full", True][1][1]["metadata"]["idle"] = {
            "raw_watts": 9.0, "first_half_watts": 7.0, "second_half_watts": 11.0}
        row = summary_rows(replay_groups(workload))[0]
        self.assertEqual((row["idle_flag_1"], row["idle_flag_2"], row["idle_watts_2"]), (False, True, 9.0))
        self.assertEqual((row["raw_energy_j_2"], row["energy_j_2"]), (62.0, 62.0 - 4 * 9.0))
        halves = {"raw_watts": 1.0, "first_half_watts": 1.25, "second_half_watts": 0.75}
        self.assertFalse(idle_unstable({"metadata": {"idle": halves}}))

    def test_disturbed_replay_is_shown_but_not_averaged(self):
        workload = self.workload()
        workload["batch_summary", True].append(("p", run([record(13, energy=1.0, correct=True, f1=1.0, position="early")],
                                                         turns=13, idle=0.0)))
        workload["full", True].append(workload["full", True][0])
        workload["full", False].append(workload["full", False][0])
        workload["batch_summary", True][2][1]["metadata"]["disturbed"] = True
        row = next(r for r in summary_rows(replay_groups(workload)) if r["strategy"] == "batch_summary")
        self.assertEqual((row["energy_j_3"], row["disturbed_3"], row["disturbed_1"]), (1.0, True, False))
        self.assertEqual((row["energy_j_mean"], row["energy_j_min"], row["energy_j_max"]), (47.0, 38.0, 56.0))
        self.assertEqual([r["metadata"].get("disturbed", False) for _, r in undisturbed(workload["batch_summary", True])],
                         [False, False])

    def test_the_disturbed_replay_is_the_documented_one(self):
        self.assertEqual(DISTURBED, {("locomo-conv-48", "rolling_summary", False, 3)})
        marked = {(w, *arm, run["metadata"]["replay"]) for w, arms in load_replays().items()
                  for arm, replays in arms.items() for _, run in replays if run["metadata"]["disturbed"]}
        self.assertEqual(marked, DISTURBED)

    def test_breakeven_is_computed_per_round(self):
        _, group = replay_groups(self.workload())[1]
        rows, curves = breakeven(group)
        self.assertEqual(curves["batch_summary", True][-1], 56.0)
        self.assertAlmostEqual(rows[0]["final_delta_j"], 56.0 - 62.0)


if __name__ == "__main__":
    unittest.main()
