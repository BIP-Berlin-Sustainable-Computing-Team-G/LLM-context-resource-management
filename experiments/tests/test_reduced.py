import unittest

from experiments.rq2_strategies.first_version import run


class ReducedTests(unittest.TestCase):
    def test_exactly_the_three_missing_energy_arms_are_scheduled(self):
        from experiments.rq2_strategies.first_version import reduced

        measured = {("full", False), ("window", False), ("window", True),
                    ("batch", False), ("rolling", False)}
        actual = reduced.missing_arms(measured)
        self.assertEqual(set(actual), {("full", True), ("batch", True), ("rolling", True)})
        self.assertEqual(len(actual), 3)

    def test_compact_collection_requires_original_measured_arms(self):
        from experiments.rq2_strategies.first_version import reduced

        with self.assertRaisesRegex(ValueError, "original.*energy"):
            reduced.require_base_arms({("full", False)})

    def test_power_checks_still_reject_active_charging(self):
        with self.assertRaises(ValueError):
            run.check_power_state("Now drawing from 'AC Power'\n 80%; charging; 1:15 remaining", 80)
