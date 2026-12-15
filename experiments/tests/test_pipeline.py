from pathlib import Path
import tempfile
import unittest

from experiments.harness.runner import load_config
from experiments.rq2_strategies.first_version import run


class PipelineTests(unittest.TestCase):
    def test_pilot_calibrates_cadence_and_checks_idle_drift_against_active_power(self):
        from experiments.scripted.pilot import run as pilot_run

        self.assertTrue(hasattr(pilot_run, "meter_check"))
        criteria = {"expected_interval_ms": 132, "maximum_interval_error_fraction": 0.30,
                    "maximum_idle_drift_fraction": 0.20}
        idle = {"sample_elapsed_s": [0.131, 0.132, 0.133], "raw_watts": 5,
                "power_samples_w": [1, 5, 9], "first_half_watts": 4, "second_half_watts": 6}
        ok, detail = pilot_run.meter_check(idle, 20, criteria)
        self.assertTrue(ok)
        self.assertIn("0.100", detail)
        self.assertFalse(pilot_run.meter_check({**idle, "second_half_watts": 9}, 20, criteria)[0])
        self.assertFalse(pilot_run.meter_check({**idle, "sample_elapsed_s": [0.19]}, 20, criteria)[0])

    def test_requires_exact_ac_charge_and_no_charging(self):
        self.assertTrue(hasattr(run, "check_power_state"))
        ac = "Now drawing from 'AC Power'\n -InternalBattery-0\t80%; AC attached; not charging present: true"
        run.check_power_state(ac, 80)
        with self.assertRaises(ValueError):
            run.check_power_state(ac, 100)
        with self.assertRaises(ValueError):
            run.check_power_state(ac.replace("AC Power", "Battery Power"), 80)
        with self.assertRaises(ValueError):
            run.check_power_state(ac.replace("not charging", "charging"), 80)
        run.check_power_state(ac.replace("80%", "100%").replace("not charging", "charged"), 100)

    def test_pilot_and_collection_must_use_same_measurement_settings(self):
        self.assertTrue(hasattr(run, "check_pilot_config"))
        pilot = load_config(Path("experiments/scripted/pilot/config.toml"))[0]
        main = load_config(Path("experiments/rq2_strategies/first_version/config.toml"))[0]
        run.check_pilot_config(pilot, main)
        main["measurement"]["interval_ms"] = 200
        with self.assertRaisesRegex(ValueError, "measurement"):
            run.check_pilot_config(pilot, main)

    def test_pipeline_records_pilot_failure_and_skips_collection(self):
        from unittest.mock import patch

        self.assertTrue(hasattr(run, "run_pipeline"))
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)
            with patch.object(run, "pilot", return_value={1: (False, "cache failed")}), \
                    patch.object(run, "run_block", side_effect=AssertionError("collection started")):
                with self.assertRaisesRegex(RuntimeError, "Pilot"):
                    run.run_pipeline(dry_run=True, log_dir=log)
            self.assertIn("cache failed", (log / "pilot.json").read_text())

    def test_power_transition_is_a_measurement_failure(self):
        from experiments.harness import runner

        self.assertTrue(hasattr(runner, "validate_power_measurement"))
        start = {"power_state": "Now drawing from 'AC Power'\n 80%; AC attached; not charging",
                 "power_mode": "AC Power: powermode 0"}
        end = {**start, "power_mode": "AC Power: powermode 1"}
        self.assertEqual(runner.validate_power_measurement(start, start, 80, start["power_mode"]), [])
        self.assertTrue(runner.validate_power_measurement(start, end, 80, start["power_mode"]))
        self.assertTrue(runner.validate_power_measurement(start, {**start, "power_state": "Battery Power"},
                                                         80, start["power_mode"]))
