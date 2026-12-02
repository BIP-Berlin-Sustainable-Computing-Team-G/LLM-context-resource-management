from pathlib import Path
import unittest

from experiments.harness.energy import FakeMeter, idle_baseline, integrate, parse_powermetrics

FIXTURE = Path(__file__).parent / "fixtures/powermetrics.plist"


class EnergyTests(unittest.TestCase):
    def test_plist_and_partial_overlap(self):
        first = FIXTURE.read_bytes()
        second = first.replace(b"100.1", b"100.25").replace(b"100000000", b"150000000")
        second = second.replace(b"2000", b"3000").replace(
            b"<key>gpu_power</key><integer>1000</integer>", b""
        ).replace(b"</dict></dict>", b"</dict><key>gpu</key><dict>"
                  b"<key>gpu_energy</key><real>300</real></dict></dict>")
        samples = parse_powermetrics(first + b"\0" + second + b"\0")
        self.assertAlmostEqual(samples[0].start, 100)
        self.assertEqual(samples[0].watts, 3)
        self.assertEqual(samples[1].watts, 5)
        self.assertAlmostEqual(integrate(samples, 100.05, 100.20), 0.65)
        with self.assertRaisesRegex(ValueError, "cover"):
            integrate(samples, 99.9, 100.20)

    def test_missing_rail_is_not_zero(self):
        with self.assertRaisesRegex(KeyError, "ane_power"):
            parse_powermetrics(FIXTURE.read_bytes().replace(b"ane_power", b"unknown"))

    def test_second_resolution_timestamp_keeps_cadence(self):
        first = FIXTURE.read_bytes().replace(b"<real>100.1</real>", b"<date>1970-01-01T00:01:40Z</date>")
        second = first.replace(b"01:40Z", b"01:41Z")
        samples = parse_powermetrics(first + b"\0" + second)
        self.assertAlmostEqual(samples[1].end - samples[0].end, 0.1)
        self.assertAlmostEqual(integrate(samples, samples[0].start, samples[1].end), 0.6)

    def test_fake_meter(self):
        self.assertEqual(FakeMeter(100).energy(10, 11), 5)

    def test_idle_uses_equal_duration_halves(self):
        baseline = idle_baseline(FakeMeter(100), 10, dry_run=True)
        self.assertEqual(baseline["first_half_watts"], 5)
        self.assertEqual(baseline["second_half_watts"], 5)

    def test_codecarbon_reads_supported_text_format(self):
        import tempfile
        from unittest.mock import patch
        from experiments.harness.energy import capture_codecarbon_text

        def sample(argv, *, stdout, **kwargs):
            self.assertEqual(argv[argv.index("-f") + 1], "text")
            self.assertIn("cpu_power,gpu_power", argv)
            self.assertNotIn("", argv)
            stdout.write(b"CPU Power: 2000 mW\nGPU Power: 300 mW\n")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "power.txt"
            with patch("subprocess.run", side_effect=sample):
                capture_codecarbon_text(path, 10, 100)
            self.assertIn("GPU Power: 300 mW", path.read_text())
