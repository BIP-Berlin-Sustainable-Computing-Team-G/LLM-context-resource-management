"""Measure raw SoC energy over request windows and a secondary run total."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import math
import plistlib
import subprocess
import tempfile
import time
from typing import ContextManager, Protocol


@dataclass(frozen=True)
class PowerSample:
    start: float
    end: float
    watts: float


def parse_powermetrics(data):
    """Read NUL-delimited interval-average plist samples in chronological order."""
    timestamps, durations, powers = [], [], []
    for document in data.split(b"\0"):
        if not document.strip():
            continue
        item = plistlib.loads(document, aware_datetime=True)
        stamp = item["timestamp"]
        timestamps.append(stamp.timestamp() if isinstance(stamp, datetime) else float(stamp))
        duration = item["elapsed_ns"] / 1e9
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid powermetrics elapsed_ns")
        durations.append(duration)
        processor = item["processor"]
        gpu = processor.get("gpu_power")
        if gpu is None:
            # On some macOS builds the GPU sampler gives millijoules per interval.
            gpu = item["gpu"]["gpu_energy"] / duration
        watts = (processor["cpu_power"] + gpu + processor["ane_power"]) / 1000
        if not math.isfinite(watts) or min(processor["cpu_power"], gpu, processor["ane_power"]) < 0:
            raise ValueError("Invalid powermetrics rail power")
        powers.append(watts)
    if not timestamps:
        raise ValueError("powermetrics returned no samples")
    if not all(map(math.isfinite, timestamps)) or timestamps != sorted(timestamps):
        raise ValueError("Invalid or nonmonotonic powermetrics timestamps")
    if all(stamp.is_integer() for stamp in timestamps):
        # Plist date values may be quantized to seconds. Use the elapsed
        # intervals and intersect the possible first-sample timestamps.
        offsets = [0.0]
        for elapsed in durations[1:]:
            offsets.append(offsets[-1] + elapsed)
        lower = max(stamp - offset for stamp, offset in zip(timestamps, offsets))
        upper = min(stamp + 1 - offset for stamp, offset in zip(timestamps, offsets))
        if lower > upper:
            raise ValueError("powermetrics timestamps disagree with elapsed_ns")
        timestamps = [(lower + upper) / 2 + offset for offset in offsets]
    return [
        PowerSample(end - duration, end, watts)
        for end, duration, watts in zip(timestamps, durations, powers)
    ]


def decode_powermetrics(data):
    try:
        return parse_powermetrics(data)
    except (KeyError, TypeError, ValueError, plistlib.InvalidFileException) as error:
        raise ValueError(f"Verify the powermetrics plist schema in the pilot: {error}") from error


def integrate(samples, start, end):
    """Integrate the overlap of the request and each average-power interval."""
    if end <= start:
        raise ValueError("Energy window must have positive duration")
    cursor = start
    joules = 0.0
    # Allow small timestamp quantization/jitter at adjacent sample boundaries.
    tolerance = 0.001
    for sample in samples:
        if sample.end <= cursor or sample.start >= end:
            continue
        if sample.start - cursor > tolerance:
            break
        right = min(end, sample.end)
        joules += sample.watts * (right - cursor)
        cursor = right
        if cursor == end:
            return joules
    raise ValueError(f"powermetrics samples do not cover [{start}, {end}]")


class EnergyMeter(Protocol):
    interval_ms: int
    samples: list[PowerSample]

    def capture(self) -> ContextManager: ...
    def energy(self, start: float, end: float) -> float | None: ...


class Unmetered:
    """Keep energy null for real inference performed without a power sampler."""

    def __init__(self, interval_ms=None):
        self.interval_ms = interval_ms
        self.samples = []

    @contextmanager
    def capture(self):
        yield

    def energy(self, start, end):
        return None


class PowermetricsMeter:
    def __init__(self, interval_ms, extra_flags=()):
        self.interval_ms = interval_ms
        self.command = [
            "/usr/bin/sudo", "-n", "--", "/usr/bin/powermetrics",
            "-i", str(interval_ms), "-s", "cpu_power,gpu_power,ane_power",
            "-f", "plist", "-b", "0", *extra_flags,
        ]
        self.samples = []

    @contextmanager
    def capture(self):
        padding = max(1.1, 2 * self.interval_ms / 1000)
        self.samples = []
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                self.command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
            )
            try:
                time.sleep(padding)
                if process.poll() is not None:
                    errors.seek(0)
                    raise RuntimeError(f"powermetrics failed: {errors.read().decode(errors='replace')}")
                yield
                time.sleep(padding)
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise RuntimeError("powermetrics did not stop in time")
            if process.returncode not in (0, -15, 143):
                errors.seek(0)
                raise RuntimeError(f"powermetrics failed: {errors.read().decode(errors='replace')}")
            output.seek(0)
            self.samples = decode_powermetrics(output.read())

    def energy(self, start, end):
        return integrate(self.samples, start, end)


class FakeMeter:
    def __init__(self, interval_ms):
        self.interval_ms = interval_ms
        self.samples = []

    @contextmanager
    def capture(self):
        yield

    def energy(self, start, end):
        return 5.0 * (end - start)


def capture_codecarbon_text(path, count, interval_ms):
    # The 3.2.8 Apple parser reads text lines, but its command requests CSV.
    with open(path, "wb") as output:
        subprocess.run([
            "/usr/bin/sudo", "-n", "--", "/usr/bin/powermetrics", "-s", "cpu_power,gpu_power",
            "-n", str(count), "-i", str(interval_ms), "-f", "text",
        ], check=True, stdin=subprocess.DEVNULL, stdout=output, timeout=10 + 2 * count * interval_ms / 1000)


class CodeCarbonRun:
    def __init__(self, country, interval_seconds, *, dry_run=False):
        self.total = None
        self.country = country
        self.interval_seconds = interval_seconds
        self.dry_run = dry_run

    @contextmanager
    def capture(self):
        if self.dry_run:
            yield
            return
        from codecarbon import OfflineEmissionsTracker
        from codecarbon.core.powermetrics import ApplePowermetrics
        from codecarbon.external.hardware import AppleSiliconChip

        class TextPowermetrics(ApplePowermetrics):
            def _log_values(self):
                capture_codecarbon_text(self._log_file_path, self._n_points, self._interval)

        with tempfile.TemporaryDirectory() as directory:
            tracker = OfflineEmissionsTracker(
                country_iso_code=self.country, tracking_mode="machine",
                measure_power_secs=self.interval_seconds, output_dir=directory,
                save_to_file=False, save_to_api=False, save_to_logger=False,
                save_to_prometheus=False, save_to_logfire=False, log_level="warning",
                force_mode_cpu_load=False,
            )
            # CodeCarbon may silently fall back to a constant TDP estimate.
            chips = [item for item in getattr(tracker, "_hardware", []) if isinstance(item, AppleSiliconChip)]
            if {chip.chip_part for chip in chips} != {"CPU", "GPU"}:
                raise RuntimeError("CodeCarbon did not select its Apple Silicon powermetrics backend")
            for chip in chips:
                chip._interface = TextPowermetrics(directory, log_file_name=f"{chip.chip_part}.txt")
            tracker.start()
            try:
                yield
            finally:
                tracker.stop()
            data = getattr(tracker, "final_emissions_data", None)
            if data is None or not all(
                math.isfinite(value) and value > 0
                for value in (data.energy_consumed, data.cpu_energy, data.gpu_energy)
            ):
                raise RuntimeError("CodeCarbon returned no valid total or CPU/GPU energy")
            self.total = {
                "energy_kwh": data.energy_consumed,
                "energy_j": data.energy_consumed * 3_600_000,
                "cpu_energy_kwh": data.cpu_energy,
                "gpu_energy_kwh": data.gpu_energy,
                "ram_energy_kwh": data.ram_energy,
                "emissions_kg": data.emissions,
                "backend": "AppleSiliconChip",
            }


def codecarbon_mismatches(total):
    """A measured replay needs a CodeCarbon reading (notes/data-collection.md, "Repeated measurements")."""
    energy = (total or {}).get("energy_j")
    if energy is None or not math.isfinite(energy) or energy <= 0:
        return [f"No CodeCarbon reading: {total}"]
    return []


def idle_baseline(meter: EnergyMeter, seconds, *, dry_run=False):
    with meter.capture():
        start = time.time()
        if not dry_run:
            time.sleep(seconds)
        end = start + seconds if dry_run else time.time()
    raw_watts = meter.energy(start, end) / (end - start)
    midpoint = (start + end) / 2
    power_samples = [
        sample.watts for sample in meter.samples if sample.end > start and sample.start < end
    ]
    return {
        "raw_watts": raw_watts,
        "duration_s": end - start,
        "first_half_watts": meter.energy(start, midpoint) / (midpoint - start),
        "second_half_watts": meter.energy(midpoint, end) / (end - midpoint),
        "power_samples_w": power_samples,
        "sample_elapsed_s": [sample.end - sample.start for sample in meter.samples],
    }
