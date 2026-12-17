"""Collect RQ2 runs or run the Mac pipeline from pilot to RQ2 and RQ4 figures."""

import argparse
from contextlib import contextmanager, nullcontext
try:
    import fcntl
except ImportError:  # Windows: file locking is only used on the macOS measurement host.
    fcntl = None
from pathlib import Path
import subprocess
from tempfile import mkdtemp
from threading import Event, Thread

from experiments.harness.energy import PowermetricsMeter, decode_powermetrics
from experiments.harness.records import write_json
from experiments.harness.runner import check_power_state, environment_power, load_config, run_block
from experiments.scripted.pilot.run import pilot
from experiments.rq2_strategies.first_version.generate import RESULTS, generate

CONFIG = Path("experiments/rq2_strategies/first_version/config.toml")
PILOT_CONFIG = Path("experiments/scripted/pilot/config.toml")
EXPERIMENT = "rq2_strategies"


@contextmanager
def mac_run_lock():
    if fcntl is None:
        yield
        return
    path = Path("scratch/rq2-rq4.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the active RQ2 or RQ4 collection on this Mac.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def check_pilot_config(pilot_config, main_config):
    for section in ("server", "measurement"):
        if pilot_config[section] != main_config[section]:
            raise ValueError(f"Pilot and RQ2 {section} settings must match")


@contextmanager
def sudo_session():
    sudo = "/usr/bin/sudo"
    subprocess.run([sudo, "-v"], check=True)
    stop = Event()

    def refresh():
        while not stop.wait(30):
            if subprocess.run([sudo, "-n", "-v"], timeout=10).returncode:
                return

    keeper = Thread(target=refresh, daemon=True)
    keeper.start()
    try:
        yield
    finally:
        stop.set()
        keeper.join()


def run_pipeline(*, config=CONFIG, pilot_config=PILOT_CONFIG, dry_run=False,
                 battery_percent=100, log_dir, resume=None):
    main_config, _ = load_config(config)
    check_pilot_config(load_config(pilot_config)[0], main_config)
    log_dir.mkdir(parents=True, exist_ok=True)
    power = environment_power()
    if not dry_run:
        check_power_state(power["power_state"], battery_percent)
    power_policy = None if dry_run else (battery_percent, power["power_mode"])

    with nullcontext() if dry_run else sudo_session():
        if not dry_run:
            settings = main_config["measurement"]
            meter = PowermetricsMeter(settings["interval_ms"], settings.get("powermetrics_extra_flags", ()))
            probe = subprocess.check_output([*meter.command, "-n", "12"], timeout=15)
            (log_dir / "powermetrics-probe.plist").write_bytes(probe)
            samples = decode_powermetrics(probe)
            if len(samples) != 12:
                raise RuntimeError(f"Expected 12 powermetrics samples, got {len(samples)}")
            print(f"powermetrics access confirmed, {len(samples)} samples parsed", flush=True)

        checks = pilot(pilot_config, dry_run, power_policy=power_policy)
        write_json(log_dir / "pilot.json", {
            "dry_run": dry_run, "expected_battery_percent": battery_percent,
            "power": power, "checks": checks,
        })
        for index, (passed, detail) in sorted(checks.items()):
            print(f"Pilot {index}: {'PASS' if passed else 'FAIL'} | {detail}", flush=True)
        if set(checks) != set(range(1, 6)) or not all(passed for passed, _ in checks.values()):
            raise RuntimeError(f"Pilot failed. See {log_dir / 'pilot.json'}")
        if not dry_run:
            check_power_state(environment_power()["power_state"], battery_percent)
        invocation = run_block(config, EXPERIMENT, dry_run, power_policy=power_policy, resume=resume)
    if dry_run:
        root = Path("scratch/dry-run")
        generate(root / EXPERIMENT, root / "figures", invocation, dry_run=True)
    else:
        generate(Path(main_config["experiment"]["output_dir"]), RESULTS, invocation)
    write_json(log_dir / "collection.json", {"invocation_id": invocation, "dry_run": dry_run})
    return invocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pipeline", action="store_true", help="Run the pilot, collection and figure generator")
    mode.add_argument("--quality-only", action="store_true", help="Run natural answers without energy sampling")
    parser.add_argument("--conversation", action="append", help="Select a conversation for a quality-only check")
    parser.add_argument("--turns", type=int, action="append", help="Select a length for a quality-only check")
    parser.add_argument("--resume", help="Continue a partial invocation with unchanged provenance")
    parser.add_argument("--pilot-config", type=Path, default=PILOT_CONFIG)
    parser.add_argument("--battery-percent", type=int, choices=range(1, 101), default=100, metavar="1–100")
    args = parser.parse_args()
    if not args.quality_only and (args.conversation or args.turns):
        parser.error("--conversation and --turns require --quality-only")
    with mac_run_lock():
        if args.pipeline:
            root = Path("scratch/dry-run" if args.dry_run else "data/raw/first_version/operations")
            root.mkdir(parents=True, exist_ok=True)
            log_dir = Path(mkdtemp(prefix="rq2-rq4-", dir=root))
            print(f"Pipeline status: {log_dir}", flush=True)
            try:
                run_pipeline(config=args.config, pilot_config=args.pilot_config, dry_run=args.dry_run,
                             battery_percent=args.battery_percent, log_dir=log_dir, resume=args.resume)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                write_json(log_dir / "failure.json", {"error": str(error)})
                parser.exit(1, f"{error}\n")
        else:
            run_block(args.config, EXPERIMENT, args.dry_run, quality_only=args.quality_only,
                      selected_conversations=args.conversation, selected_lengths=args.turns, resume=args.resume)


if __name__ == "__main__":
    main()
