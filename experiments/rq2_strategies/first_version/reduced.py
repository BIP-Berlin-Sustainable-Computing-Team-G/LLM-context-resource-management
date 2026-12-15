"""Reproduce the reduced RQ2/RQ4 design or collect only its missing energy cells."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import subprocess
from uuid import uuid4

from experiments.harness.analysis import cumulative_energy, write_csv
from experiments.harness.records import environment, sha256
from experiments.harness.runner import (
    Condition, Settings, collect_runs, environment_power, load_config, validate_power_measurement,
)
from experiments.harness.server import ServerConfig
from experiments.harness.workload import load_frozen_set
from experiments.rq2_strategies.first_version import analyze as rq2
from experiments.rq2_strategies.first_version.run import CONFIG, mac_run_lock, sudo_session
from experiments.rq4_summary_breakeven.first_version import analyze as rq4

ENERGY_ID = "7b406851854d4102b9cf2012f938606e"
QUALITY_ID = "dadcc5c3187e4da4857e17dcfd68642f"
SUPPLEMENT = "rq2_reduced_energy"
WORKLOAD = "text"
TURNS = 40
ARMS = tuple(product(("full", "window", "batch", "rolling"), (False, True)))
BASE_ENERGY = {("full", False), ("window", False), ("window", True),
               ("batch", False), ("rolling", False)}
SHORT_RQ4 = {("full", True), ("batch", False), ("batch", True), ("rolling", False), ("rolling", True)}


def missing_arms(measured):
    return [arm for arm in ARMS if arm not in measured]


def require_base_arms(measured):
    if set(measured) != BASE_ENERGY:
        raise ValueError("The reduced scope requires the five original text/40 energy runs")


def select(raw, source, invocation, workload, turns, mode):
    selected = {}
    for path in sorted((raw / source).glob(f"{invocation or '*'}-*.json")):
        run = json.loads(path.read_bytes())
        meta = run["metadata"]
        condition = meta["condition"]
        if (condition["conversation"], condition["turns"], condition["mode"]) != (workload, turns, mode):
            continue
        arm = condition["strategy"], condition["cache"]
        if (arm in selected or arm not in ARMS or meta["experiment"] != source or meta["dry_run"] is not False
                or meta["schema_version"] != 1 or meta["measurement_mismatches"]
                or (invocation and meta["invocation_id"] != invocation)
                or (source == SUPPLEMENT and meta["parent_invocation"] != ENERGY_ID)
                or (mode == "energy" and not run["power_samples"])):
            raise ValueError(f"Unexpected or duplicate reduced run: {path}")
        selected[arm] = path, run
    return selected


def verify_provenance(cells, reference, *, measured):
    for path, run in cells.values():
        meta = run["metadata"]
        fields = ["model_sha256", "llama_version", "workload_sha256", "seed", "chip", "macos_build"]
        if measured:
            fields += ["power_mode", "expected_battery_percent"]
        if (any(meta[key] != reference[key] for key in fields)
                or any(meta["config"][key] != reference["config"][key] for key in ("server", "measurement"))):
            raise ValueError(f"Reduced run uses a different measurement or workload setup: {path}")


def inputs(raw):
    base = select(raw, rq2.EXPERIMENT, ENERGY_ID, WORKLOAD, TURNS, "energy")
    require_base_arms(base)
    supplemental = select(raw, SUPPLEMENT, None, WORKLOAD, TURNS, "energy")
    if base.keys() & supplemental.keys():
        raise ValueError("Supplemental results overlap the original energy runs")
    quality = select(raw, rq2.QUALITY_EXPERIMENT, QUALITY_ID, WORKLOAD, TURNS, "quality")
    if set(quality) != set(ARMS):
        raise ValueError("The reduced scope requires all eight text/40 quality runs")
    short = select(raw, rq2.EXPERIMENT, ENERGY_ID, "tokenization", 10, "energy")
    if set(short) != SHORT_RQ4:
        raise ValueError("The tokenization/10 RQ4 comparison requires its five complete arms")
    measured = {**base, **supplemental}
    reference = next(iter(base.values()))[1]["metadata"]
    verify_provenance(measured, reference, measured=True)
    verify_provenance(quality, reference, measured=False)
    verify_provenance(short, next(iter(short.values()))[1]["metadata"], measured=True)
    return measured, quality, short, reference


def capture(raw, arms, reference):
    config, config_hash = load_config(CONFIG)
    if any(config[key] != reference["config"][key] for key in ("server", "measurement")):
        raise ValueError("Restore the original server and measurement config before collecting the missing runs")
    env = environment()
    if any(env[key] != reference[key] for key in ("chip", "macos_build", "architecture")):
        raise ValueError("Capture the missing measurements on the original Mac and macOS build")
    policy = reference["expected_battery_percent"], reference["power_mode"]
    power = environment_power()
    violations = validate_power_measurement(power, power, *policy)
    if violations:
        raise RuntimeError(violations[0])

    server = ServerConfig.from_dict(config["server"])
    verified = server.verify()
    if any(verified[key] != reference[key] for key in ("model_sha256", "llama_version")):
        raise ValueError("Capture the missing measurements using the original server and model build")
    paths, conversations = load_frozen_set(Path(config["experiment"]["workload_dir"]), verified)
    workload_path, conversation = next((p, c) for p, c in zip(paths, conversations) if c.id == WORKLOAD)
    digest = sha256(workload_path)
    if digest != reference["workload_sha256"]:
        raise ValueError("Capture the missing measurements using the original frozen workload")
    seed = reference["seed"]
    conditions = [Condition(strategy, cache, TURNS, "energy", WORKLOAD, 1) for strategy, cache in arms]
    random.Random(seed).shuffle(conditions)
    invocation = uuid4().hex
    config = {**config, "experiment": {
        **config["experiment"], "strategies": list(dict.fromkeys(strategy for strategy, _ in arms)),
        "cache": list(dict.fromkeys(cache for _, cache in arms)), "turns": [TURNS],
        "conversations": [WORKLOAD], "repetitions": {"energy": 1}, "output_dir": str(raw / SUPPLEMENT),
    }}
    shared = {
        **env, "invocation_id": invocation, "parent_invocation": ENERGY_ID,
        "config_path": str(CONFIG), "config_sha256": config_hash, "config": config,
        "seed": seed, "sampling_interval_ms": config["measurement"]["interval_ms"],
        "experiment": SUPPLEMENT, "dry_run": False, "schema_version": 1, "workload_order": [WORKLOAD],
    }
    print(f"Collecting {len(conditions)} missing energy runs: {arms}", flush=True)
    with sudo_session():
        for _ in collect_runs(
            [conditions], {WORKLOAD: conversation}, {WORKLOAD: digest}, server, verified,
            Settings(**config["measurement"]), shared, raw / SUPPLEMENT, power_policy=policy,
        ):
            pass


def render(raw, output, measured, quality, short):
    energy_runs = [run for _, run in measured.values()]
    quality_runs = [run for _, run in quality.values()]
    write_csv(output / "energy_coverage.csv", [
        {"strategy": strategy, "cache": cache, "measured": (strategy, cache) in measured,
         "idle_adjusted_energy_j": cumulative_energy(measured[strategy, cache][1])[-1]
         if (strategy, cache) in measured else None}
        for strategy, cache in ARMS
    ], ("strategy", "cache", "measured", "idle_adjusted_energy_j"))
    rq2.render_quality(quality_runs, output / "rq2_text_40_quality")
    rq4.render([run for _, run in short.values()], output / "rq4_tokenization_10")
    if not missing_arms(measured):
        rq2.render(energy_runs + quality_runs, output / "rq2_text_40")
        rq4.render(energy_runs, output / "rq4_text_40")
    write_csv(output / "sources.csv", [
        {"raw_path": path.relative_to(raw), "sha256": sha256(path)}
        for path, _ in [*measured.values(), *quality.values(), *short.values()]
    ], ("raw_path", "sha256"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Collect only the remaining text/40 energy runs")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/first_version"))
    parser.add_argument("--output", type=Path, default=Path("experiments/rq2_strategies/first_version/results/reduced"))
    args = parser.parse_args()
    try:
        measured, quality, short, reference = inputs(args.raw_dir)
        if args.collect and missing_arms(measured):
            with mac_run_lock():
                measured, quality, short, reference = inputs(args.raw_dir)
                if missing_arms(measured):
                    capture(args.raw_dir, missing_arms(measured), reference)
                    measured, quality, short, reference = inputs(args.raw_dir)
        render(args.raw_dir, args.output, measured, quality, short)
        print(f"Energy coverage for {WORKLOAD}/{TURNS}: {len(measured)}/{len(ARMS)}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
