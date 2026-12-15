"""Implementation for reseach question 1"""

import json
import sys
import subprocess
import argparse
from pathlib import Path
from statistics import median
from contextlib import nullcontext

from experiments.harness.records import write_json
from experiments.harness.runner import check_power_state, environment_power, run_block, load_config
from experiments.scripted.pilot.run import pilot
from experiments.scripted.generate import generate
from experiments.rq2_strategies.first_version.run import sudo_session

DATA = Path("data/workloads/rq1_cache")
SEED = 42
SYSTEM = ("Answer in at least 250 words, with a detailed explanation and an example.")

CONFIG = Path("experiments/rq1_energy_growth/first_version/utils/config.toml")
PILOT_CONFIG = Path("experiments/rq1_energy_growth/first_version/utils/pilot.toml")
EXPERIMENT = "rq1_cache"

STATS_DIR = Path("data/workloads/rq1_cache/stats")

def generate_drafts(output=DATA, seed=SEED, system=SYSTEM):
    """Generates user turns based on the workload implementation."""

    paths = []
    for draft in generate(seed, system):
        path = output / f"{draft['id']}.draft.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != draft:
                raise ValueError(f"{path} exists with different content.")
            print(f"Reusing {path}")
        else:
            write_json(path, draft)
            print(f"Wrote {path}")
        paths.append(path)
    return paths

def freeze_drafts(config=CONFIG):
    """Generates assistant answers based on the workload implementation."""
    subprocess.run(
        [sys.executable, "-m", "experiments.scripted.freeze", "--config", str(config),
         "--stats-dir", str(STATS_DIR)],
        check=True,
    )

def generate_data(cfg, stats_dir=STATS_DIR, conversations=DATA):
    """Generates longer conversations of around 17k tokens with 40 turns based on the workload implementation."""

    min_prompt = cfg["workload"]["min_prompt_tokens"]
    min_reply = cfg["workload"]["min_median_reply_tokens"]

    generate_drafts()
    freeze_drafts()

    frozen = sorted(conversations.glob("*.frozen.json"))
    stats_files = sorted(stats_dir.glob("*.stats.json"))
    expected = {path.name.replace(".frozen.json", ".stats.json") for path in frozen}
    if expected != {path.name for path in stats_files}:
        raise ValueError(f"Stats files in {stats_dir} do not match the frozen files in {conversations}")

    failures = []
    for path in stats_files:
        turns = json.loads(path.read_text(encoding="utf-8"))
        name = path.name.removesuffix(".stats.json")
        last_prompt = turns[-1]["prompt_tokens"]
        median_reply = median(turn["reply_tokens"] for turn in turns)
        print(f"{name}: last prompt {last_prompt} tokens, median reply {median_reply} tokens")

        # check if generated conversations history is long enough for thresholds 
        if last_prompt < min_prompt:
            failures.append(f"{name}: last prompt {last_prompt} < {min_prompt}")
        if median_reply < min_reply:
            failures.append(f"{name}: median reply {median_reply} < {min_reply}")

    for failure in failures:
        print(f"WARNING: {failure}")
    print("Workload accepted for RQ1" if not failures else "Workload does NOT meet the RQ1 thresholds")
    return not failures, failures

def rq1_pipeline(dry_run=False, battery_percent=100, resume=None):
    """Runs the experiment and collects measurements."""

    power_policy = None
    if not dry_run:
        power = environment_power()
        check_power_state(power["power_state"], battery_percent)
        power_policy = (battery_percent, power["power_mode"])

    with (nullcontext() if dry_run else sudo_session()):
        checks = pilot(PILOT_CONFIG, dry_run, power_policy=power_policy)
        for index, (passed, detail) in sorted(checks.items()):
            print(f"Pilot {index}: {'PASS' if passed else 'FAIL'} | {detail}", flush=True)
        if not all(passed for passed, _ in checks.values()):
            raise RuntimeError("Pilot failed, not collecting RQ1 runs.")
        
        return run_block(CONFIG, EXPERIMENT, dry_run, power_policy=power_policy, resume=resume)
    

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["data", "collect"]) # data: generate workload; collect: measured runs
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--battery-percent", type=int, default=100)
    parser.add_argument("--resume")
    args = parser.parse_args()

    cfg, _ = load_config(CONFIG)

    if args.step == "data":
        accepted, _ = generate_data(cfg)
        if not accepted:
            print("Adjust SYSTEM, delete the data and stats files, and generate again.")
        return

    if args.step == "collect":
        invocation = rq1_pipeline(args.dry_run, args.battery_percent, args.resume)
        print(f"Collection finished. Invocation: {invocation}")


if __name__ == "__main__":
    main()

