"""RQ1 collection: full history on one long-reply conversation, two rounds with and without the cache.

    data      generate and freeze the conversation (real model, no sudo)
    collect   the four measured replays (powermetrics + CodeCarbon: needs sudo, AC power, stable charge)
"""

import json
import sys
import subprocess
import argparse
from pathlib import Path
from statistics import median
from contextlib import nullcontext

from experiments.harness.records import experiment_git_dirty, write_json
from experiments.harness.runner import Settings, check_power_state, environment_power, load_config, run_block
from experiments.scripted.pilot.run import inference_checks
from experiments.scripted.generate import generate
from experiments.rq2_strategies.first_version.run import mac_run_lock, sudo_session

DATA = Path("data/workloads/rq1_cache")
SEED = 42
SYSTEM = ("Answer in at least 250 words, with a detailed explanation and an example.")

CONFIG = Path("experiments/rq1_energy_growth/config.toml")
EXPERIMENT = "rq1_cache_repeats"  # the first two replays, without CodeCarbon, are in data/raw/rq1_cache

STATS_DIR = Path("data/workloads/rq1_cache/stats")

def generate_drafts(conversations, output=None, seed=SEED, system=SYSTEM):
    """Generates user turns based on the workload implementation."""

    output = output or DATA
    paths = []
    for draft in generate(seed, system):
        if draft["id"] not in conversations:
            continue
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


def workload_failures(name, turns, limits):
    """Why the conversation is too short for RQ1; empty if it is long enough."""
    failures = []
    last_prompt = turns[-1]["prompt_tokens"]
    median_reply = median(turn["reply_tokens"] for turn in turns)
    print(f"{name}: last prompt {last_prompt} tokens, median reply {median_reply} tokens")
    if last_prompt < limits["min_prompt_tokens"]:
        failures.append(f"{name}: last prompt {last_prompt} < {limits['min_prompt_tokens']}")
    if median_reply < limits["min_median_reply_tokens"]:
        failures.append(f"{name}: median reply {median_reply} < {limits['min_median_reply_tokens']}")
    return failures


def check_data(cfg):
    """Raises unless every configured conversation is frozen and long enough."""
    failures = []
    for name in cfg["experiment"]["conversations"]:
        stats = STATS_DIR / f"{name}.stats.json"
        if not stats.is_file() or not (DATA / f"{name}.frozen.json").is_file():
            raise ValueError(f"Conversation {name} is missing. Run the data step first.")
        failures += workload_failures(name, json.loads(stats.read_text(encoding="utf-8")), cfg["workload"])
    if failures:
        raise ValueError("Workload does NOT meet the RQ1 thresholds: " + "; ".join(failures)
                         + ". Adjust SYSTEM, delete the data and stats files, and generate again.")
    print("Workload accepted for RQ1")


def check_cache(invocation, settings, raw):
    """Cache on reuses at least 90% of the previous prompt, cache off reuses nothing."""
    for path in sorted(Path(raw).glob(f"{invocation}-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        cache = run["metadata"]["condition"]["cache"]
        checks = inference_checks(run["records"], settings, {"minimum_prefix_fraction": 0.9}, cache)
        for passed, detail in checks.values():
            print(f"{'PASS' if passed else 'FAIL'} | cache {'on' if cache else 'off'} | {detail}")
        if not all(passed for passed, _ in checks.values()):
            raise RuntimeError(f"Cache or answer-length check failed: {path}")


def rq1_pipeline(dry_run=False, battery_percent=100, resume=None):
    """Runs the experiment and collects measurements."""

    cfg, _ = load_config(CONFIG)
    power_policy = None
    if not dry_run:
        if not cfg["measurement"]["codecarbon_enabled"]:
            raise ValueError("CodeCarbon must be enabled: every replay needs its reading")
        check_data(cfg)
        if experiment_git_dirty():
            raise RuntimeError("Commit the code and config before measuring (git tree is dirty)")
        power = environment_power()
        check_power_state(power["power_state"], battery_percent)
        power_policy = (battery_percent, power["power_mode"])

    with mac_run_lock(), (nullcontext() if dry_run else sudo_session()):
        invocation = run_block(CONFIG, EXPERIMENT, dry_run, power_policy=power_policy, resume=resume)
    if not dry_run:
        check_cache(invocation, Settings(**cfg["measurement"]), cfg["experiment"]["output_dir"])
    return invocation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["data", "collect"]) # data: generate workload; collect: measured runs
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--battery-percent", type=int, default=100)
    parser.add_argument("--resume")
    args = parser.parse_args()

    cfg, _ = load_config(CONFIG)
    try:
        if args.step == "data":
            generate_drafts(cfg["experiment"]["conversations"])
            freeze_drafts()
            check_data(cfg)
        else:
            invocation = rq1_pipeline(args.dry_run, args.battery_percent, args.resume)
            print(f"Collection finished. Invocation: {invocation}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
