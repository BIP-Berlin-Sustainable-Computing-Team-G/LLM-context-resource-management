"""Run the five day-1 protocol checks and print a pass/fail table."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean, median, stdev
from uuid import uuid4

from experiments.harness.analysis import cumulative_energy
from experiments.harness.energy import CodeCarbonRun, FakeMeter
from experiments.harness.records import environment, sha256
from experiments.harness.runner import (
    Condition, Settings, collect_runs, dry_conversation, load_config, make_schedule,
    output_path, replay, token_counts,
)
from experiments.harness.server import ServerConfig, running_server
from experiments.harness.workload import load_conversation
from experiments.workload.freeze import freeze_conversation

EXPERIMENT = "pilot"


def relative_spread(values):
    average = fmean(values)
    return stdev(values) / average if average > 0 and len(values) >= 2 else float("inf")


def meter_check(idle, active_watts, criteria):
    observed_ms = median(idle["sample_elapsed_s"]) * 1000
    expected_ms = criteria["expected_interval_ms"]
    idle_drift = abs(idle["first_half_watts"] - idle["second_half_watts"])
    drift_fraction = idle_drift / active_watts if active_watts > 0 else float("inf")
    passed = (abs(observed_ms - expected_ms) / expected_ms <= criteria["maximum_interval_error_fraction"]
              and drift_fraction <= criteria["maximum_idle_drift_fraction"])
    return passed, (
        f"{observed_ms:.2f} ms, idle {idle['raw_watts']:.3f} W, "
        f"idle sample CV {relative_spread(idle['power_samples_w']):.3f}, "
        f"idle drift / adjusted active power = {drift_fraction:.3f}"
    )


def inference_checks(turns, settings, criteria, cache):
    checks = {}
    if cache:
        fractions = []
        for previous, current in zip(turns, turns[1:]):
            old, new = previous["timings"], current["timings"]
            if None in (old["prompt_n"], old["cache_n"], new["cache_n"]):
                break
            previous_prompt = old["prompt_n"] + old["cache_n"]
            if previous_prompt <= 0:
                break
            fractions.append(new["cache_n"] / previous_prompt)
        if len(fractions) == len(turns) - 1 and fractions:
            checks[1] = (
                min(fractions) >= criteria["minimum_prefix_fraction"],
                f"minimum cache_n / previous prompt = {min(fractions):.3f}, "
                f"median = {median(fractions):.3f}, first-turn cache_n = {turns[0]['timings']['cache_n']}",
            )
            if turns[0]["timings"]["cache_n"] != 0:
                checks[1] = (False, checks[1][1])
        else:
            checks[1] = (False, "Missing cache timing or insufficient turns")
    else:
        counts = [row["timings"]["cache_n"] for row in turns]
        checks[2] = (all(count == 0 for count in counts), f"cache_n across turns = {counts}")
    expected = settings.max_tokens
    bad = [r["turn"] for r in turns if (
        r["timings"]["predicted_n"] != expected or r["reasoning"] or "<think>" in r["text"]
    )]
    checks[4] = (not bad, f"fixed length = {expected}; failing turns = {bad}")
    return checks


def pilot(config_path, dry_run, *, power_policy=None):
    config, config_hash = load_config(config_path)
    server = ServerConfig.from_dict(config["server"])
    settings = Settings(**config["measurement"])
    run, criteria = config["experiment"], config["pilot"]
    cache_flags = run["cache"]
    if run["strategies"] != ["full"] or len(run["turns"]) != 1 or set(cache_flags) != {True, False}:
        raise ValueError("Pilot requires one full-history length and both cache settings")
    length, repetitions, seed = run["turns"][0], run["repetitions"]["energy"], run["seed"]
    if length < 2 or repetitions < 2:
        raise ValueError("Pilot requires multiple turns and repetitions")
    verified = None if dry_run else server.verify()
    destination = output_path(EXPERIMENT, run["output_dir"], dry_run)
    source = sorted(Path(run["workload_dir"]).glob("*.draft.json"))[0]
    if dry_run:
        conversation = dry_conversation(source)
    else:
        draft = load_conversation(source, require_frozen=False)
        with running_server(server, False, verified) as (client, _):
            conversation, _ = freeze_conversation(
                client, replace(draft, turns=draft.turns[:length]), seed=seed,
                max_tokens=settings.quality_max_tokens,
            )

    schedule = make_schedule([conversation.id], ["full"], [length], cache_flags, {"energy": repetitions}, seed)
    run_id = uuid4().hex
    shared = {
        **environment(), "invocation_id": run_id, "schema_version": 1, "experiment": EXPERIMENT,
        "workload_sha256": sha256(source), "config_path": str(config_path), "config_sha256": config_hash,
        "config": config, "seed": seed, "sampling_interval_ms": settings.interval_ms, "dry_run": dry_run,
        "pilot_reference_history": [asdict(turn) for turn in conversation.turns[:length]],
    }
    checks = {}
    check_four = []
    for cache in cache_flags:
        with running_server(server, cache, verified, dry_run=dry_run) as (client, _):
            condition = Condition("full", cache, length, "energy", conversation.id, 0)
            data = replay(client, FakeMeter(settings.interval_ms), CodeCarbonRun("DEU", 15, dry_run=True),
                          conversation, condition, settings, seed, {})
            inference = inference_checks(data["records"], settings, criteria, cache)
            check_four.append(inference.pop(4))
            checks.update(inference)
            # Verify the summary-bearing prefix and the summary request with
            # the real template before starting measured collections.
            summary_settings = replace(settings, batch_token_budget=1)
            for strategy in ("batch", "rolling"):
                if strategy == "batch" and length < 7:
                    continue
                data = replay(
                    client, FakeMeter(settings.interval_ms), CodeCarbonRun("DEU", 15, dry_run=True),
                    conversation, replace(condition, strategy=strategy), summary_settings, seed,
                    token_counts(client, [conversation]) if strategy == "batch" else {},
                )
                answers = [row for row in data["records"] if row["kind"] == "turn"]
                check_four.append(inference_checks(answers, settings, criteria, cache)[4])
                summaries = [row for row in data["records"] if row["kind"] == "summary"]
                check_four.append(
                    (bool(summaries) and all(not r["reasoning"] and "<think>" not in r["text"] for r in summaries),
                     f"{strategy} summary requests = {len(summaries)}, cache={cache}")
                )
    checks[4] = (all(flag for flag, _ in check_four), " | ".join(detail for _, detail in check_four))

    totals = {True: [], False: []}
    idle_checks = []
    runs = collect_runs(schedule, {conversation.id: conversation}, {conversation.id: sha256(source)},
                        server, verified, settings, shared, destination, power_policy=power_policy)
    try:
        with closing(runs):
            for result in runs:
                meta = result["metadata"]
                adjusted_j = cumulative_energy(result)[-1]
                totals[meta["cache_enabled"]].append(adjusted_j)
                if not dry_run:
                    active_seconds = sum(row["wall_s"] for row in result["records"])
                    idle_checks.append(meter_check(meta["idle"], adjusted_j / active_seconds, criteria))
    except (OSError, ValueError, RuntimeError) as error:
        checks[3] = (False, str(error))
        checks[5] = (False, "Incomplete measured pilot repetitions")
    else:
        if dry_run:
            checks[3] = (True, "Simulated meter and tracker path")
            checks[5] = (True, f"Simulated schedule collected {repetitions} repetitions per arm")
        else:
            checks[3] = (all(passed for passed, _ in idle_checks), " | ".join(
                detail for _, detail in idle_checks
            ) + ("; CodeCarbon selected Apple powermetrics" if settings.codecarbon_enabled else
                 "; primary powermetrics sampler only"))
            cv = {cache: relative_spread(values) for cache, values in totals.items()}
            checks[5] = (
                all(value <= criteria["maximum_energy_cv"] for value in cv.values()),
                f"adjusted energy CV on={cv[True]:.3f}, off={cv[False]:.3f}; "
                f"{repetitions} runs per arm; review the final repetition count",
            )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        checks = pilot(args.config, args.dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        checks = {index: (False, f"Pilot did not complete: {error}") for index in range(1, 6)}
    print(("SIMULATED " if args.dry_run else "") + "Pilot check | Status | Observation")
    for index, label in enumerate(("Prefix reuse", "Cache disabled", "Meters and idle",
                                   "Thinking and length", "Run variance"), 1):
        passed, detail = checks[index]
        print(f"{index}. {label} | {'PASS' if passed else 'FAIL'} | {detail}")
    raise SystemExit(0 if all(passed for passed, _ in checks.values()) else 1)


if __name__ == "__main__":
    main()
