"""RQ2/RQ4 re-run on LoCoMo: one replay per arm, energy and quality in the same replay.

    --dry-run   mock server, fake meter (scratch/dry-run/rq2_locomo)
    --pilot     real server, no energy, no sudo: cache and slot checks
    --measure   real server, powermetrics + CodeCarbon (needs sudo, AC power)

Protocol: notes/implementation.md, "Re-run on LoCoMo (2026-12-14)".
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import time
import tomllib
from uuid import uuid4

from experiments.harness.context_strategies import (
    ChunkedWindowStrategy, FullHistoryStrategy, Message, PeriodicSummaryStrategy,
)
from experiments.harness.energy import (
    CodeCarbonRun, FakeMeter, PowermetricsMeter, Unmetered, decode_powermetrics, idle_baseline,
)
from experiments.harness.records import environment, sha256, timestamp, write_json
from experiments.harness.runner import check_power_state, environment_power, validate_power_measurement
from experiments.harness.server import ServerConfig, running_server
from experiments.rq2_locomo.workload import TOTAL_TURNS, f1, recall

CONFIG = Path("experiments/rq2_locomo/config.toml")
EXPERIMENT = "rq2_locomo"
CORRECT_RECALL = 0.5  # correct = at least half of the gold-answer tokens appear in the answer
# Reuse with cache on (turns 2-12), reuse in slot 0 right after a summary in slot 1 (turns 12-13),
# no reuse with cache off. Window drops are covered by unit tests.
PILOT = ((("full", True), 12), (("periodic_summary", True), 13), (("full", False), 3))
REUSE_SHARE = 0.9


@dataclass(frozen=True)
class Settings:
    probe_max_tokens: int
    summary_max_tokens: int
    summary_every: int
    window_k: int
    window_step: int
    summary_prompt: str
    cooldown_seconds: float
    idle_seconds: float
    interval_ms: int
    codecarbon_country: str
    codecarbon_interval_seconds: float
    warmup_turns: int


def make_strategy(name, settings, names):
    if name == "full":
        return FullHistoryStrategy()
    if name == "chunked_window":
        return ChunkedWindowStrategy(settings.window_k, settings.window_step)
    if name == "periodic_summary":
        return PeriodicSummaryStrategy(settings.summary_every, tuple(names))
    raise ValueError(f"Unknown strategy {name}")


def load_workload(path):
    workload = json.loads(Path(path).read_text(encoding="utf-8"))
    turns = workload["turns"]
    if len(turns) != TOTAL_TURNS or any(not t["user"].strip() or not t["assistant"].strip() for t in turns):
        raise ValueError(f"{path}: expected {TOTAL_TURNS} turns with frozen replies")
    if sum(t["expected"] is not None for t in turns) != 10:
        raise ValueError(f"{path}: expected 10 recall probes")
    return workload


def answer_tokens(client, workload):
    """Fixed decode length: median token length of the frozen dialogue replies."""
    lengths = [client.token_count(t["assistant"]) for t in workload["turns"] if t["expected"] is None]
    return int(round(median(lengths)))


def arm_order(strategies, seed):
    """Strategies in seeded order; cache alternates on every consecutive replay."""
    rng = random.Random(seed)
    order = list(strategies)
    rng.shuffle(order)
    first = rng.choice([True, False])
    return [(strategy, cache) for strategy in order for cache in (first, not first)]


def replay(client, meter, tracker, workload, strategy_name, settings, seed, n_answer, *, limit=TOTAL_TURNS):
    strategy = make_strategy(strategy_name, settings, workload["names"])
    records, history, previous = [], [], None

    def complete(messages, turn, *, kind, slot, cap, fixed, expected=None):
        start, clock = time.time(), time.monotonic()
        response = client.complete(messages, seed=seed, max_tokens=cap, fixed=fixed, slot=slot)
        duration, end = time.monotonic() - clock, time.time()
        if abs(duration - (end - start)) > 0.005:
            raise RuntimeError("Wall clock changed during a request")
        prompt = json.dumps([m.to_dict() for m in messages], ensure_ascii=False)
        score = None if expected is None else f1(response.text, expected)
        found = None if expected is None else recall(response.text, expected)
        records.append({
            "kind": kind, "turn": turn, "slot": slot, "strategy": strategy_name,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "messages": len(messages),
            "started_unix_s": start, "ended_unix_s": end, "wall_s": duration,
            "timings": response.timings, "text": response.text, "reasoning": response.reasoning,
            "finish_reason": response.finish_reason, "max_tokens": cap, "ignore_eos": fixed,
            "expected": expected, "f1": score, "recall": found,
            "correct": None if found is None else found >= CORRECT_RECALL,
        })
        return response.text

    client.erase(0)
    client.erase(1)
    with meter.capture(), tracker.capture():
        for index, turn in enumerate(workload["turns"][:limit], 1):
            request = strategy.summary_request(history, settings.summary_prompt)
            if request is not None:
                text = complete(request.messages, index, kind="summary", slot=1,
                                cap=settings.summary_max_tokens, fixed=False)
                records[-1].update(summarizes_through_turn=request.through_turn,
                                   hit_cap=records[-1]["finish_reason"] == "length")
                strategy.apply_summary(request, text)
            messages = strategy.format_request(workload["system"], history, turn["user"])
            probe = turn["expected"] is not None
            complete(messages, index, kind="turn", slot=0,
                     cap=settings.probe_max_tokens if probe else n_answer, fixed=not probe,
                     expected=turn["expected"])
            records[-1].update(position=turn["position"],
                               extends_previous=previous is not None and messages[:len(previous)] == previous)
            previous = messages
            history += [Message("user", turn["user"]), Message("assistant", turn["assistant"])]
    for record in records:
        record["energy_j"] = meter.energy(record["started_unix_s"], record["ended_unix_s"])
    return {"codecarbon": tracker.total, "records": records,
            "power_samples": [asdict(sample) for sample in meter.samples]}


def validate(records, cache):
    mismatches, seen_slots, previous_main = [], set(), None
    for record in records:
        timings, turn = record["timings"], record["turn"]
        cached = timings["cache_n"]
        if cached is None:
            mismatches.append(f"Missing cache_n at turn {turn}")
        elif cached and (not cache or record["slot"] not in seen_slots):
            mismatches.append(f"Unexpected cache_n={cached} at turn {turn}, slot {record['slot']}")
        seen_slots.add(record["slot"])
        if record["ignore_eos"] and timings["predicted_n"] != record["max_tokens"]:
            mismatches.append(f"Unexpected predicted_n={timings['predicted_n']} at turn {turn}")
        if record["reasoning"] or "<think>" in record["text"]:
            mismatches.append(f"Thinking output at turn {turn}")
        if record["kind"] == "turn":
            if cache and record["extends_previous"] and cached is not None and previous_main is not None:
                if cached < REUSE_SHARE * previous_main:
                    mismatches.append(f"Prefix reuse lost at turn {turn}: cache_n={cached} < "
                                      f"{REUSE_SHARE} x {previous_main}")
            previous_main = (timings["prompt_n"] or 0) + (cached or 0)
    return mismatches


def load_config(path):
    source = Path(path).read_bytes()
    return tomllib.loads(source.decode()), hashlib.sha256(source).hexdigest()


def sudo_probe(settings, log):
    meter = PowermetricsMeter(settings.interval_ms)
    samples = decode_powermetrics(subprocess.check_output([*meter.command, "-n", "12"], timeout=15))
    if len(samples) != 12:
        raise RuntimeError(f"Expected 12 powermetrics samples, got {len(samples)}")
    log(f"powermetrics: {len(samples)} samples parsed")
    tracker = CodeCarbonRun(settings.codecarbon_country, settings.codecarbon_interval_seconds)
    with tracker.capture():
        time.sleep(2.5 * settings.codecarbon_interval_seconds)
    log(f"CodeCarbon smoke test: {tracker.total['energy_j']:.1f} J at idle")


def run(mode, *, config_path=CONFIG, battery_percent=None, log=print):
    config, config_hash = load_config(config_path)
    settings = Settings(**config["measurement"])
    server = ServerConfig.from_dict(config["server"])
    experiment = config["experiment"]
    dry_run, metered = mode == "dry-run", mode in {"dry-run", "measure"}
    workload_path = Path(experiment["workload"])
    workload = load_workload(workload_path)
    seed = experiment["seed"]
    name = EXPERIMENT + ("_pilot" if mode == "pilot" else "")
    destination = Path("scratch/dry-run" if dry_run else "experiments/results/raw") / name
    verified = None if dry_run else server.verify()
    shared = {**environment(), "invocation_id": uuid4().hex, "mode": mode, "config_path": str(config_path),
              "config_sha256": config_hash, "config": config, "seed": seed,
              "workload_path": str(workload_path), "workload_sha256": sha256(workload_path),
              "workload_id": workload["id"], "experiment": name, "dry_run": dry_run, "schema_version": 2}
    if mode == "measure" and shared["git_dirty"]:
        raise RuntimeError("Commit the code and config before measuring (git tree is dirty)")
    if mode == "pilot":
        arms, limits = [arm for arm, _ in PILOT], [turns for _, turns in PILOT]
    else:
        arms = arm_order(experiment["strategies"], seed)
        limits = [TOTAL_TURNS] * len(arms)
    shared["arm_order"] = arms
    policy = None
    if mode == "measure":
        power = environment_power()
        check_power_state(power["power_state"], battery_percent)
        policy = battery_percent, power["power_mode"]
    meter = FakeMeter(settings.interval_ms) if dry_run else (
        PowermetricsMeter(settings.interval_ms) if metered else Unmetered(settings.interval_ms))
    log(f"Invocation {shared['invocation_id']} ({mode}): {len(arms)} replays of {workload['id']}")
    if mode == "measure":
        sudo_probe(settings, log)
    n_answer, failures = None, []
    for index, ((strategy, cache), limit) in enumerate(zip(arms, limits), 1):
        with running_server(server, cache, verified, dry_run=dry_run) as (client, server_meta):
            if server_meta["cache_enabled"] != cache:
                raise RuntimeError("Launched server cache configuration differs from the arm")
            if n_answer is None:
                n_answer = answer_tokens(client, workload)
                log(f"Fixed answer length: {n_answer} tokens")
            replay(client, FakeMeter(settings.interval_ms), CodeCarbonRun("DEU", 10, dry_run=True),
                   workload, "full", settings, seed, n_answer, limit=settings.warmup_turns)
            power_before = environment_power()
            if policy:
                violations = validate_power_measurement(power_before, power_before, *policy)
                if violations:
                    raise RuntimeError(violations[0])
            idle = None
            if metered:
                if not dry_run:
                    time.sleep(max(0, settings.cooldown_seconds - settings.idle_seconds))
                idle = idle_baseline(meter, settings.idle_seconds, dry_run=dry_run)
            tracker = CodeCarbonRun(settings.codecarbon_country, settings.codecarbon_interval_seconds,
                                    dry_run=mode != "measure")
            started = timestamp()
            result = replay(client, meter, tracker, workload, strategy, settings, seed, n_answer, limit=limit)
            power_after = environment_power()
            mismatches = validate(result["records"], cache)
            if policy:
                mismatches += validate_power_measurement(power_before, power_after, *policy)
            metadata = {**shared, **server_meta, "arm_index": index, "strategy": strategy, "cache": cache,
                        "turns": limit, "answer_tokens": n_answer, "started_at": started, "idle": idle,
                        "power_before": power_before, "power_after": power_after,
                        "expected_battery_percent": battery_percent,
                        "powermetrics_command": getattr(meter, "command", None),
                        "measurement_mismatches": mismatches}
            path = write_json(destination / f"{shared['invocation_id']}-{index:02d}.json",
                              {"metadata": metadata, **result})
            log(f"[{index}/{len(arms)}] {strategy} cache={'on' if cache else 'off'}: {summarize(result, mismatches)}"
                f" -> {path}")
            if mismatches:
                failures.append((strategy, cache, mismatches))
                if mode == "measure":
                    raise RuntimeError("Run failed its checks: " + "; ".join(mismatches[:5]))
    return shared["invocation_id"], failures


def summarize(result, mismatches):
    rows = result["records"]
    probes = [r for r in rows if r["correct"] is not None]
    summaries = [r for r in rows if r["kind"] == "summary"]
    energy = sum(r["energy_j"] or 0 for r in rows)
    return (f"{sum(r['correct'] for r in probes)}/{len(probes)} probes, {len(summaries)} summaries "
            f"({sum(r['hit_cap'] for r in summaries)} at cap), raw {energy:.0f} J, "
            f"{'OK' if not mismatches else f'{len(mismatches)} check failures'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_const", dest="mode", const="dry-run")
    mode.add_argument("--pilot", action="store_const", dest="mode", const="pilot")
    mode.add_argument("--measure", action="store_const", dest="mode", const="measure")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--battery-percent", type=int, choices=range(1, 101), metavar="1-100")
    args = parser.parse_args()
    if args.mode == "measure" and args.battery_percent is None:
        parser.error("--measure needs --battery-percent (the stable charge on AC, e.g. 80)")
    from experiments.rq2_strategies.run import mac_run_lock, sudo_session
    with mac_run_lock(), (sudo_session() if args.mode == "measure" else nullcontext()):
        try:
            invocation, failures = run(args.mode, config_path=args.config, battery_percent=args.battery_percent,
                                       log=lambda text: print(text, flush=True))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"{error}\n")
    print(f"Done: {invocation}" + (f", {len(failures)} arm(s) failed checks" if failures else ", all checks passed"))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
