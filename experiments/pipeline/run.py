"""RQ2/RQ4 on LoCoMo: one replay per arm and round, energy and quality in the same replay.

    --dry-run   mock server, fake meter (scratch/dry-run/locomo)
    --pilot     real server, no energy, no sudo: cache and slot checks
    --measure   real server, powermetrics + CodeCarbon (needs sudo, AC power); --round 2 or 3.
                A stopped round continues with the same command: only the missing arms are measured.

Protocol: notes/data-collection.md.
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
    BatchMemoryStrategy, ChunkedWindowStrategy, FullHistoryStrategy, Message, PeriodicSummaryStrategy,
    RollingMemoryStrategy, SlidingWindowStrategy,
)
from experiments.harness.energy import (
    CodeCarbonRun, FakeMeter, PowermetricsMeter, Unmetered, codecarbon_mismatches, decode_powermetrics, idle_baseline,
)
from experiments.harness.records import environment, sha256, timestamp, write_json
from experiments.harness.runner import check_power_state, environment_power, validate_power_measurement
from experiments.harness.server import ServerConfig, running_server
from experiments.pipeline.build_workload import f1, recall

CONFIG = Path("experiments/pipeline/config.toml")
EXPERIMENT = "locomo"
RAW_ROOT = Path("data/raw")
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
    sliding_k: int = 5
    batch_k_recent: int = 5
    batch_token_budget: int = 512


def make_strategy(name, settings, names, counts=None):
    if name == "sliding_window":
        return SlidingWindowStrategy(settings.sliding_k)
    if name == "batch_summary":
        if counts is None:
            raise ValueError("Batch summary needs model token counts")
        return BatchMemoryStrategy(settings.batch_k_recent, settings.batch_token_budget, tuple(names),
                                   count_tokens=lambda messages: sum(counts[m.content] for m in messages))
    if name == "rolling_summary":
        return RollingMemoryStrategy(tuple(names))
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
    if any(not t["user"].strip() or not t["assistant"].strip() for t in turns):
        raise ValueError(f"{path}: every turn needs a frozen reply")
    probes = [i for i, t in enumerate(turns, 1) if t["expected"] is not None]
    if probes != [turn for turn, _ in workload["probes"]]:
        raise ValueError(f"{path}: probe turns do not match the recorded layout")
    return workload


def token_counts(client, workload):
    """Model token count of every message content (batch summary budget), before measuring."""
    return {text: client.token_count(text) for text in sorted(
        {t[key] for t in workload["turns"] for key in ("user", "assistant")})}


def answer_tokens(client, workload):
    """Fixed decode length: median token length of the frozen dialogue replies."""
    lengths = [client.token_count(t["assistant"]) for t in workload["turns"] if t["expected"] is None]
    return int(round(median(lengths)))


def arm_order(strategies, seed, cache_off_only=(), first=None):
    """Strategies in seeded order; each runs cache on and off in alternating order, except
    strategies whose prompt changes every turn, which run with the cache off only.
    first: cache setting that goes first in each pair (default: drawn from the seed)."""
    rng = random.Random(seed)
    order = list(strategies)
    rng.shuffle(order)
    first = rng.choice([True, False]) if first is None else first
    return [(strategy, cache) for strategy in order
            for cache in ((False,) if strategy in cache_off_only else (first, not first))]


def replay(client, meter, tracker, workload, strategy_name, settings, seed, n_answer, *, limit=None, counts=None):
    strategy = make_strategy(strategy_name, settings, workload["names"], counts)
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
        for index, turn in enumerate(workload["turns"][:limit or len(workload["turns"])], 1):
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


def plan_arms(experiment, mode, round_number):
    """[(workload_path, strategy, cache, limit)] for one round (or the pilot).

    Round 1 (2026-12-14) used an earlier config; its order is recorded in the raw files. Each later round has
    its own order per conversation. Cache on went first in round 1, so even rounds start with cache off.
    """
    if mode == "pilot":
        path = experiment["runs"][0]["workload"]
        return [(path, strategy, cache, limit) for (strategy, cache), limit in PILOT]
    return [(run["workload"], strategy, cache, None)
            for run in experiment["runs"]
            for strategy, cache in arm_order(
                run["strategies"], f"{experiment['seed']}/round {round_number}/{Path(run['workload']).stem}",
                experiment.get("cache_off_only", ()), first=round_number % 2 == 1)]


def measured_arms(folder, round_number, config_hash):
    """Arms of this round that already have a valid raw run."""
    done = set()
    for path in sorted(Path(folder).glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))["metadata"]
        if meta.get("round", 1) == round_number:
            if meta["config_sha256"] != config_hash:
                raise ValueError(f"Round {round_number} was started with another config: {path}")
            done.add((meta["workload_id"], meta["strategy"], meta["cache"]))
    return done


def run(mode, *, config_path=CONFIG, battery_percent=None, round_number=2, log=print):
    config, config_hash = load_config(config_path)
    settings = Settings(**config["measurement"])
    server = ServerConfig.from_dict(config["server"])
    experiment = config["experiment"]
    dry_run, metered = mode == "dry-run", mode in {"dry-run", "measure"}
    seed = experiment["seed"]
    arms = plan_arms(experiment, mode, round_number)
    workloads = {path: load_workload(path) for path in dict.fromkeys(path for path, *_ in arms)}
    name = EXPERIMENT + ("_pilot" if mode == "pilot" else "")
    destination = (Path("scratch/dry-run") if dry_run else RAW_ROOT) / name
    done = measured_arms(destination, round_number, config_hash) if mode == "measure" else set()
    todo = [(index, arm) for index, arm in enumerate(arms, 1) if (workloads[arm[0]]["id"], *arm[1:3]) not in done]
    if not todo:
        raise ValueError(f"Round {round_number} is complete: all {len(arms)} arms are measured")
    verified = None if dry_run else server.verify()
    shared = {**environment(), "invocation_id": uuid4().hex, "mode": mode, "config_path": str(config_path),
              "config_sha256": config_hash, "config": config, "seed": seed,
              "round": None if mode == "pilot" else round_number, "experiment": name, "dry_run": dry_run,
              "schema_version": 2,
              "arm_order": [[workloads[path]["id"], strategy, cache] for path, strategy, cache, _ in arms]}
    if mode == "measure" and shared["git_dirty"]:
        raise RuntimeError("Commit the code and config before measuring (git tree is dirty)")
    policy = None
    if mode == "measure":
        power = environment_power()
        check_power_state(power["power_state"], battery_percent)
        policy = battery_percent, power["power_mode"]
    meter = FakeMeter(settings.interval_ms) if dry_run else (
        PowermetricsMeter(settings.interval_ms) if metered else Unmetered(settings.interval_ms))
    log(f"Invocation {shared['invocation_id']} ({mode}): {len(todo)} replays of "
        f"{', '.join(w['id'] for w in workloads.values())}"
        + ("" if mode == "pilot" else f", round {round_number}, {len(done)} of {len(arms)} arms already measured"))
    if mode == "measure":
        sudo_probe(settings, log)
    answers, counts, failures = {}, {}, []
    for index, (path, strategy, cache, limit) in todo:
        workload = workloads[path]
        with running_server(server, cache, verified, dry_run=dry_run) as (client, server_meta):
            if server_meta["cache_enabled"] != cache:
                raise RuntimeError("Launched server cache configuration differs from the arm")
            if path not in answers:
                answers[path] = answer_tokens(client, workload)
                counts[path] = token_counts(client, workload)
                log(f"{workload['id']}: fixed answer length {answers[path]} tokens")
            n_answer = answers[path]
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
            result = replay(client, meter, tracker, workload, strategy, settings, seed, n_answer,
                            limit=limit, counts=counts[path])
            power_after = environment_power()
            mismatches = validate(result["records"], cache)
            if mode == "measure":
                mismatches += codecarbon_mismatches(result["codecarbon"])
            if policy:
                mismatches += validate_power_measurement(power_before, power_after, *policy)
            metadata = {**shared, **server_meta, "arm_index": index, "strategy": strategy, "cache": cache,
                        "workload_path": str(path), "workload_sha256": sha256(path), "workload_id": workload["id"],
                        "turns": limit or len(workload["turns"]), "answer_tokens": n_answer,
                        "started_at": started, "idle": idle,
                        "power_before": power_before, "power_after": power_after,
                        "expected_battery_percent": battery_percent,
                        "powermetrics_command": getattr(meter, "command", None),
                        "measurement_mismatches": mismatches}
            # Failed measurements are kept, but apart from the valid ones.
            folder = destination.with_name(name + "_incomplete") if mismatches and mode == "measure" else destination
            out = write_json(folder / f"{shared['invocation_id']}-{index:02d}.json",
                             {"metadata": metadata, **result})
            log(f"[{index}/{len(arms)}] {workload['id']} {strategy} cache={'on' if cache else 'off'}: "
                f"{summarize(result, mismatches)} -> {out}")
            if mismatches:
                failures.append((strategy, cache, mismatches))
                if mode == "measure":
                    raise RuntimeError("Run failed its checks: " + "; ".join(mismatches[:5]))
    return shared["invocation_id"], failures


def summarize(result, mismatches):
    rows = result["records"]
    probes = [r for r in rows if r["correct"] is not None]
    summaries = [r for r in rows if r["kind"] == "summary"]
    seconds = rows[-1]["ended_unix_s"] - rows[0]["started_unix_s"]
    # No energy here: the decision on a third round must not depend on the results.
    return (f"{sum(r['correct'] for r in probes)}/{len(probes)} probes, {len(summaries)} summaries "
            f"({sum(r['hit_cap'] for r in summaries)} at cap), {seconds:.0f} s, "
            f"{'OK' if not mismatches else f'{len(mismatches)} check failures'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_const", dest="mode", const="dry-run")
    mode.add_argument("--pilot", action="store_const", dest="mode", const="pilot")
    mode.add_argument("--measure", action="store_const", dest="mode", const="measure")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--battery-percent", type=int, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--round", type=int, choices=(2, 3), help="round 1 was measured on 2026-12-14")
    args = parser.parse_args()
    if args.mode == "measure" and args.round is None:
        parser.error("--measure needs --round")
    if args.mode == "measure" and args.battery_percent is None:
        parser.error("--measure needs --battery-percent (the stable charge on AC, e.g. 80)")
    from experiments.rq2_strategies.first_version.run import mac_run_lock, sudo_session
    with mac_run_lock(), (sudo_session() if args.mode == "measure" else nullcontext()):
        try:
            invocation, failures = run(args.mode, config_path=args.config, battery_percent=args.battery_percent,
                                       round_number=args.round or 2,
                                       log=lambda text: print(text, flush=True))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"{error}\n")
    print(f"Done: {invocation}" + (f", {len(failures)} arm(s) failed checks" if failures else ", all checks passed"))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
