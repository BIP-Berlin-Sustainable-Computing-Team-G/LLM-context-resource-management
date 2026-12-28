"""Replay frozen histories and execute randomized blocks of configured conditions."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import time
import tomllib
from uuid import uuid4

from experiments.harness.context_strategies import BatchSummaryStrategy, Message, STRATEGIES
from experiments.harness.energy import (
    CodeCarbonRun, EnergyMeter, FakeMeter, PowermetricsMeter, Unmetered, codecarbon_mismatches, idle_baseline,
)
from experiments.harness.records import command_output, environment, sha256, timestamp, write_json
from experiments.harness.server import ServerConfig, running_server
from experiments.harness.workload import grade, load_conversation, load_frozen_set


@dataclass(frozen=True)
class Settings:
    max_tokens: int = 64
    quality_max_tokens: int = 256
    summary_max_tokens: int = 256
    summary_prompt: str = (
        "Update the conversation summary using the supplied previous summary and new turns. "
        "Preserve exact names, codes, values, and their labels. Return only the updated summary."
    )
    batch_token_budget: int = 512
    cooldown_seconds: float = 15
    idle_seconds: float = 10
    interval_ms: int = 100
    powermetrics_extra_flags: tuple[str, ...] = ()
    codecarbon_country: str = "DEU"
    codecarbon_interval_seconds: float = 15
    codecarbon_enabled: bool = True
    warmup_turns: int = 3

    def __post_init__(self):
        if min(self.max_tokens, self.quality_max_tokens, self.summary_max_tokens, self.batch_token_budget,
               self.idle_seconds, self.interval_ms, self.codecarbon_interval_seconds, self.warmup_turns) <= 0:
            raise ValueError("Measurement lengths, intervals, and budgets must be positive")
        if self.cooldown_seconds < 0 or not self.summary_prompt.strip():
            raise ValueError("Expected a nonnegative cool-down and a summary instruction")


@dataclass(frozen=True)
class Condition:
    strategy: str
    cache: bool
    turns: int
    mode: str
    conversation: str
    repetition: int


def make_schedule(conversations, strategies, lengths, caches, repetitions, seed):
    rng = random.Random(seed)
    blocks = []
    for rep in range(1, max(repetitions.values()) + 1):
        block = [
            Condition(strategy, cache, turns, mode, conversation, rep)
            for strategy, cache, turns, mode, conversation in product(
                strategies, caches, lengths, repetitions, conversations
            )
            if rep <= repetitions[mode]
        ]
        rng.shuffle(block)
        blocks.append(block)
    return blocks


def token_counts(client, conversations):
    contents = {
        text for conversation in conversations for turn in conversation.turns
        for text in (turn.user, turn.assistant) if text is not None
    }
    return {text: client.token_count(text) for text in sorted(contents)}


def replay(client, meter: EnergyMeter, tracker, conversation, condition, settings, seed, counts):
    """Replay one condition. The runner makes every model call explicit."""
    started = timestamp()
    if not 1 <= condition.turns <= len(conversation.turns):
        raise ValueError(f"Invalid length for {conversation.id}: {condition.turns}")
    strategy = (
        BatchSummaryStrategy(token_budget=settings.batch_token_budget,
                             count_tokens=lambda messages: sum(counts[m.content] for m in messages))
        if condition.strategy == "batch" else STRATEGIES[condition.strategy]()
    )
    records = []
    history = []
    fixed = condition.mode == "energy"

    def complete(messages, index, *, kind, cap, force_length, expected=None, position=None):
        start = time.time()
        monotonic_start = time.monotonic()
        response = client.complete(messages, seed=seed, max_tokens=cap, fixed=force_length)
        duration = time.monotonic() - monotonic_start
        end = time.time()
        if abs(duration - (end - start)) > 0.005:
            raise RuntimeError("Wall clock changed during a request")
        prompt = json.dumps([message.to_dict() for message in messages], ensure_ascii=False)
        records.append({
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "kind": kind, "turn": index, "strategy": condition.strategy, "cache": condition.cache,
            "started_unix_s": start, "ended_unix_s": end, "wall_s": duration,
            "timings": response.timings, "text": response.text, "reasoning": response.reasoning,
            "finish_reason": response.finish_reason, "max_tokens": cap, "ignore_eos": force_length,
            "graded": expected is not None, "grade": grade(response.text, expected),
            "expected": expected, "fact_position": position,
        })
        return response.text

    client.erase()
    with meter.capture(), tracker.capture():
        for index, turn in enumerate(conversation.turns[:condition.turns], 1):
            request = strategy.summary_request(history, settings.summary_prompt)
            if request is not None:
                summary = complete(
                    request.messages, index, kind="summary",
                    cap=settings.summary_max_tokens, force_length=False,
                )
                records[-1]["summarizes_through_turn"] = request.through_turn
                strategy.apply_summary(request, summary)
            complete(
                strategy.format_request(conversation.system, history, turn.user), index, kind="turn",
                cap=settings.max_tokens if fixed else settings.quality_max_tokens, force_length=fixed,
                expected=turn.expected if not fixed else None, position=turn.position,
            )
            if index < condition.turns:
                if turn.assistant is None:
                    raise ValueError("Replay requires frozen replies for previous turns")
                history.extend((Message("user", turn.user), Message("assistant", turn.assistant)))
    for record in records:
        record["energy_j"] = meter.energy(record["started_unix_s"], record["ended_unix_s"])
    return {"started_at": started, "codecarbon": tracker.total, "records": records,
            "power_samples": [asdict(sample) for sample in meter.samples]}


def load_config(path):
    path = Path(path)
    source = path.read_bytes()
    return tomllib.loads(source.decode("utf-8")), hashlib.sha256(source).hexdigest()


def make_meter(settings, dry_run):
    if dry_run:
        return FakeMeter(settings.interval_ms)
    return PowermetricsMeter(settings.interval_ms, settings.powermetrics_extra_flags)


def dry_conversation(path):
    draft = load_conversation(path, require_frozen=False)
    return replace(draft, turns=tuple(replace(turn, assistant="Mock frozen reply") for turn in draft.turns))


def output_path(experiment, configured, dry_run):
    if dry_run:
        root = Path("scratch/dry-run").resolve()
        result = (root / experiment).resolve()
    else:
        root = Path("data/raw").resolve()
        result = Path(configured).resolve()
    if not result.is_relative_to(root) or result.name != experiment:
        raise ValueError(f"Output must be a folder named {experiment} inside {root}")
    if dry_run and root != Path.cwd() / "scratch/dry-run":
        raise ValueError("Dry-run output root must be inside scratch/dry-run")
    return result


def quality_design(config, available, conversations, lengths):
    selected = list(conversations or available)
    if len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError(f"Select distinct conversations from: {', '.join(available)}")
    lengths = list(lengths or config["turns"])
    if len(set(lengths)) != len(lengths) or set(lengths) - set(config["turns"]):
        raise ValueError(f"Select distinct configured lengths from: {config['turns']}")
    return {**config, "turns": lengths, "repetitions": {"quality": config["repetitions"]["quality"]},
            "conversations": selected}


def run_file(destination, invocation, block, index):
    return destination / f"{invocation}-{block:02d}-{index:03d}.json"


def resume_positions(destination, blocks, hashes, shared, verified, power_policy):
    invocation = shared["invocation_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", invocation):
        raise ValueError("Resume requires an invocation ID of 32 lowercase hex digits")
    existing = set(destination.glob(f"{invocation}-*.json"))
    if not existing:
        raise ValueError(f"No raw runs to resume for invocation {invocation}")
    planned = [
        (run_file(destination, invocation, block, index), block, index, condition)
        for block, conditions in enumerate(blocks, 1)
        for index, condition in enumerate(conditions, 1)
    ]
    prefix = planned[:len(existing)]
    if existing != {file for file, _, _, _ in prefix}:
        raise ValueError("Resume requires a contiguous prefix of the original schedule")
    keys = ("invocation_id", "config", "config_sha256", "git_commit", "experiment", "dry_run",
            "architecture", "chip", "macos_build")
    for file, block, index, condition in prefix:
        meta = json.loads(file.read_text(encoding="utf-8"))["metadata"]
        if meta["measurement_mismatches"]:
            raise ValueError(f"Cannot resume an invocation with a failed measurement: {file}")
        if (meta["block"] != block or meta["condition_index"] != index or meta["condition"] != asdict(condition)
                or meta["workload_sha256"] != hashes[condition.conversation]
                or any(meta.get(key) != shared.get(key) for key in keys)
                or meta.get("git_dirty") or shared.get("git_dirty")
                or (verified and any(meta[key] != verified[key] for key in ("model_sha256", "llama_version")))
                or meta.get("expected_battery_percent") != (power_policy[0] if power_policy else None)
                or (power_policy and meta.get("power_mode") != power_policy[1])):
            raise ValueError(f"Resume requires the original code, config, model, workload and power conditions: {file}")
    return len(prefix)


def run_block(config_path, experiment, dry_run, *, quality_only=False, power_policy=None,
              selected_conversations=None, selected_lengths=None, resume=None):
    config, config_hash = load_config(config_path)
    settings = Settings(**config["measurement"])
    server = ServerConfig.from_dict(config["server"])
    run = config["experiment"]
    configured_output = Path(run["output_dir"])
    if quality_only:
        experiment = "rq2_quality"
        configured_output = configured_output.with_name(experiment)
    destination = output_path(experiment, configured_output, dry_run)
    verified = None if dry_run else server.verify()
    workload = Path(run["workload_dir"])
    if dry_run:
        files = sorted(workload.glob("*.draft.json"))[:1]
        conversations = [dry_conversation(path) for path in files]
    else:
        files, conversations = load_frozen_set(workload, verified)
    if not conversations:
        raise ValueError("No conversations found. Generate drafts, then freeze them for real runs.")
    by_id = {conversation.id: conversation for conversation in conversations}
    if len(by_id) != len(conversations):
        raise ValueError("Conversation IDs must be unique")
    hashes = {conversation.id: sha256(path) for path, conversation in zip(files, conversations)}
    if quality_only:
        run = quality_design(run, list(by_id), selected_conversations, selected_lengths)
        run["output_dir"] = str(configured_output)
        config = {**config, "experiment": run}
        by_id = {key: by_id[key] for key in run["conversations"]}
        hashes = {key: hashes[key] for key in by_id}
    lengths, strategies, caches = run["turns"], run["strategies"], run["cache"]
    seed = run["seed"]
    if not lengths or min(lengths) < 1 or max(lengths) > min(len(c.turns) for c in conversations):
        raise ValueError("Configured lengths exceed the available conversation turns")
    if not strategies or set(strategies) - STRATEGIES.keys() or set(caches) != {True, False}:
        raise ValueError("Expected valid strategies and both cache conditions")
    repetitions = run["repetitions"]
    minimum = run.get("minimum_energy_repetitions", 5)
    if (set(repetitions) - {"energy", "quality"} or (not quality_only and repetitions.get("energy", 0) < minimum)
            or any(count < 1 for count in repetitions.values())):
        raise ValueError(f"Expected at least {minimum} energy repetitions and positive counts for other modes")
    if dry_run:
        repetitions = dict.fromkeys(repetitions, 1)

    blocks = make_schedule(by_id, strategies, lengths, caches, repetitions, run.get("order_seed", seed))
    invocation_id = resume or uuid4().hex
    shared = {
        **environment(), "invocation_id": invocation_id, "config_path": str(config_path),
        "config_sha256": config_hash, "config": config, "seed": seed,
        "sampling_interval_ms": settings.interval_ms, "experiment": experiment,
        "dry_run": dry_run, "schema_version": 1, "workload_order": list(by_id),
    }
    completed = resume_positions(destination, blocks, hashes, shared, verified, power_policy) if resume else 0
    print(f"Invocation {invocation_id}: {completed}/{sum(map(len, blocks))} runs complete ({experiment})", flush=True)
    for _ in collect_runs(blocks, by_id, hashes, server, verified, settings, shared, destination,
                          unmetered=quality_only, power_policy=power_policy, skip=completed):
        pass
    return invocation_id


def collect_runs(blocks, by_id, hashes, server, verified, settings, shared, destination,
                 *, unmetered=False, power_policy=None, skip=0):
    """Run one collection schedule and yield each complete, published record."""
    dry_run = shared["dry_run"]
    seed = shared["seed"]
    invocation_id = shared["invocation_id"]
    meter = Unmetered(settings.interval_ms) if unmetered else make_meter(settings, dry_run)
    counts = None
    cache = None
    resumed_after = skip if skip else None
    with ExitStack() as process:
        for block_index, block in enumerate(blocks, 1):
            order = [asdict(condition) for condition in block]
            for index, condition in enumerate(block, 1):
                if skip:
                    skip -= 1
                    continue
                if cache != condition.cache or index == 1:  # every block starts with a fresh, warmed-up server
                    process.close()
                    cache = condition.cache
                    client, server_metadata = process.enter_context(
                        running_server(server, cache, verified, dry_run=dry_run)
                    )
                    if cache != server_metadata["cache_enabled"]:
                        raise RuntimeError("Launched server cache configuration differs from condition")
                    if counts is None and any(c.strategy == "batch" for c in block):
                        counts = token_counts(client, by_id.values())
                    if not unmetered:
                        warmup_conversation = by_id[condition.conversation]
                        warmup = replace(condition, strategy="full", mode="energy",
                                         turns=min(settings.warmup_turns, len(warmup_conversation.turns)))
                        replay(client, FakeMeter(settings.interval_ms), CodeCarbonRun("DEU", 15, dry_run=True),
                               warmup_conversation, warmup, settings, seed, {})
                tracker = CodeCarbonRun(
                    settings.codecarbon_country, settings.codecarbon_interval_seconds,
                    dry_run=dry_run or unmetered or not settings.codecarbon_enabled,
                )
                power_state = environment_power()
                if power_policy:
                    violations = validate_power_measurement(power_state, power_state, *power_policy)
                    if violations:
                        raise RuntimeError(violations[0])
                if not dry_run and not unmetered:
                    time.sleep(max(0, settings.cooldown_seconds - settings.idle_seconds))
                idle = None if unmetered else idle_baseline(meter, settings.idle_seconds, dry_run=dry_run)
                result = replay(client, meter, tracker, by_id[condition.conversation],
                                condition, settings, seed, counts or {})
                power_after = environment_power()
                mismatches = validate_measurement(result["records"], condition)
                if settings.codecarbon_enabled and not dry_run and not unmetered:
                    mismatches.extend(codecarbon_mismatches(result["codecarbon"]))
                if power_policy:
                    mismatches.extend(validate_power_measurement(power_state, power_after, *power_policy))
                metadata = {
                    **shared, **server_metadata, **power_state, "condition": asdict(condition),
                    "workload_sha256": hashes[condition.conversation], "block": block_index,
                    "condition_index": index, "condition_order": order, "idle": idle,
                    "powermetrics_command": getattr(meter, "command", None),
                    "powermetrics_sample_count": len(meter.samples),
                    "power_after": power_after, "expected_battery_percent": power_policy[0] if power_policy else None,
                    "resumed_after": resumed_after,
                    "measurement_mismatches": mismatches,
                }
                # Failed runs are kept, but apart from the valid ones.
                folder = destination.with_name(destination.name + "_incomplete") if mismatches else destination
                file = run_file(folder, invocation_id, block_index, index)
                run = {"metadata": metadata, **result}
                print(write_json(file, run), flush=True)
                if mismatches:
                    raise RuntimeError("Run failed its measurement checks: " + "; ".join(mismatches))
                yield run


def validate_measurement(records, condition):
    mismatches = []
    for index, record in enumerate(records):
        timings = record["timings"]
        cache_count = timings["cache_n"]
        if cache_count is None:
            mismatches.append(f"Missing cache_n at turn {record['turn']}")
        elif cache_count != 0 and (index == 0 or not condition.cache):
            mismatches.append(f"Unexpected cache_n={cache_count} at turn {record['turn']}")
        predicted = timings["predicted_n"]
        if record["ignore_eos"] and predicted != record["max_tokens"]:
            mismatches.append(f"Unexpected predicted_n={predicted} at turn {record['turn']}")
        if record["reasoning"] or "<think>" in record["text"]:
            mismatches.append(f"Thinking output at turn {record['turn']}")
    return mismatches


def environment_power():
    return {"power_state": command_output("pmset", "-g", "batt"),
            "power_mode": command_output("pmset", "-g", "custom")}


def check_power_state(state, battery_percent):
    if not state or "Now drawing from 'AC Power'" not in state:
        raise ValueError(f"Connect the Mac to AC power. pmset: {state}")
    if not re.search(rf"\b{battery_percent}%;\s*(?:AC attached;\s*(?:not charging|charged)|charged)\b", state):
        raise ValueError(f"Expected a stable {battery_percent}% battery with AC attached. pmset: {state}")


def validate_power_measurement(start, end, battery_percent, power_mode):
    for snapshot in (start, end):
        try:
            check_power_state(snapshot["power_state"], battery_percent)
        except ValueError as error:
            return [str(error)]
        if snapshot["power_mode"] is None or snapshot["power_mode"] != power_mode:
            return ["Mac power settings changed during the experiment"]
    return []


def run_cli(experiment):
    parser = argparse.ArgumentParser(description=f"Run {experiment}")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    if experiment == "rq2_strategies":
        parser.add_argument("--quality-only", action="store_true", help="Run natural answers without energy sampling")
    args = parser.parse_args()
    run_block(args.config, experiment, args.dry_run, quality_only=getattr(args, "quality_only", False))
