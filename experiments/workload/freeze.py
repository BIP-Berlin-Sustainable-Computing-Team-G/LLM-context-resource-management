"""Generate natural assistant replies once with the pinned llama-server and model."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from experiments.harness.context_strategies import FullHistoryStrategy, Message
from experiments.harness.records import sha256, timestamp, write_json
from experiments.harness.runner import Settings, load_config
from experiments.harness.server import ServerConfig, running_server
from experiments.harness.workload import load_conversation


def freeze_conversation(client, conversation, *, seed, max_tokens):
    client.erase()
    strategy = FullHistoryStrategy()
    history = []
    turns = []
    for turn in conversation.turns:
        reply = client.complete(
            strategy.format_request(conversation.system, history, turn.user),
            seed=seed, max_tokens=max_tokens, fixed=False,
        )
        if not reply.text.strip() or reply.reasoning or "<think>" in reply.text:
            raise RuntimeError(f"Invalid reference reply at {conversation.id} turn {len(turns) + 1}")
        turns.append(replace(turn, assistant=reply.text))
        history.extend((Message("user", turn.user), Message("assistant", reply.text)))
    return replace(conversation, turns=tuple(turns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config, config_hash = load_config(args.config)
    settings = Settings(**config["measurement"])
    server = ServerConfig.from_dict(config["server"])
    verified = server.verify()
    run = config["experiment"]
    drafts = sorted(Path(run["workload_dir"]).glob("*.draft.json"))
    if not drafts:
        raise ValueError("No draft conversations found")
    with running_server(server, False, verified) as (client, metadata):
        for path in drafts:
            draft = load_conversation(path, require_frozen=False)
            output = path.with_name(path.name.removesuffix(".draft.json") + ".frozen.json")
            provenance = {
                **metadata, "source_sha256": sha256(path),
                "max_tokens": settings.quality_max_tokens, "seed": run["seed"],
            }
            if output.exists():
                saved = load_conversation(output)
                if any(saved.freeze.get(key) != provenance[key] for key in (
                    "source_sha256", "model_sha256", "llama_version", "seed", "max_tokens", "server_command"
                )):
                    raise ValueError(f"Existing frozen history has different provenance: {output}")
                print(f"Reusing {output}")
                continue
            frozen = freeze_conversation(client, draft, seed=run["seed"], max_tokens=settings.quality_max_tokens)
            frozen = replace(frozen, freeze={**provenance, "config_sha256": config_hash, "timestamp": timestamp()})
            print(write_json(output, asdict(frozen)))


if __name__ == "__main__":
    main()
