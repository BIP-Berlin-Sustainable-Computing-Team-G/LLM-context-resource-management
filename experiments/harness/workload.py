"""Read scripted conversations and grade recall probes."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import unicodedata

from experiments.harness.records import sha256


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    while text and unicodedata.category(text[0]).startswith("P"):
        text = text[1:].lstrip()
    while text and unicodedata.category(text[-1]).startswith("P"):
        text = text[:-1].rstrip()
    return " ".join(text.split())


def grade(answer, expected):
    return None if expected is None else normalize(answer) == normalize(expected)


@dataclass(frozen=True)
class Turn:
    user: str
    assistant: str | None = None
    expected: str | None = None
    position: str | None = None


@dataclass(frozen=True)
class Conversation:
    id: str
    system: str
    turns: tuple[Turn, ...]
    freeze: dict | None = None


def load_conversation(path, *, require_frozen=True):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    turns = tuple(Turn(**turn) for turn in data["turns"])
    for turn in turns:
        if not isinstance(turn.user, str) or not turn.user.strip():
            raise ValueError(f"{path}: each turn needs a user message")
        if (turn.expected is None) != (turn.position is None):
            raise ValueError(f"{path}: a recall probe needs an answer and position")
        if turn.expected is not None and (
            not normalize(turn.expected) or turn.position not in {"early", "middle", "recent"}
        ):
            raise ValueError(f"{path}: invalid recall probe")
    if not turns or not data["id"] or not data["system"]:
        raise ValueError(f"{path}: missing conversation id, system prompt, or turns")
    freeze = data.get("freeze")
    if require_frozen and (
        not freeze or not freeze.get("model_sha256") or
        any(not isinstance(t.assistant, str) or not t.assistant.strip() for t in turns)
    ):
        raise ValueError(f"{path}: a model-generated frozen history is required")
    return Conversation(data["id"], data["system"], turns, freeze)


def load_locomo(*args, **kwargs):
    raise NotImplementedError("LoCoMo is reserved for the external quality check")


def load_frozen_set(directory, verified):
    drafts = sorted(directory.glob("*.draft.json"))
    paths = [path.with_name(path.name.removesuffix(".draft.json") + ".frozen.json") for path in drafts]
    if not drafts or any(not path.is_file() for path in paths):
        raise ValueError(f"Freeze all workload drafts in {directory} before collecting runs")
    if set(paths) != set(directory.glob("*.frozen.json")):
        raise ValueError(f"Frozen files in {directory} must have corresponding drafts")
    frozen = []
    for source, path in zip(drafts, paths):
        draft = load_conversation(source, require_frozen=False)
        conversation = load_conversation(path)
        provenance = {
            "source_sha256": sha256(source), "model_sha256": verified["model_sha256"],
            "llama_version": verified["llama_version"],
        }
        without_replies = replace(
            conversation, freeze=None,
            turns=tuple(replace(turn, assistant=None) for turn in conversation.turns),
        )
        if draft != without_replies or any(conversation.freeze.get(key) != value for key, value in provenance.items()):
            raise ValueError(f"Frozen conversation does not match draft or model provenance: {path}")
        frozen.append(conversation)
    return paths, frozen
