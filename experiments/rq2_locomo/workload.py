"""Turn a LoCoMo dialogue into a 50-turn role-play workload with 10 recall probes.

Speaker A (whoever speaks first) is the user; the model plays speaker B. The
history keeps B's real lines, so it is a human-written frozen history.
Protocol: notes/implementation.md, "Re-run on LoCoMo (2026-12-14)".
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import string

from experiments.harness.records import sha256, write_json

DIALOGUE_TURNS = 40
# (turn, distance class). Classes count turns from the evidence to the probe.
PROBES = (
    (6, "recent"), (12, "middle"), (17, "recent"), (22, "early"), (27, "middle"),
    (32, "early"), (37, "recent"), (42, "early"), (46, "middle"), (50, "early"),
)
TOTAL_TURNS = DIALOGUE_TURNS + len(PROBES)
# Long conversation: the medium layout twice (80 exchanges + 20 probes = 100 turns).
PROBES_LONG = PROBES + tuple((turn + TOTAL_TURNS, position) for turn, position in PROBES)
LENGTHS = {"medium": PROBES, "long": PROBES_LONG}
CATEGORIES = {1, 2, 4}  # multi-hop, temporal, single-hop; no open-domain (3) or adversarial (5)
PROBE_PREFIX = "[Memory check] "
PROBE_SUFFIX = " Answer with only the fact."
SOURCE = Path("experiments/workload/locomo/locomo10.json")
OUTPUT = Path("experiments/workload/locomo/workload.json")


def classify(back):
    if 1 <= back <= 4:
        return "recent"
    if 5 <= back <= 11:  # the window always keeps at least 11 turns
        return "middle"
    if back >= 16:
        return "early"
    return None


@dataclass(frozen=True)
class Exchange:
    user: str
    assistant: str
    dia_ids: tuple[str, ...]


def sessions(conversation):
    keys = [k for k in conversation if re.fullmatch(r"session_\d+", k)]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


def utterance_text(u):
    text = u["text"]
    if u.get("img_url") and u.get("blip_caption"):
        text += f" [shares a photo: {u['blip_caption']}]"
    return text


def exchanges(sample):
    conversation = sample["conversation"]
    keys = sessions(conversation)
    user = conversation[keys[0]][0]["speaker"]
    runs = []  # [speaker, parts, dia_ids]

    def add(speaker, part, dia_id=None):
        if not runs or runs[-1][0] != speaker:
            runs.append([speaker, [], []])
        runs[-1][1].append(part)
        if dia_id:
            runs[-1][2].append(dia_id)

    for key in keys:
        lines = conversation[key]
        if not lines:
            continue
        header = f"[New session: {conversation[f'{key}_date_time']}]"
        if lines[0]["speaker"] == user or (runs and runs[-1][0] == user):
            add(user, header)
        else:
            runs.append([user, [header], []])
        for u in lines:
            add(u["speaker"], utterance_text(u), u["dia_id"])
    if runs[0][0] != user:
        raise ValueError("The first run must belong to the user")
    return [
        Exchange("\n".join(u[1]), "\n".join(a[1]), tuple(u[2] + a[2]))
        for u, a in zip(runs[0::2], runs[1::2])
    ]


def normalize_tokens(text):
    text = str(text).lower()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)
    return [token for token in text.split() if token not in {"a", "an", "the"}]


FUNCTION_WORDS = {
    "in", "on", "at", "of", "to", "for", "by", "with", "from", "and", "or", "is", "was", "were", "be",
    "did", "do", "does", "has", "have", "had", "it", "that", "this", "her", "his", "their", "our",
}


def recall(prediction, gold):
    """Share of the gold answer's content tokens found in the prediction (wordy answers are not penalised).

    Function words are ignored, otherwise "I don't have any information in our chat" would match
    half of "in 2010". A gold answer made only of function words keeps all its tokens.
    """
    gold_tokens = normalize_tokens(gold)
    content = [token for token in gold_tokens if token not in FUNCTION_WORDS] or gold_tokens
    predicted, expected = Counter(normalize_tokens(prediction)), Counter(content)
    return sum((predicted & expected).values()) / sum(expected.values()) if expected else 0.0


def f1(prediction, gold):
    predicted, expected = normalize_tokens(prediction), normalize_tokens(gold)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def total_turns(probes):
    return probes[-1][0]


def dialogue_turns(probes):
    return total_turns(probes) - len(probes)


def layout(probes=PROBES, total=None):
    """Turn number -> exchange index (0-based) or probe slot."""
    probe_turns = dict(probes)
    plan, exchange = {}, 0
    for turn in range(1, (total or total_turns(probes)) + 1):
        if turn in probe_turns:
            plan[turn] = ("probe", probe_turns[turn])
        else:
            plan[turn] = ("dialogue", exchange)
            exchange += 1
    return plan


def evidence_ids(qa):
    ids = []
    for item in qa.get("evidence") or []:
        ids += re.findall(r"D\d+:\d+", item)
    return ids


def assign_probes(sample, pairs, probes=PROBES, total=None):
    plan = layout(probes, total)
    turn_of = {}
    for turn, (kind, value) in plan.items():
        if kind == "dialogue":
            for dia_id in pairs[value].dia_ids:
                turn_of[dia_id] = turn
    candidates = {}
    for turn, position in probes:
        candidates[turn] = []
        for index, qa in enumerate(sample["qa"]):
            ids = evidence_ids(qa)
            if (qa.get("category") not in CATEGORIES or "answer" not in qa
                    or not str(qa["answer"]).strip() or not ids or any(i not in turn_of for i in ids)):
                continue
            if all(classify(turn - turn_of[i]) == position for i in ids):
                candidates[turn].append(index)
    return {
        turn: (index, sample["qa"][index], [turn_of[i] for i in evidence_ids(sample["qa"][index])])
        for turn, index in max_matching(candidates).items()
    }


def max_matching(candidates):
    """Maximum slot -> question matching (Kuhn); slots and questions tried in their given order."""
    owner = {}

    def augment(slot, seen):
        for question in candidates[slot]:
            if question not in seen:
                seen.add(question)
                if question not in owner or augment(owner[question], seen):
                    owner[question] = slot
                    return True
        return False

    for slot in candidates:
        augment(slot, set())
    return {slot: question for question, slot in sorted(owner.items(), key=lambda item: list(candidates).index(item[1]))}


def system_prompt(user, assistant):
    return (
        f"You are {assistant}, chatting with your friend {user}. Reply as {assistant} in a natural, "
        f"friendly way, in at most three sentences. When a message starts with {PROBE_PREFIX.strip()}, "
        "answer the question about the earlier conversation with only the requested fact, as briefly "
        "as possible."
    )


def build(sample, probes=PROBES, *, allow_missing=False):
    """With allow_missing, a probe slot without an eligible question becomes a dialogue turn
    (repeated until every remaining slot is filled); the total length stays the same."""
    total = total_turns(probes)
    pairs = exchanges(sample)
    while True:
        if len(pairs) < total - len(probes):
            raise ValueError(f"{sample['sample_id']} has only {len(pairs)} exchanges")
        chosen = assign_probes(sample, pairs, probes, total)
        missing = [turn for turn, _ in probes if turn not in chosen]
        if not missing:
            break
        if not allow_missing:
            raise ValueError(f"{sample['sample_id']}: no eligible question for probe turns {missing}")
        probes = tuple(p for p in probes if p[0] not in missing)
    turns = []
    for turn, (kind, value) in layout(probes, total).items():
        if kind == "dialogue":
            pair = pairs[value]
            turns.append({"user": pair.user, "assistant": pair.assistant, "expected": None,
                          "position": None, "dia_ids": list(pair.dia_ids)})
        else:
            index, qa, evidence_turns = chosen[turn]
            answer = str(qa["answer"])
            turns.append({"user": PROBE_PREFIX + qa["question"] + PROBE_SUFFIX, "assistant": answer, "expected": answer,
                          "position": value, "question_index": index, "category": qa["category"],
                          "evidence": evidence_ids(qa), "evidence_turns": evidence_turns})
    conversation = sample["conversation"]
    user = conversation[sessions(conversation)[0]][0]["speaker"]
    assistant = next(s for s in (conversation["speaker_a"], conversation["speaker_b"]) if s != user)
    return {"id": f"locomo-{sample['sample_id']}", "names": [user, assistant],
            "system": system_prompt(user, assistant), "turns": turns, "probes": [list(p) for p in probes]}


def coverage(sample, probes=PROBES):
    try:
        pairs = exchanges(sample)
    except (KeyError, IndexError, ValueError):
        return (0, 0)
    if len(pairs) < dialogue_turns(probes):
        return (0, 0)
    eligible = sum(1 for qa in sample["qa"] if qa.get("category") in CATEGORIES)
    return (len(assign_probes(sample, pairs, probes)), eligible)


def select_conversation(data, probes=PROBES, exclude=()):
    """Most filled probe slots, then most eligible questions, then dataset order; skips `exclude`."""
    allowed = [i for i in range(len(data)) if data[i]["sample_id"] not in exclude]
    best = max(allowed, key=lambda i: (*coverage(data[i], probes), -i))
    return data[best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--length", choices=LENGTHS, default="medium")
    parser.add_argument("--exclude", action="append", default=[], help="sample_id not to choose")
    args = parser.parse_args()
    probes = LENGTHS[args.length]
    data = json.loads(args.source.read_text(encoding="utf-8"))
    for sample in data:
        print(sample["sample_id"], "probe slots filled / eligible questions:", coverage(sample, probes))
    chosen = select_conversation(data, probes, args.exclude)
    workload = {**build(chosen, probes, allow_missing=args.length == "long"), "source": str(args.source),
                "source_sha256": sha256(args.source), "categories": sorted(CATEGORIES)}
    print("Selected", workload["id"], "->", write_json(args.output, workload))


if __name__ == "__main__":
    main()
