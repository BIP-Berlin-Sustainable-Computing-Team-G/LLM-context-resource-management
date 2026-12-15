"""Generate deterministic draft conversations from authored prompts."""

import argparse
from pathlib import Path
import random

from experiments.harness.records import write_json

CONVERSATIONS = Path("experiments/workload/conversations")
DEFAULT_SYSTEM = (
    "Answer in at most three sentences. Remember any labelled facts. "
                      "For recall questions, output only the requested value."
)
TOPICS = {
    "text": (
        "Explain why a paragraph needs a clear topic sentence.",
        "Describe one editing technique for making instructions easier to follow.",
        "Give an example of an ambiguous pronoun and rewrite the sentence.",
        "Compare summarising a passage with paraphrasing a paragraph.",
        "Explain how to organise a short field report.",
    ),
    "code": (
        "Explain how a Python context manager closes a file.",
        "Show why a mutable default argument can surprise a Python caller.",
        "Describe the difference between shallow and deep copying in Python.",
        "Explain how to merge two sorted lists without sorting them again.",
        "Explain how to parse a CSV row that contains a quoted comma.",
    ),
    "tokenization": (
        "Explain why a word can be split into multiple tokens.",
        "Explain how a subword tokenizer can represent unfamiliar words.",
        "Describe the role of beginning-of-sequence tokens.",
        "Explain why whitespace can affect token boundaries.",
        "Give a small example of byte-pair encoding merges.",
    ),
    "reasoning": (
        "Explain how to check whether two statements are logically equivalent.",
        "Describe the difference between correlation and a causal relationship.",
        "Give a simple example in which a counterexample disproves a rule.",
        "Explain why a weighted average can differ from a simple average.",
        "Describe a way to check whether a scheduling constraint can be satisfied.",
    ),
}


def generate(seed=42, system=DEFAULT_SYSTEM):
    rng = random.Random(seed)
    drafts = []
    for topic, prompts in TOPICS.items():
        facts, questions = {}, {}
        for length, early, middle, recent in ((10, 1, 5, 7), (20, 2, 11, 17), (40, 3, 21, 37)):
            for offset, (position, planted) in enumerate(
                (("early", early), ("middle", middle), ("recent", recent))
            ):
                label = f"{topic} card {length}-{offset + 1}"
                code = f"{rng.randrange(0x1000000):06X}"
                facts[planted] = f"The access code for {label} is {code}. Remember it for later."
                questions[length - 2 + offset] = {
                    "user": f"What is the access code for {label}? Reply with just the code.",
                    "expected": code,
                    "position": position,
                }
        turns = []
        for index in range(1, 41):
            if index in questions:
                turns.append(questions[index])
                continue
            prompt = prompts[(index - 1) % len(prompts)]
            focus = ("Include one example.", "Give two concrete details.", "State one limitation.")
            user = f"{prompt} {focus[(index - 1) % len(focus)]}"
            if index in facts:
                user = f"{facts[index]} {user}"
            turns.append({"user": user})
        drafts.append({
            "id": topic,
            "system": system,
            "turns": turns,
        })
    return drafts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=CONVERSATIONS)
    parser.add_argument("--system", default=DEFAULT_SYSTEM, )
    args = parser.parse_args()
    for draft in generate(args.seed):
        print(write_json(args.output / f"{draft['id']}.draft.json", draft))


if __name__ == "__main__":
    main()
