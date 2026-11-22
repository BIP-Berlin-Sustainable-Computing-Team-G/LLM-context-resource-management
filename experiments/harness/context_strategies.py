"""Format replay prompts and plan summary calls without performing I/O."""

from collections.abc import Callable
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class SummaryRequest:
    through_turn: int
    messages: list[Message]


class ContextStrategy:
    def summary_request(self, history, instruction) -> SummaryRequest | None:
        return None

    def format_request(self, system_prompt, history, current_query) -> list[Message]:
        return [Message("system", system_prompt), *history, Message("user", current_query)]


class FullHistoryStrategy(ContextStrategy):
    """Replay all completed turns verbatim."""


class SlidingWindowStrategy(ContextStrategy):
    """Replay the last k completed user/assistant pairs."""

    def __init__(self, k_turns: int = 5):
        if k_turns < 1:
            raise ValueError("k_turns must be positive")
        self.k_turns = k_turns

    def format_request(self, system_prompt, history, current_query):
        return super().format_request(system_prompt, history[-2 * self.k_turns:], current_query)


class SummaryStrategy(ContextStrategy):
    label = "Summary"

    def __init__(self):
        self.summary = None
        self.through_turn = 0

    def plan(self, history, through_turn, instruction):
        transcript = history[2 * self.through_turn:2 * through_turn]
        content = json.dumps({
            "previous_summary": self.summary,
            "new_turns": [message.to_dict() for message in transcript],
        }, ensure_ascii=False)
        return SummaryRequest(through_turn, [Message("system", instruction), Message("user", content)])

    def apply_summary(self, request, text):
        if request.through_turn <= self.through_turn or not text.strip():
            raise ValueError("Summary must be nonempty and advance history")
        self.summary = text
        self.through_turn = request.through_turn

    def format_request(self, system_prompt, history, current_query):
        if self.summary is None:
            return super().format_request(system_prompt, history, current_query)
        # Qwen3.5 only accepts one system message, at the start of the prompt.
        prefix = f"{system_prompt}\n\n[{self.label} through turn {self.through_turn}] {self.summary}"
        return super().format_request(prefix, self.retained(history), current_query)


def whitespace_tokens(messages: list[Message]) -> int:
    """Estimate content tokens without inserting a request into the measured path."""
    return sum(len(message.content.split()) for message in messages)


class BatchSummaryStrategy(SummaryStrategy):
    """Compact the older backlog when its unsummarised content exceeds the budget."""

    def __init__(self, k_recent_turns: int = 5, token_budget: int = 128,
                 count_tokens: Callable[[list[Message]], int] = whitespace_tokens):
        super().__init__()
        if k_recent_turns < 1 or token_budget < 1:
            raise ValueError("Recent window and budget must be positive")
        self.k_recent_turns = k_recent_turns
        self.token_budget = token_budget
        self.count_tokens = count_tokens

    def retained(self, history):
        return history[2 * self.through_turn:]

    def summary_request(self, history, instruction):
        through_turn = len(history) // 2 - self.k_recent_turns
        pending = history[2 * self.through_turn:2 * through_turn]
        if through_turn > self.through_turn and self.count_tokens(pending) > self.token_budget:
            return self.plan(history, through_turn, instruction)
        return None


class RollingSummaryStrategy(SummaryStrategy):
    """Fold each newly completed turn into the running summary."""

    label = "Rolling summary"

    def retained(self, history):
        return history[-2:]

    def summary_request(self, history, instruction):
        through_turn = len(history) // 2
        if through_turn > self.through_turn:
            return self.plan(history, through_turn, instruction)
        return None


STRATEGIES = {
    "full": FullHistoryStrategy,
    "window": SlidingWindowStrategy,
    "batch": BatchSummaryStrategy,
    "rolling": RollingSummaryStrategy,
}
