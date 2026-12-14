"""Minimal local llama-server client for non-streaming chat completions."""

from dataclasses import dataclass
import json
from urllib.request import ProxyHandler, Request, build_opener
import warnings

TIMING_FIELDS = ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms")


@dataclass(frozen=True)
class Completion:
    text: str
    timings: dict
    finish_reason: str | None
    reasoning: str | None


class LlamaClient:
    def __init__(self, url, timeout=300, *, opener=None):
        self.url = url
        self.timeout = timeout
        self.opener = opener if opener is not None else build_opener(ProxyHandler({}))

    def request(self, route, payload=None, *, timeout=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        req = Request(self.url + route, data, {"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout if timeout is None else timeout) as response:
            return json.load(response)

    def health(self):
        return self.request("/health", timeout=1)["status"] == "ok"

    def props(self):
        return self.request("/props")

    def erase(self, slot=0):
        response = self.request(f"/slots/{slot}?action=erase", {})
        if response.get("id_slot") != slot or not isinstance(response.get("n_erased"), int):
            raise RuntimeError(f"Slot erase was not acknowledged: {response}")

    def token_count(self, content):
        return len(self.request("/tokenize", {
            "content": content, "add_special": False, "parse_special": False,
        })["tokens"])

    def complete(self, messages, *, seed, max_tokens, fixed, slot=None):
        payload = {
            "messages": [m.to_dict() for m in messages],
            "temperature": 0,
            "seed": seed,
            "max_tokens": max_tokens,
            "ignore_eos": fixed,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        if slot is not None:
            payload["id_slot"] = slot
        response = self.request("/v1/chat/completions", payload)
        timings = response.get("timings") or {}
        missing = [field for field in TIMING_FIELDS if timings.get(field) is None]
        if missing:
            warnings.warn(f"Missing llama-server timings: {', '.join(missing)}", stacklevel=2)
        choice = response["choices"][0]
        message = choice["message"]
        return Completion(
            message.get("content") or "",
            {field: timings.get(field) for field in TIMING_FIELDS},
            choice.get("finish_reason"),
            message.get("reasoning_content"),
        )
