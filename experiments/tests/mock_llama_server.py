"""Deterministic llama-server double, usable in memory or over localhost HTTP."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from itertools import takewhile
import json
import re


class MockLlama:
    def __init__(self, cache, slots=1):
        self.cache = cache
        self.slots = slots
        self.prefixes = [[] for _ in range(slots)]
        self.requests = []

    @property
    def prefix(self):
        return self.prefixes[0]

    def handle(self, method, route, payload):
        if method == "GET" and route == "/health":
            return {"status": "ok"}
        if method == "GET" and route == "/props":
            return {"total_slots": self.slots, "build_info": "mock", "modalities": {"vision": False}}
        erase = re.fullmatch(r"/slots/(\d+)\?action=erase", route)
        if method == "POST" and erase and int(erase[1]) < self.slots:
            slot = int(erase[1])
            size = len(self.prefixes[slot])
            self.prefixes[slot] = []
            return {"id_slot": slot, "n_erased": size}
        if method == "POST" and route == "/tokenize":
            return {"tokens": list(range(len(payload["content"].split())))}
        if method != "POST" or route != "/v1/chat/completions":
            raise KeyError(route)
        self.requests.append(payload)
        messages = payload["messages"]
        if any(m["role"] == "system" for m in messages[1:]):
            raise ValueError("System message must be at the beginning")
        tokens = " ".join(f"<{m['role']}> {m['content']}" for m in messages).split()
        slot = payload.get("id_slot", 0)
        shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(tokens, self.prefixes[slot])))
        shared = min(shared, len(tokens) - 1) if self.cache else 0
        self.prefixes[slot] = tokens
        fixed = payload["ignore_eos"]
        predicted = payload["max_tokens"] if fixed else 1
        return {
            "choices": [{"message": {"content": "mock reply"}, "finish_reason": "length" if fixed else "stop"}],
            "timings": {
                "prompt_n": len(tokens) - shared, "cache_n": shared, "predicted_n": predicted,
                "prompt_ms": (len(tokens) - shared) / 10, "predicted_ms": predicted / 2,
            },
        }

    def open(self, request, *, timeout):
        payload = json.loads(request.data) if request.data is not None else None
        return BytesIO(json.dumps(self.handle(request.get_method(), request.selector, payload)).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--no-cache-prompt", action="store_true")
    parser.add_argument("--slots", type=int, default=1)
    args = parser.parse_args()
    mock = MockLlama(cache=not args.no_cache_prompt, slots=args.slots)

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            size = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(size)) if size else None
                reply = mock.handle(self.command, self.path, payload)
            except (KeyError, ValueError):
                self.send_error(400, "Unknown mock route or invalid payload")
                return
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = respond
        do_POST = respond

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
