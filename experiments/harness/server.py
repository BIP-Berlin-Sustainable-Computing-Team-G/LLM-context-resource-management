"""Manage a pinned, dedicated one-slot llama-server process."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError

from experiments.harness.llama_client import LlamaClient
from experiments.harness.records import sha256


SLOT_DIRECTORY = Path("scratch/llama-slots")


@dataclass(frozen=True)
class ServerConfig:
    binary: str
    model_path: str
    model_sha256: str
    build: int
    port: int
    flags: tuple[str, ...]
    cache_on_flags: tuple[str, ...]
    cache_off_flags: tuple[str, ...]
    startup_seconds: float = 180
    request_seconds: float = 300
    slots: int = 1

    @classmethod
    def from_dict(cls, config):
        config = dict(config)
        for key in ("flags", "cache_on_flags", "cache_off_flags"):
            config[key] = tuple(config[key])
        instance = cls(**config)
        if instance.cache_on_flags or instance.cache_off_flags != ("--no-cache-prompt",):
            raise ValueError("Cache configurations must be default vs --no-cache-prompt")
        if any(flag.split("=")[0] in {
            "-m", "--model", "-hf", "--hf-repo", "--host", "--port", "-np", "--parallel",
            "--cache-prompt", "--no-cache-prompt", "--no-slots",
        } for flag in instance.flags):
            raise ValueError("Model, host, port, slot and prompt-cache flags are managed by the harness")
        return instance

    def verify(self):
        model = Path(self.model_path).expanduser().resolve()
        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.model_sha256):
            raise ValueError("Set server.model_sha256 to the expected SHA256 of the local GGUF")
        if not model.is_file():
            raise FileNotFoundError(f"Local model missing: {model}")
        digest = sha256(model)
        if digest != self.model_sha256.lower():
            raise ValueError(f"Model SHA256 mismatch: {model} is {digest}")
        version = subprocess.check_output(
            [str(Path(self.binary).expanduser()), "--version"], stderr=subprocess.STDOUT,
            text=True, timeout=30,
        ).strip()
        if not re.search(rf"\b(?:build\s+|version:\s*){self.build}\b", version):
            raise ValueError(f"Expected llama-server build {self.build}, got {version}")
        return {"model_path": str(model), "model_sha256": digest, "llama_version": version}

    def command(self, cache, verified, dry_run):
        if dry_run:
            argv = [sys.executable, "-m", "experiments.harness.tests.mock_llama_server"]
            if self.slots != 1:
                argv += ["--slots", str(self.slots)]
        else:
            argv = [
                str(Path(self.binary).expanduser()), "--host", "127.0.0.1",
                "-m", verified["model_path"], "-np", str(self.slots), "--offline",
                "--slot-save-path", str(SLOT_DIRECTORY.resolve()), *self.flags,
            ]
        return [*argv, "--port", str(self.port), *(self.cache_on_flags if cache else self.cache_off_flags)]


@contextmanager
def running_server(config, cache, verified=None, *, dry_run=False):
    if not dry_run:
        SLOT_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    argv = config.command(cache, verified, dry_run)
    client = LlamaClient(f"http://127.0.0.1:{config.port}", config.request_seconds)
    try:
        client.request("/health", timeout=0.5)
    except URLError as error:
        if not isinstance(error.reason, ConnectionRefusedError):
            raise RuntimeError(f"Port {config.port} is already in use or unavailable") from error
    else:
        raise RuntimeError(f"Port {config.port} already serves requests")
    # llama.cpp environment arguments could silently override the default arm.
    env = {key: val for key, val in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + config.startup_seconds
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if client.health():
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.1)
            else:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 4000))
                raise RuntimeError(f"llama-server startup failed:\n{log.read().decode(errors='replace')}")
            props = client.props()
            if props.get("total_slots") != config.slots:
                raise RuntimeError(f"Expected {config.slots} llama-server slot(s), got {props.get('total_slots')}")
            if not dry_run and Path(props.get("model_path", "")).resolve() != Path(verified["model_path"]):
                raise RuntimeError("llama-server /props did not confirm the pinned model")
            if props.get("modalities", {}).get("vision"):
                raise RuntimeError("Expected a text-only llama-server")
            if process.poll() is not None:
                raise RuntimeError("The launched llama-server exited during startup")
            yield client, {
                **(verified or {"model_path": None, "model_sha256": None, "llama_version": "mock"}),
                "server_command": argv,
                "server_props": props,
                "cache_enabled": "--no-cache-prompt" not in argv,
            }
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
