"""Publish complete, immutable raw records and capture reproducibility metadata."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def command_output(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def experiment_git_dirty(root="."):
    return bool(command_output(
        "git", "-C", str(root), "status", "--porcelain", "--", ".",
        ":(exclude)experiments/results", ":(glob,exclude)figures/*/**", ":(exclude)report",
    ))


def environment():
    return {
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "git_dirty": experiment_git_dirty(),
        "macos_version": platform.mac_ver()[0] or None,
        "macos_build": command_output("sw_vers", "-buildVersion"),
        "architecture": platform.machine(),
        "chip": command_output("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": command_output("sysctl", "-n", "hw.memsize"),
        "power_state": command_output("pmset", "-g", "batt"),
        "power_mode": command_output("pmset", "-g", "custom"),
        "python": platform.python_version(),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    }


def write_json(path, payload):
    """Publish with an exclusive hard link so readers never see partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as temp:
        json.dump(payload, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
        os.chmod(temp.name, 0o444)
        os.link(temp.name, path)
    return path
