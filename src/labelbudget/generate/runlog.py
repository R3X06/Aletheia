"""Run directories and the provenance required by PLAN.md rules 5 and 6."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_state(cwd: Path) -> dict[str, Any]:
    """Current commit, and whether uncommitted changes were present."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def new_run_dir(root: Path, name: str) -> Path:
    """Create a fresh directory. Fails rather than reusing an existing run."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{stamp}-{name}-{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: Any) -> None:  # noqa: ANN401 - any JSON value
    """Write a new file. Mode "x" refuses to overwrite saved output."""
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
