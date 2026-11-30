"""The git commit a run executes from, recorded in every provenance manifest."""

from __future__ import annotations

import subprocess


def head_commit() -> str:
    """Return the checked-out commit SHA, or ``"unknown"`` outside a git checkout."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    commit = res.stdout.strip()
    return commit if res.returncode == 0 and commit else "unknown"
