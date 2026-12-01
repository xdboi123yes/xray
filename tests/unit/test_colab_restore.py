"""`scripts/colab_restore.sh` argument parsing (the copy itself needs a Colab VM)."""

from __future__ import annotations

import subprocess
from pathlib import Path

RESTORE = Path(__file__).resolve().parents[2] / "scripts" / "colab_restore.sh"


def _restore(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(RESTORE), *args], capture_output=True, text=True, timeout=30)


def test_skip_flags_combine_and_leave_the_drive_path_positional(tmp_path: Path) -> None:
    drive = tmp_path / "no_drive_here"

    result = _restore(str(tmp_path / "repo"), str(drive), "--no-chexpert", "--no-nih")

    assert result.returncode == 1
    assert f"Drive tree {drive} missing" in result.stderr


def test_flags_may_come_first(tmp_path: Path) -> None:
    drive = tmp_path / "no_drive_here"

    result = _restore("--no-chexpert", str(tmp_path / "repo"), str(drive))

    assert f"Drive tree {drive} missing" in result.stderr


def test_unknown_flag_is_rejected() -> None:
    result = _restore("--no-cheexpert")

    assert result.returncode == 2
    assert "unknown flag --no-cheexpert" in result.stderr
