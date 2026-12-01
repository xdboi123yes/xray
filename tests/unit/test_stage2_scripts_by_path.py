"""Every Stage 2 script imports when the runner calls it by path (`python -u scripts/<name>.py`).

Calling a script by path puts ``scripts/`` on ``sys.path`` instead of the repo root, so a
top-level ``from scripts.x import y`` fails there while module imports in other tests pass.
Each script loads in its own interpreter, so one script's ``sys.path`` fix cannot hide another's.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_stage2 import build_stage2_plan

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE2_SCRIPTS = sorted(
    {arg for step in build_stage2_plan(python="python") for arg in step.argv if arg.endswith(".py")}
)

# Mirrors `python scripts/<name>.py`: sys.path[0] is the script's folder, not the working
# directory. Loading under a non-__main__ name runs the top-level imports but not main().
_PROBE = """
import importlib.util, os, sys
script = os.path.abspath(sys.argv[1])
sys.path[0] = os.path.dirname(script)
spec = importlib.util.spec_from_file_location("stage2_probe", script)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
spec.loader.exec_module(module)
"""


def test_the_plan_names_stage2_scripts():
    assert "scripts/build_figures.py" in STAGE2_SCRIPTS


@pytest.mark.parametrize("script", STAGE2_SCRIPTS)
def test_stage2_script_imports_when_run_by_path(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-2000:]
