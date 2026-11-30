"""notebooks/reproduce_on_colab.ipynb drives the pipeline scripts and nothing else."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "reproduce_on_colab.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
CODE = ["".join(c["source"]) for c in CELLS if c["cell_type"] == "code"]


def test_notebook_is_the_only_one_and_ships_without_outputs() -> None:
    assert [p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")] == [NOTEBOOK.name]
    assert all(not c.get("outputs") for c in CELLS if c["cell_type"] == "code")


def test_every_code_cell_is_valid_python() -> None:
    for source in CODE:
        ast.parse(source)


def test_every_script_it_calls_exists() -> None:
    source = "\n".join(CODE)
    modules = set(re.findall(r'"scripts\.(\w+)"', source)) | set(re.findall(r"from scripts\.(\w+) import", source))
    assert {"preprocess", "release_assets", "run_stage1", "run_stage2", "ablation_spec"} <= modules
    assert all((REPO_ROOT / "scripts" / f"{m}.py").is_file() for m in modules)


def test_install_keeps_colabs_cuda_builds() -> None:
    install = next(src for src in CODE if "requirements.txt" in src)
    assert '"-c", "/tmp/colab-constraints.txt"' in install
    assert all(pkg in install for pkg in ('"torch"', '"torchvision"', '"numpy"'))
