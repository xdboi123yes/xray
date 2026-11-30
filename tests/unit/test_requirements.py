"""requirements.txt is the one dependency list, and it matches what the code imports."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = REPO_ROOT / "requirements.txt"
# Import name -> distribution name, where they differ.
DISTRIBUTION = {
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "pytorch_grad_cam": "grad-cam",
    "pydantic_settings": "pydantic-settings",
    "pytorch_fid": "pytorch-fid",
    "mlflow": "mlflow-skinny",
}
# Installed with another listed distribution (torch, diffusers) or by Colab itself.
INDIRECT = {"google", "huggingface_hub", "importlinter"}
LOCAL = {"tcrp", "scripts", "tests", "ablation_spec"}
# Declared but never imported: CLI tools, and runtime backends diffusers loads by name.
NOT_IMPORTED = {"pytest-cov", "ruff", "mypy", "import-linter", "pre-commit", "kaggle", "transformers",
         "accelerate", "safetensors"}


def _declared() -> set[str]:
    names = set()
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)", line.split("#", 1)[0].strip())
        if match:
            names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
    return names


def _imported() -> set[str]:
    modules = set()
    for folder in ("src", "scripts", "tests"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    modules |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    modules.add(node.module.split(".")[0])
    third_party = modules - set(sys.stdlib_module_names) - LOCAL - INDIRECT
    return {DISTRIBUTION.get(m, m).replace("_", "-").lower() for m in third_party}


def test_the_repository_has_one_requirements_file() -> None:
    assert sorted(p.name for p in REPO_ROOT.glob("requirements*.txt")) == ["requirements.txt"]


def test_every_imported_package_is_declared_and_every_declared_one_is_used() -> None:
    declared, imported = _declared(), _imported()
    assert sorted(imported - declared) == []
    assert sorted(declared - imported - NOT_IMPORTED) == []


def test_requirements_resolve_on_python_313_linux() -> None:
    uv = shutil.which("uv")
    if uv is None:
        return
    result = subprocess.run(
        [uv, "pip", "compile", "--python-version", "3.13", "--python-platform", "x86_64-unknown-linux-gnu",
         "--no-header", "--quiet", str(REQUIREMENTS)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
