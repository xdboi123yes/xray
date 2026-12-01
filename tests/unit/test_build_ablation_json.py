"""`build_ablation_json.py` refuses an NIH row that was evaluated without an ECE."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ablation_spec import get_spec
from scripts.build_ablation_json import compile_ablations


def _write_result(root: Path, ablation_id: str, metrics: dict[str, float]) -> None:
    path = root / get_spec(ablation_id).result_json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metrics": metrics}), encoding="utf-8")


def test_an_nih_row_without_ece_stops_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_result(tmp_path, "A1", {"auc_roc": 0.92, "accuracy": 0.85, "ece": 0.05})
    _write_result(tmp_path, "A13", {"auc_roc": 0.93, "accuracy": 0.87})

    with pytest.raises(ValueError, match="A13"):
        compile_ablations()

    assert not (tmp_path / "outputs/results/ablation.json").exists()


def test_rows_with_ece_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_result(tmp_path, "A1", {"auc_roc": 0.92, "accuracy": 0.85, "ece": 0.05})
    _write_result(tmp_path, "A14", {"auc_roc": 0.71, "accuracy": 0.44, "ece": 0.42})

    assert compile_ablations() == 2

    rows = {r["ablation_id"]: r for r in json.loads((tmp_path / "outputs/results/ablation.json").read_text())}
    assert rows["A1"]["metrics"]["ece"] == 0.05
