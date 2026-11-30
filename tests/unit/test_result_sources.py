"""Result files record how they were produced (inputs, routing, passes, probability type)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tcrp.evaluation.provenance import (
    read_source_sidecar,
    result_source,
    source_sidecar_path,
    write_source_sidecar,
)

import scripts.evaluate_ablation as ea


def test_csv_result_gets_a_sidecar_next_to_it(tmp_path: Path) -> None:
    result = tmp_path / "tiered_predictions.csv"
    result.write_text("image_id,y_true\n", encoding="utf-8")
    source = result_source("scripts/export_predictions.py", [], routing={"mode": "static"})

    sidecar = write_source_sidecar(result, source)

    assert sidecar == tmp_path / "tiered_predictions.csv.source.json"
    assert sidecar == source_sidecar_path(result)
    assert read_source_sidecar(result) == source


def test_result_source_carries_each_input_sidecar_forward(tmp_path: Path) -> None:
    predictions = tmp_path / "tiered_predictions.csv"
    predictions.write_text("image_id,y_true\n", encoding="utf-8")
    upstream = result_source(
        "scripts/export_predictions.py",
        [],
        routing={"mode": "static", "tau": 0.75},
        probabilities="tiered_prob raw; prob_cal temperature-scaled (T=1.800)",
    )
    write_source_sidecar(predictions, upstream)
    bare_input = tmp_path / "val.csv"

    source = result_source("scripts/revision_experiments.py", [predictions, bare_input])

    assert source["script"] == "scripts/revision_experiments.py"
    assert source["inputs"] == [
        {"path": str(predictions), "source": upstream},
        {"path": str(bare_input), "source": None},
    ]


def test_missing_sidecar_reads_as_none(tmp_path: Path) -> None:
    assert read_source_sidecar(tmp_path / "statistical_comparison.csv") is None


def test_routing_threshold_comes_from_the_tier1_youden_file_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threshold_file = tmp_path / "tier1_mobilenet_threshold.json"
    threshold_file.write_text(json.dumps({"optimal_threshold": 0.548}), encoding="utf-8")
    monkeypatch.setattr(ea, "TIER1_THRESHOLD_PATH", str(threshold_file))

    assert ea.resolve_routing_threshold(0.75) == (0.548, "tier1_validation_youden")


def test_routing_threshold_falls_back_to_config_without_the_youden_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ea, "TIER1_THRESHOLD_PATH", str(tmp_path / "absent.json"))

    assert ea.resolve_routing_threshold(0.75) == (0.75, "config")
