"""The tiered evaluator records the pooled ECE and the per-image probabilities behind it."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from tcrp.evaluation.provenance import read_source_sidecar

from scripts.evaluate_tiered import write_results


def test_smoke_result_records_15_bin_ece_and_its_per_image_probabilities(tmp_path: Path) -> None:
    source = {"script": "scripts/evaluate_tiered.py", "probabilities": "Tier 2 temperature-scaled"}

    json_path = write_results(
        tmp_path,
        "A13_smoke",
        image_ids=["a.png", "b.png", "c.png", "d.png"],
        y_true=[1, 0, 1, 0],
        y_probs=[0.95, 0.05, 0.85, 0.70],
        tiers=[1, 1, 2, 2],
        summary={"percent_tier2": 50.0},
        source=source,
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    # Worked example, 15 equal-width bins on max(p, 1 - p):
    # {0.95, 0.95} all correct -> 0.5 * 0.05; {0.85} correct -> 0.25 * 0.15; {0.70} wrong -> 0.25 * 0.70.
    assert payload["metrics"]["ece"] == pytest.approx(0.2375)
    assert payload["metrics"]["accuracy"] == pytest.approx(0.75)
    # Brier on the same example: (0.05^2 + 0.05^2 + 0.15^2 + 0.70^2) / 4.
    assert payload["metrics"]["brier"] == pytest.approx(0.129375)
    # The same calibration set as the evaluate_ablation.py rows of Table 4.
    for key in ("nll", "ece_class0", "ece_class1", "classwise_ece", "calibration_slope",
                "calibration_intercept"):
        assert key in payload["metrics"], key
    assert payload["percent_tier2"] == 50.0
    assert payload["source"] == source

    predictions_path = tmp_path / payload["predictions"]
    frame = pd.read_csv(predictions_path)
    assert frame["image_id"].tolist() == ["a.png", "b.png", "c.png", "d.png"]
    assert frame["y_true"].tolist() == [1, 0, 1, 0]
    assert frame["tier"].tolist() == [1, 1, 2, 2]
    assert frame["tiered_prob"].tolist() == pytest.approx([0.95, 0.05, 0.85, 0.70])
    assert read_source_sidecar(predictions_path) == source
