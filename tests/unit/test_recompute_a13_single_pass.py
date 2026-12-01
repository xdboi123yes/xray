"""Tables 5, 6 and 10 and Figure 3 recomputed for A13 from its per-image CSV, beside the published ones."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.recompute_a13_single_pass import recompute


def _a13_csv(path: Path, rows: list[tuple[int, float, bool, float, float]]) -> Path:
    """Rows of (y_true, tier1_prob, escalated, tier2_prob_raw, tier2_prob_cal)."""
    frame = pd.DataFrame(
        {
            "image_id": [f"{i // 2:08d}_{i % 2:03d}.png" for i in range(len(rows))],
            "y_true": [r[0] for r in rows],
            "tier1_prob": [r[1] for r in rows],
            "escalated": [r[2] for r in rows],
            "tier2_prob_raw": [r[3] if r[2] else math.nan for r in rows],
            "tier2_prob_cal": [r[4] if r[2] else math.nan for r in rows],
            "tiered_prob": [r[4] if r[2] else r[1] for r in rows],
            "conformal_set": ["Pneumothorax" if r[2] else None for r in rows],
            "mc_var": [0.001 if r[2] else math.nan for r in rows],
            "tta_var": [0.01 if r[2] else math.nan for r in rows],
            "deferred": [False] * len(rows),
        }
    )
    frame.to_csv(path, index=False)
    return path


def test_calibration_compares_raw_and_scaled_tier2_on_escalated_cases(tmp_path: Path) -> None:
    csv = _a13_csv(
        tmp_path / "A13_predictions.csv",
        [(1, 0.9, False, 0.0, 0.0), (0, 0.2, False, 0.0, 0.0), (1, 0.6, True, 0.8, 0.7),
         (0, 0.4, True, 0.4, 0.45)],
    )

    out = tmp_path / "a13_single_pass"
    recompute(csv, out, n_iterations=10)

    report = json.loads((out / "calibration_summary.json").read_text())
    # Before: Tier 1 kept + Tier 2 raw = (0.1^2 + 0.2^2 + 0.2^2 + 0.4^2) / 4.
    assert report["before_temperature_scaling"]["brier"] == pytest.approx(0.0625)
    # After: Tier 1 kept + Tier 2 temperature-scaled = (0.1^2 + 0.2^2 + 0.3^2 + 0.45^2) / 4.
    assert report["after_temperature_scaling"]["brier"] == pytest.approx(0.085625)
    assert (out / "reliability_diagram_15bin.png").exists()

    sweep = pd.read_csv(out / "clinical_threshold_sweep.csv").set_index("operating_point")
    # Thresholds apply to the A13 cascade probability: at 0.50 all four are called correctly.
    assert sweep.loc["Default (0.50)", "sensitivity"] == 1.0
    assert sweep.loc["Default (0.50)", "specificity"] == 1.0


def test_table5_compares_tier1_with_the_a13_cascade_patient_clustered(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(120):
        y = i % 3 == 0
        t1 = float(np.clip(rng.normal(0.65 if y else 0.35, 0.2), 0.01, 0.99))
        escalated = abs(t1 - 0.5) < 0.2
        cal = float(np.clip(rng.normal(0.75 if y else 0.25, 0.15), 0.01, 0.99))
        rows.append((int(y), t1, escalated, cal, cal))
    csv = _a13_csv(tmp_path / "A13_predictions.csv", rows)

    out = tmp_path / "a13_single_pass"
    recompute(csv, out, n_iterations=50, seed=1)

    table = pd.read_csv(out / "statistical_comparison.csv")
    assert set(table["Comparison"]) == {"MobileNetV2 (T1) vs Tiered System"}
    assert table["Metric"].tolist() == ["AUC", "ACCURACY", "SENSITIVITY", "SPECIFICITY", "F1"]
    assert (table["Resampling_Unit"] == "patient-clustered").all()
    frame = pd.read_csv(csv)
    expected_accuracy = float(((frame["tiered_prob"] >= 0.5) == frame["y_true"]).mean())
    assert table.set_index("Metric").loc["ACCURACY", "Model2_Score"] == pytest.approx(expected_accuracy)


def test_recompute_refuses_to_write_over_the_published_results(tmp_path: Path) -> None:
    csv = _a13_csv(tmp_path / "A13_predictions.csv", [(1, 0.9, False, 0.0, 0.0), (0, 0.4, True, 0.3, 0.35)])

    with pytest.raises(SystemExit, match="published"):
        recompute(csv, Path("outputs/results"), n_iterations=0)
