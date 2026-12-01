"""The tiered evaluator records the pooled ECE and the per-image probabilities behind it."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from tcrp.evaluation.provenance import check_result_files, read_source_sidecar
from tcrp.uncertainty.conformal import ConformalPredictor

import scripts.evaluate_ablation as ea
from scripts.evaluate_tiered import run_cascade, write_results

PER_IMAGE_COLUMNS = [
    "image_id", "y_true", "tier1_prob", "escalated", "tier2_prob_raw", "tier2_prob_cal",
    "tiered_prob", "conformal_set", "mc_var", "tta_var", "deferred",
]


def _records(tiered_prob: list[float], escalated: list[bool]) -> pd.DataFrame:
    n = len(tiered_prob)
    return pd.DataFrame(
        {
            "image_id": ["a.png", "b.png", "c.png", "d.png"][:n],
            "y_true": [1, 0, 1, 0][:n],
            "tier1_prob": [0.95, 0.05, 0.6, 0.45][:n],
            "escalated": escalated,
            "tier2_prob_raw": [p if e else math.nan for p, e in zip(tiered_prob, escalated, strict=False)],
            "tier2_prob_cal": [p if e else math.nan for p, e in zip(tiered_prob, escalated, strict=False)],
            "tiered_prob": tiered_prob,
            "conformal_set": ["Pneumothorax" if e else None for e in escalated],
            "mc_var": [0.01 if e else math.nan for e in escalated],
            "tta_var": [0.02 if e else math.nan for e in escalated],
            "deferred": [False, False, False, True][:n],
        }
    )


def test_smoke_result_records_15_bin_ece_and_its_per_image_probabilities(tmp_path: Path) -> None:
    source = {"script": "scripts/evaluate_tiered.py", "probabilities": "Tier 2 temperature-scaled"}

    json_path = write_results(
        tmp_path,
        "A13_smoke",
        records=_records([0.95, 0.05, 0.85, 0.70], escalated=[False, False, True, True]),
        summary={"temperature_val_fitted": 1.6},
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
    assert payload["flagged_for_review_rate"] == 0.25
    assert payload["temperature_val_fitted"] == 1.6
    assert payload["source"] == source

    predictions_path = tmp_path / payload["predictions"]
    frame = pd.read_csv(predictions_path)
    assert frame["image_id"].tolist() == ["a.png", "b.png", "c.png", "d.png"]
    assert frame["y_true"].tolist() == [1, 0, 1, 0]
    assert frame["escalated"].tolist() == [False, False, True, True]
    assert frame["tiered_prob"].tolist() == pytest.approx([0.95, 0.05, 0.85, 0.70])
    assert read_source_sidecar(predictions_path) == source
    assert check_result_files([json_path, predictions_path]) == []


class _TinyNet(torch.nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Dropout(p=0.3), torch.nn.Linear(3 * 8 * 8, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.head(x)
        return logits


class _Images(torch.utils.data.Dataset):
    def __init__(self, n: int) -> None:
        generator = torch.Generator().manual_seed(5)
        self.images = [torch.randn(3, 8, 8, generator=generator) * (0.1 + i / 4) for i in range(n)]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, str]:
        return self.images[i], i % 2, f"{i:08d}_000.png"


def test_smoke_run_writes_every_column_the_single_pass_analyses_need(tmp_path: Path) -> None:
    cp = ConformalPredictor(alpha=0.05)
    cp.q_hat = 0.6
    records = run_cascade(
        _TinyNet(1).eval(), _TinyNet(2).eval(), _Images(12), tau0=0.75, window=4, delta=0.05,
        mc_passes=3, tta_passes=2, temperature=1.6, cp=cp,
        cfg=ea.EvalConfig(batch_size=4, micro_batch=8, amp=False, num_workers=0),
        device=torch.device("cpu"),
    )
    json_path = write_results(tmp_path, "A13_smoke", records=records, summary={},
                              source={"script": "scripts/evaluate_tiered.py"})

    predictions_path = tmp_path / json.loads(json_path.read_text())["predictions"]
    assert check_result_files([json_path, predictions_path]) == []
    frame = pd.read_csv(predictions_path)
    assert frame.columns.tolist() == PER_IMAGE_COLUMNS
    assert len(frame) == 12
    escalated, kept = frame[frame["escalated"]], frame[~frame["escalated"]]
    assert len(escalated) > 0 and len(kept) > 0
    tier2_columns = ["tier2_prob_raw", "tier2_prob_cal", "mc_var", "tta_var", "conformal_set"]
    assert escalated[tier2_columns].notna().all().all()
    assert kept[tier2_columns].isna().all().all()
    assert (escalated["tiered_prob"] == escalated["tier2_prob_cal"]).all()
    assert (kept["tiered_prob"] == kept["tier1_prob"]).all()
    assert not kept["deferred"].any()
    assert set("|".join(escalated["conformal_set"]).split("|")) <= {"No Finding", "Pneumothorax"}
    probabilities = frame[["tier1_prob", "tier2_prob_raw", "tier2_prob_cal", "tiered_prob"]]
    assert (probabilities.isna() | probabilities.ge(0.0) & probabilities.le(1.0)).all().all()
