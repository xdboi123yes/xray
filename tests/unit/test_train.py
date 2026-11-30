"""config.yaml holds the hyperparameters of every checkpoint the paper reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tcrp.config import get_settings

from scripts.train import training_config

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDED = json.loads((REPO_ROOT / "outputs/provenance/stage1_training_summary.json").read_text(encoding="utf-8"))
# Stage 1 summary step name for each config.yaml run.
STEP_OF_RUN = {
    "tier1": "train_tier1",
    "tier2_efficientnet": "train_tier2_efficientnet",
    "tier2_ark_plus": "train_tier2_arkplus",
    "A8": "ablation_A8",
    "A9": "ablation_A9",
    "A11": "ablation_A11",
    "A12": "ablation_A12",
    "A15": "ablation_A15",
}


def test_config_lists_exactly_the_recorded_runs() -> None:
    assert set(get_settings().runs) == set(STEP_OF_RUN)


@pytest.mark.parametrize("run", sorted(STEP_OF_RUN))
def test_each_run_resolves_to_its_recorded_hyperparameters(run: str) -> None:
    recorded = RECORDED["models"][STEP_OF_RUN[run]]

    cfg = training_config(get_settings(), run)

    assert {
        "backbone": cfg.backbone,
        "run_name": cfg.run_name,
        "batch_size": cfg.batch_size,
        "lr_backbone": cfg.lr_backbone,
        "lr_head": cfg.lr_head,
        "epochs_configured": cfg.epochs,
        "early_stopping_patience": cfg.early_stopping_patience,
        "seed": cfg.seed,
        "use_synthetic": cfg.use_synthetic,
        "use_classical_augmentation": cfg.use_classical_augmentation,
        "use_mixup_cutmix": cfg.use_mixup_cutmix,
    } == {key: recorded[key] for key in (
        "backbone", "run_name", "batch_size", "lr_backbone", "lr_head", "epochs_configured",
        "early_stopping_patience", "seed", "use_synthetic", "use_classical_augmentation", "use_mixup_cutmix",
    )}


def test_unknown_run_names_the_configured_ones() -> None:
    with pytest.raises(KeyError, match="tier1"):
        training_config(get_settings(), "tier3")
