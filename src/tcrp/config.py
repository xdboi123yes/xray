"""Type-safe configuration loader and mock-data integrity guard for TCR-P.

Loads the repository's ``config.yaml``; ``XRAY_<SECTION>__<KEY>`` environment variables and
explicit keyword arguments override it.
Also hosts :func:`guard_mock` so placeholder data can never silently enter a
real research run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOW_MOCK_ENV = "XRAY_ALLOW_MOCK"


def mock_allowed() -> bool:
    """Return True only when ``XRAY_ALLOW_MOCK=1`` is set in the environment."""
    return os.getenv(ALLOW_MOCK_ENV) == "1"


def guard_mock(context: str) -> None:
    """Raise unless placeholder/mock data is explicitly permitted.

    Args:
        context: Human-readable description of the missing real input.

    Raises:
        RuntimeError: If ``XRAY_ALLOW_MOCK`` is not ``"1"``.
    """
    if not mock_allowed():
        raise RuntimeError(
            f"{context}: refusing to fabricate placeholder data in a real run "
            f"(a real input is probably missing). Set {ALLOW_MOCK_ENV}=1 to "
            f"explicitly allow mock/dry-run data."
        )


class ModelSettings(BaseModel):
    """Configuration parameters for Tier 1, Tier 2, routing, and uncertainty passes."""

    tier1_backbone: str = "mobilenet_v2"
    tier2_backbone: str = "efficientnet_b4"
    confidence_threshold: float = 0.75
    threshold_window_size: int = 50
    threshold_delta: float = 0.05
    mc_dropout_passes: int = 20
    tta_passes: int = 10


class TrainingSettings(BaseModel):
    """Hyperparameters for model training loops."""

    batch_size: int = 32
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    epochs: int = 50
    early_stopping_patience: int = 7
    seed: int = 42
    num_workers: int = 8


class RunSettings(BaseModel):
    """One training run; fields left unset fall back to :class:`TrainingSettings`."""

    backbone: str
    run_name: str
    checkpoint: str | None = None
    batch_size: int | None = None
    lr_backbone: float | None = None
    lr_head: float | None = None
    epochs: int | None = None
    early_stopping_patience: int | None = None
    use_synthetic: bool = True
    use_classical_augmentation: bool = True
    use_mixup_cutmix: bool = False


class DataSettings(BaseModel):
    """Dataset split ratios, image resolution, and augmentation policy."""

    image_size: int = 224
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    max_ratio: int = 5
    calibration_fraction: float = 0.30
    synthetic_augmentation: bool = True


class AugmentationSettings(BaseModel):
    """Stable Diffusion and FID gate settings for Synthetic Augmentation Batches."""

    seed_scope: str = "all"
    batch_size: int = 200
    num_variations: int = 3
    strength: float = 0.15
    fid_threshold: float = 50.0
    sd_num_inference_steps: int = 50
    sd_guidance_scale: float = 7.5


class EvaluationSettings(BaseModel):
    """Settings for split-conformal calibration, temperature scaling and seeded inference."""

    conformal_coverage: float = 0.95
    ece_bins: int = 15
    seed: int = 42


class PathSettings(BaseModel):
    """Filesystem paths for datasets, checkpoints, results, and paper figures."""

    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    data_synthetic: str = "data/synthetic"
    image_dir: str = "data/raw/images"
    models: str = "outputs/models"
    results: str = "outputs/results"
    figures: str = "outputs/figures"
    logs: str = "logs"


def _config_path() -> Path:
    """Locate ``config.yaml`` at the repository root, else in the working directory."""
    repo_candidate = Path(__file__).resolve().parents[2] / "config.yaml"
    return repo_candidate if repo_candidate.is_file() else Path.cwd() / "config.yaml"


class Settings(BaseSettings):
    """Top-level settings: ``config.yaml``, then ``XRAY_`` env vars, then explicit kwargs."""

    model: ModelSettings = ModelSettings()
    training: TrainingSettings = TrainingSettings()
    runs: dict[str, RunSettings] = {}
    data: DataSettings = DataSettings()
    augmentation: AugmentationSettings = AugmentationSettings()
    evaluation: EvaluationSettings = EvaluationSettings()
    paths: PathSettings = PathSettings()

    model_config = SettingsConfigDict(
        env_prefix="XRAY_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    def __init__(self, **values: Any) -> None:
        """Load ``config.yaml`` and merge explicit keyword overrides section by section."""
        path = _config_path()
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
        config_dict: dict[str, Any] = loaded if isinstance(loaded, dict) else {}
        for section, override in values.items():
            current = config_dict.get(section)
            if isinstance(current, dict) and isinstance(override, dict):
                current.update(override)
            else:
                config_dict[section] = override
        super().__init__(**config_dict)


_settings = Settings()


def get_settings() -> Settings:
    """Return the global Settings singleton."""
    return _settings
