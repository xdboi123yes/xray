"""Seeded Stage 2 inference: MC Dropout masks and TTA views repeat exactly for one seed."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from tcrp.config import EvaluationSettings
from tcrp.evaluation.provenance import result_source
from tcrp.evaluation.seeding import add_seed_argument, seed_everything
from tcrp.models.base import BaseClassifier

import scripts.evaluate_ablation as ea


class _TinyDropoutNet(BaseClassifier):
    """Spatially sensitive tiny classifier so both dropout and TTA change its output."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(3 * 8 * 8, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.head(x)
        return logits


def _tier2_probs(model: _TinyDropoutNet, image: torch.Tensor, seed: int) -> torch.Tensor:
    seed_everything(seed)
    mean_probs, _, _, _ = model.mc_tta_forward_decomposed(image, T=5, n_augments=4)
    return mean_probs


@pytest.fixture
def image() -> torch.Tensor:
    return torch.linspace(0.0, 1.0, 3 * 8 * 8).reshape(1, 3, 8, 8)


def test_same_seed_repeats_tier2_probabilities_exactly(image: torch.Tensor) -> None:
    model = _TinyDropoutNet()

    first = _tier2_probs(model, image, seed=7)
    torch.rand(100)  # unrelated draws between runs must not leak into the next run
    second = _tier2_probs(model, image, seed=7)

    assert torch.equal(first, second)


def test_different_seeds_give_different_tier2_probabilities(image: torch.Tensor) -> None:
    model = _TinyDropoutNet()

    assert not torch.equal(_tier2_probs(model, image, seed=7), _tier2_probs(model, image, seed=8))


def test_batched_ablation_path_repeats_for_the_same_seed(image: torch.Tensor) -> None:
    model = _TinyDropoutNet()
    cfg = ea.EvalConfig(micro_batch=4, amp=False)

    def run(seed: int) -> torch.Tensor:
        seed_everything(seed)
        mean, _, _, _ = ea.predict_probs_uncertain_decomposed(
            model, image.repeat(2, 1, 1, 1), mc_passes=5, tta_passes=4, cfg=cfg, device=torch.device("cpu")
        )
        return mean

    assert torch.equal(run(3), run(3))
    assert not torch.equal(run(3), run(4))


def test_seed_everything_seeds_python_and_numpy_too() -> None:
    seed_everything(11)
    first = (random.random(), float(np.random.rand()))
    seed_everything(11)
    assert (random.random(), float(np.random.rand())) == first


def test_seed_defaults_to_the_evaluation_config_and_the_cli_overrides_it() -> None:
    parser = argparse.ArgumentParser()
    add_seed_argument(parser, default=EvaluationSettings().seed)

    assert parser.parse_args([]).seed == EvaluationSettings().seed
    assert parser.parse_args(["--seed", "5"]).seed == 5


def test_result_source_records_the_seed() -> None:
    assert result_source("scripts/evaluate_tiered.py", [], seed=42)["seed"] == 42


@pytest.mark.parametrize(
    "script",
    ["evaluate_tiered.py", "evaluate_chexpert.py", "evaluate_ablation.py", "export_predictions.py",
     "benchmark_latency.py"],
)
def test_every_stage2_evaluator_takes_a_seed_and_applies_it(script: str) -> None:
    source = (Path(__file__).resolve().parents[2] / "scripts" / script).read_text(encoding="utf-8")
    assert "add_seed_argument(parser" in source
    assert "seed_everything(" in source
