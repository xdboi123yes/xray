"""The batched A13 cascade routes and scores every image as the one-at-a-time TieredSystem did."""

from __future__ import annotations

import math

import pytest
import torch
from tcrp.models import TieredSystem
from tcrp.models.base import BaseClassifier
from tcrp.uncertainty.conformal import ConformalPredictor

import scripts.evaluate_ablation as ea
from scripts.evaluate_tiered import run_cascade

N_IMAGES = 24
CPU = torch.device("cpu")


class _LinearNet(BaseClassifier):
    """Deterministic tiny classifier (no dropout), so both paths must agree to rounding."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(2, 3 * 8 * 8, generator=generator) * 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = x.flatten(1) @ self.weight.T
        return logits


class _FixtureDataset(torch.utils.data.Dataset):
    """Fixed images whose Tier 1 confidences range from near 0.5 to near 1."""

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(123)
        scales = torch.linspace(0.05, 2.0, N_IMAGES)
        self.images = [torch.randn(3, 8, 8, generator=generator) * s for s in scales]
        self.labels = [i % 2 for i in range(N_IMAGES)]

    def __len__(self) -> int:
        return N_IMAGES

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, str]:
        return self.images[i], self.labels[i], f"{i:08d}_000.png"


def _conformal(q_hat: float) -> ConformalPredictor:
    cp = ConformalPredictor(alpha=0.05)
    cp.q_hat = q_hat
    return cp


def _old_route(tier1, tier2, dataset, *, tau0, window, delta, temperature, cp):
    system = TieredSystem(
        tier1,
        tier2,
        {"model": {"confidence_threshold": tau0, "threshold_window_size": window,
                   "threshold_delta": delta, "mc_dropout_passes": 1, "tta_passes": 1}},
        conformal_predictor=cp,
        temperature=temperature,
    )
    return [system.route(image.unsqueeze(0)) for image, _, _ in dataset]


@pytest.mark.parametrize("delta", [0.0, 0.05])
def test_batched_cascade_routes_scores_and_defers_like_the_one_at_a_time_system(delta: float) -> None:
    tier1, tier2 = _LinearNet(seed=1).eval(), _LinearNet(seed=2).eval()
    dataset = _FixtureDataset()
    tau0, window, temperature = 0.6, 4, 1.6
    cp = _conformal(q_hat=0.6)

    old = _old_route(tier1, tier2, dataset, tau0=tau0, window=window, delta=delta,
                     temperature=temperature, cp=cp)
    new = run_cascade(
        tier1, tier2, dataset, tau0=tau0, window=window, delta=delta, mc_passes=1, tta_passes=1,
        temperature=temperature, cp=cp, cfg=ea.EvalConfig(batch_size=5, micro_batch=8, amp=False,
                                                           num_workers=0),
        device=CPU,
    )

    old_tiers = [r.tier_used for r in old]
    # The fixture must exercise both tiers, or routing equality would prove nothing.
    assert 1 in old_tiers and 2 in old_tiers
    assert new["escalated"].tolist() == [t == 2 for t in old_tiers]
    assert new["image_id"].tolist() == [f"{i:08d}_000.png" for i in range(N_IMAGES)]
    assert new["y_true"].tolist() == dataset.labels
    old_prob1 = [r.confidence if r.prediction == "Pneumothorax" else 1.0 - r.confidence for r in old]
    # float32: the old path reports 1 - confidence for a No Finding prediction.
    assert new["tiered_prob"].tolist() == pytest.approx(old_prob1, abs=1e-5)
    assert new["deferred"].tolist() == [r.flagged_for_review for r in old]
    old_sets = ["|".join(r.conformal_set) if r.conformal_set else "" for r in old]
    assert new["conformal_set"].fillna("").tolist() == old_sets


def test_dynamic_threshold_moves_on_the_fixture() -> None:
    """Guard for the parametrised test: delta > 0 must route differently from delta = 0 here."""
    tier1, tier2 = _LinearNet(seed=1).eval(), _LinearNet(seed=2).eval()
    dataset = _FixtureDataset()
    common = dict(tau0=0.6, window=4, temperature=1.6, cp=_conformal(0.6))
    static = [r.tier_used for r in _old_route(tier1, tier2, dataset, delta=0.0, **common)]
    dynamic = [r.tier_used for r in _old_route(tier1, tier2, dataset, delta=0.05, **common)]
    assert static != dynamic


def test_tier2_raw_and_calibrated_probabilities_differ_only_by_the_temperature() -> None:
    tier1, tier2 = _LinearNet(seed=1).eval(), _LinearNet(seed=2).eval()
    frame = run_cascade(
        tier1, tier2, _FixtureDataset(), tau0=0.99, window=50, delta=0.0, mc_passes=1,
        tta_passes=1, temperature=2.0, cp=None,
        cfg=ea.EvalConfig(batch_size=5, micro_batch=8, amp=False, num_workers=0), device=CPU,
    )
    escalated = frame[frame["escalated"]]
    # Rows with p_raw within 1e-3 of 0 or 1 hold too few float32 digits for a logit check.
    resolvable = escalated[escalated["tier2_prob_raw"].between(1e-3, 1 - 1e-3)]
    assert len(resolvable) >= 3
    for raw, cal in zip(resolvable["tier2_prob_raw"], resolvable["tier2_prob_cal"], strict=True):
        # With one pass, logit(p_cal) = logit(p_raw) / T.
        assert math.log(cal / (1.0 - cal)) == pytest.approx(math.log(raw / (1.0 - raw)) / 2.0, abs=1e-3)
    kept = frame[~frame["escalated"]]
    assert kept["tier2_prob_raw"].isna().all() and kept["tier2_prob_cal"].isna().all()
