"""Tests that the vectorised ablation evaluator never emits non-finite probabilities."""

from __future__ import annotations

import contextlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import scripts.evaluate_ablation as ea


class _OverflowsUnderAutocast(torch.nn.Module):
    """Returns inf logits inside the (simulated) fp16 context, finite logits in fp32."""

    def __init__(self) -> None:
        super().__init__()
        self.in_fp16 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([x.mean(dim=(1, 2, 3)), -x.mean(dim=(1, 2, 3))], dim=1)
        return torch.full_like(logits, float("inf")) if self.in_fp16 else logits


def _simulated_amp(model: _OverflowsUnderAutocast):
    @contextlib.contextmanager
    def ctx(_cfg, _device):
        model.in_fp16 = True
        try:
            yield
        finally:
            model.in_fp16 = False

    return ctx


def test_mc_tta_retries_overflowing_fp16_micro_batches_in_fp32(monkeypatch):
    model = _OverflowsUnderAutocast()
    monkeypatch.setattr(ea, "_forward_ctx", _simulated_amp(model))
    cfg = ea.EvalConfig(micro_batch=8, amp=True)
    mean, total, epi, tta = ea.predict_probs_uncertain_decomposed(
        model, torch.rand(4, 3, 8, 8), mc_passes=2, tta_passes=2, cfg=cfg, device=torch.device("cpu")
    )
    assert torch.isfinite(mean).all() and torch.isfinite(total).all()
    assert torch.allclose(mean.sum(dim=1), torch.ones(4))


def test_plain_forward_retries_overflowing_fp16_in_fp32(monkeypatch):
    model = _OverflowsUnderAutocast()
    monkeypatch.setattr(ea, "_forward_ctx", _simulated_amp(model))
    probs = ea.predict_probs_plain(model, torch.rand(3, 3, 8, 8), ea.EvalConfig(amp=True), torch.device("cpu"))
    assert torch.isfinite(probs).all()


def test_non_finite_probabilities_are_refused():
    with pytest.raises(ValueError, match="non-finite"):
        ea.assert_finite_probs([0.2, float("nan"), 0.9], "A9")
