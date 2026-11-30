"""Selective-classification reference for the single-pass cascade (Section 5.2, "Where escalation helps").

Reads ``outputs/results/tiered_predictions.csv`` (static tau = 0.75, Tier 2 single pass, raw
probabilities) and compares, at the cascade's own deferral rate, Tier 1 abstaining on the
radiographs the cascade escalates with the cascade answering them through Tier 2. No GPU needed.
Writes ``outputs/results/selective_comparison.json``: the per-image CSV stays local (it carries
NIH patient metadata), so CI checks the manuscript against this summary instead.

    python -m scripts.selective_comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from tcrp.evaluation.provenance import compute_file_sha256, result_source

PREDICTIONS = Path("outputs/results/tiered_predictions.csv")
OUTPUT = Path("outputs/results/selective_comparison.json")
THRESHOLD = 0.5


def _correct(prob: float, label: int) -> bool:
    return (prob >= THRESHOLD) == (label == 1)


def _share(hits: list[bool]) -> float:
    if not hits:
        raise ValueError("empty subset: the comparison is undefined")
    return sum(hits) / len(hits)


def compare(rows: list[dict[str, str]]) -> dict[str, float | int]:
    """Accuracy, sensitivity, and specificity of Tier 1, Tier 2, and the cascade on the splits it routes."""
    if not rows:
        raise ValueError("no predictions")
    label = [int(r["y_true"]) for r in rows]
    tier1 = [float(r["tier1_prob"]) for r in rows]
    tier2 = [float(r["tier2_prob"]) for r in rows]
    cascade = [float(r["tiered_prob"]) for r in rows]
    escalated = [r["escalated"] == "True" for r in rows]
    idx = range(len(rows))
    esc = [i for i in idx if escalated[i]]
    kept = [i for i in idx if not escalated[i]]

    def acc(probs: list[float], subset: list[int]) -> float:
        return _share([_correct(probs[i], label[i]) for i in subset])

    def rate(probs: list[float], subset: list[int], cls: int) -> float:
        return _share([_correct(probs[i], cls) for i in subset if label[i] == cls])

    return {
        "n": len(rows),
        "n_escalated": len(esc),
        "escalation_rate": len(esc) / len(rows),
        "tier1_accuracy_all": acc(tier1, list(idx)),
        "cascade_accuracy_all": acc(cascade, list(idx)),
        "tier1_selective_accuracy": acc(tier1, kept),
        "tier1_selective_coverage": len(kept) / len(rows),
        "escalated_tier1_accuracy": acc(tier1, esc),
        "escalated_tier2_accuracy": acc(tier2, esc),
        "escalated_tier1_sensitivity": rate(tier1, esc, 1),
        "escalated_tier2_sensitivity": rate(tier2, esc, 1),
        "escalated_tier1_specificity": rate(tier1, esc, 0),
        "escalated_tier2_specificity": rate(tier2, esc, 0),
    }


def load(path: Path = PREDICTIONS) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def routing_threshold(rows: list[dict[str, str]]) -> dict[str, float]:
    """Bounds on the static tau the predictions were routed with, read from the rows themselves.

    Escalated rows have Tier-1 confidence below tau and kept rows at or above it; a row that breaks
    this means the file was not routed by one static threshold, and the comparison is refused.
    """
    conf = [max(float(r["tier1_prob"]), 1 - float(r["tier1_prob"])) for r in rows]
    escalated = [conf[i] for i, r in enumerate(rows) if r["escalated"] == "True"]
    kept = [conf[i] for i, r in enumerate(rows) if r["escalated"] != "True"]
    if not escalated or not kept or max(escalated) >= min(kept):
        raise ValueError("predictions were not routed by a single static Tier-1 threshold")
    return {"tau_above": max(escalated), "tau_at_most": min(kept)}


def report(predictions: Path = PREDICTIONS) -> dict[str, Any]:
    """The comparison plus a source record naming the input and its SHA-256."""
    rows = load(predictions)
    return {
        **compare(rows),
        "source": result_source(
            "scripts/selective_comparison.py",
            [predictions],
            input_sha256=compute_file_sha256(predictions),
            routing={"mode": "static", **routing_threshold(rows)},
            passes="Tier 2 single pass",
            probabilities="raw (tier1_prob, tier2_prob, tiered_prob); decisions at 0.50",
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", nargs="?", type=Path, default=PREDICTIONS)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payload = report(args.predictions)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
