"""Selective-classification reference for the single-pass cascade (Section 5.2, "Where escalation helps").

Reads ``outputs/results/tiered_predictions.csv`` (static tau = 0.75, Tier 2 single pass, raw
probabilities) and compares, at the cascade's own deferral rate, Tier 1 abstaining on the
radiographs the cascade escalates with the cascade answering them through Tier 2. No GPU needed.

    python -m scripts.selective_comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PREDICTIONS = Path("outputs/results/tiered_predictions.csv")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", nargs="?", type=Path, default=PREDICTIONS)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.predictions)), indent=2))


if __name__ == "__main__":
    main()
