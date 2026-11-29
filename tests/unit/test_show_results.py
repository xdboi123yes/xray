"""scripts/show_results.py prints headline numbers, not whole artifacts."""

from __future__ import annotations

from scripts.show_results import summarize


def test_long_lists_collapse_to_their_length_and_floats_round() -> None:
    report = {
        "before": {"ece": 0.069942899, "bins": [{"count": i} for i in range(15)]},
        "n_permutations": 10,
        "source": {"script": "scripts/revision_experiments.py"},
    }

    lines = summarize(report)

    assert lines == [
        "before.ece: 0.0699",
        "before.bins: [15 items]",
        "n_permutations: 10",
        "source.script: scripts/revision_experiments.py",
    ]


def test_short_numeric_lists_stay_inline() -> None:
    assert summarize({"auc_patient_bootstrap_95ci": [0.76212, 0.79744]}) == [
        "auc_patient_bootstrap_95ci: [0.7621, 0.7974]"
    ]
