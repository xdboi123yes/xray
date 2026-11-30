import pytest

from scripts.selective_comparison import compare


def _row(label: int, t1: float, t2: float, escalated: bool) -> dict[str, str]:
    tiered = t2 if escalated else t1
    return {"y_true": str(label), "tier1_prob": str(t1), "tier2_prob": str(t2),
            "tiered_prob": str(tiered), "escalated": str(escalated)}


def test_cascade_answers_what_a_selective_tier1_abstains_on() -> None:
    rows = [
        _row(1, 0.9, 0.9, False),  # confident and right
        _row(0, 0.6, 0.2, True),   # Tier 1 wrong, Tier 2 right
        _row(1, 0.4, 0.7, True),   # Tier 1 wrong, Tier 2 right
        _row(0, 0.1, 0.1, False),  # confident and right
    ]
    s = compare(rows)
    assert (s["n_escalated"], s["escalation_rate"]) == (2, 0.5)
    assert s["tier1_selective_accuracy"] == 1.0 and s["tier1_selective_coverage"] == 0.5
    assert (s["escalated_tier1_accuracy"], s["escalated_tier2_accuracy"]) == (0.0, 1.0)
    assert (s["tier1_accuracy_all"], s["cascade_accuracy_all"]) == (0.5, 1.0)
    assert (s["escalated_tier2_sensitivity"], s["escalated_tier2_specificity"]) == (1.0, 1.0)


def test_refuses_a_comparison_with_no_escalated_cases() -> None:
    with pytest.raises(ValueError):
        compare([_row(1, 0.9, 0.9, False)])


def test_routing_threshold_is_read_from_the_rows_and_refuses_mixed_routing() -> None:
    from scripts.selective_comparison import routing_threshold

    rows = [_row(1, 0.9, 0.9, False), _row(0, 0.6, 0.2, True)]
    assert routing_threshold(rows) == {"tau_above": 0.6, "tau_at_most": 0.9}
    with pytest.raises(ValueError):
        routing_threshold([_row(1, 0.9, 0.9, True), _row(0, 0.6, 0.2, False)])
