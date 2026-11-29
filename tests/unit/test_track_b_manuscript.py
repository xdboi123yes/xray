"""Track B manuscript package checks (ticket 09).

Every number the Track B manuscript reports must come from the verified Stage 2 artifacts in
``outputs/results`` (SHA-256 pinned by ``outputs/provenance/rerun_manifest.json``). These tests
read the artifacts, format the values the way the manuscript prints them, and look for them in
the LaTeX source. Track A numbers that the rerun superseded must not survive in Track B.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "outputs" / "results"
PAPER_DIR = REPO_ROOT / "paper" / "mdpi" / "track_b_rerun"
CLEAN = PAPER_DIR / "manuscript_clean.tex"
HIGHLIGHTED = PAPER_DIR / "manuscript_highlighted.tex"
RESPONSE = PAPER_DIR / "response_to_reviewers_track_b.md"

_TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$", re.M)


def _json(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _tex() -> str:
    return _TEX_COMMENT_RE.sub("", CLEAN.read_text(encoding="utf-8"))


def f3(value: float) -> str:
    return f"{value:.3f}"


def signed(value: float, digits: int = 3) -> str:
    text = f"{value:+.{digits}f}"
    return text.replace("-", "$-$") if text.startswith("-") else text


def pct(fraction: float) -> str:
    return f"{100 * fraction:.1f}\\%"


def thousands(count: int) -> str:
    return f"{count:,}".replace(",", "{,}")


def _assert_in_manuscript(expected: list[str]) -> None:
    tex = _tex()
    missing = [token for token in expected if token not in tex]
    assert missing == []


# --- Package structure -------------------------------------------------------------------


def test_clean_and_highlighted_manuscripts_differ_only_in_the_revision_macro() -> None:
    clean = CLEAN.read_text(encoding="utf-8").splitlines()
    highlighted = HIGHLIGHTED.read_text(encoding="utf-8").splitlines()
    assert len(clean) == len(highlighted)
    differing = [(c, h) for c, h in zip(clean, highlighted, strict=True) if c != h]
    assert differing == [
        ("\\newcommand{\\rev}[1]{#1}", "\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}")
    ]


def test_every_included_figure_ships_inside_the_track_b_package() -> None:
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", _tex())
    assert {
        "ablation_overview.png",
        "reliability_diagram_15bin.png",
        "synthetic_quality_grid.png",
        "cross_dataset_generalization.png",
    } <= set(figures)
    assert [name for name in figures if not (PAPER_DIR / name).is_file()] == []


def test_superseded_track_a_numbers_do_not_survive_in_track_b() -> None:
    tex = _tex()
    # Track A baseline: 74% Tier-1 resolution, legacy n=4,772 test split, Swin 30.25 GFLOPs,
    # A15 97.3% coverage with set size 1.84, legacy strength 0.30, early stopping on val loss.
    stale = ["74\\%", "4{,}772", "30.25", "97.3\\%", "1.84", "strength $0.30$", "validation loss"]
    assert [token for token in stale if token in tex] == []


def test_ensemble_is_only_ever_mentioned_to_rule_it_out() -> None:
    sentences = re.split(r"(?<=[.;])\s", _tex())
    loose = [
        s for s in sentences if "ensemble" in s.lower() and not re.search(r"\b(not|never)\b", s)
    ]
    assert loose == []


# --- Numbers versus verified artifacts ---------------------------------------------------


def test_dataset_table_matches_the_patient_disjoint_split_audit() -> None:
    splits = _json("dataset_audit.json")["splits"]
    tex = _tex()
    for name, label in [
        ("train", "Train"),
        ("val", "Validation"),
        ("calibration", "Calibration"),
        ("test", "Test"),
    ]:
        split = splits[name]
        row = (
            f"{label} & {thousands(split['images'])} & {thousands(split['unique_patients'])} & "
            f"{thousands(split['pneumothorax'])} & {thousands(split['normal'])} & "
            f"{split['prevalence_pct']:.1f}\\%"
        )
        assert row in tex, row


@pytest.mark.parametrize("row", _json("ablation.json"), ids=lambda r: r["ablation_id"])
def test_ablation_table_row_matches_ablation_json(row: dict[str, Any]) -> None:
    metrics = row["metrics"]
    ece = "--" if metrics["ece"] is None else f3(metrics["ece"])
    expected = [f3(metrics["auc_roc"]), f3(metrics["accuracy"]), ece]
    line = next(
        (
            line
            for line in _tex().splitlines()
            if re.match(rf"(\\textbf\{{)?{re.escape(row['ablation_id'])}\}}? &", line)
        ),
        None,
    )
    assert line is not None, row["ablation_id"]
    assert line.replace(" ", "").endswith("&".join(expected) + "\\\\"), line


def test_escalation_rate_and_tier1_resolution_match_the_dynamic_router() -> None:
    escalated = _json("A6_Tiered_MC_TTA.json")["percent_tier2"] / 100
    order = _json("order_sensitivity.json")["random_order_summary"]["referral_rate_pct"]
    _assert_in_manuscript(
        [
            pct(escalated),
            pct(1 - escalated),
            f"{order['mean']:.2f}",
            f"{order['std']:.2f}",
        ]
    )


def test_calibration_and_conformal_numbers_match_the_disjoint_calibration_artifacts() -> None:
    conformal = _json("conformal_calibration_summary.json")
    calib = _json("calibration_summary.json")
    before, after = calib["before_temperature_scaling"], calib["after_temperature_scaling"]
    expected = [
        f3(conformal["temperature"]),
        f3(conformal["q_hat"]),
        f3(conformal["marginal_coverage"]),
        f3(conformal["coverage_class0"]),
        f3(conformal["coverage_class1"]),
        pct(conformal["singleton_rate"]),
        pct(conformal["two_class_abstention_rate"]),
    ]
    for metric in ("ece", "classwise_ece", "brier", "nll", "calibration_slope"):
        expected += [f3(before[metric]), f3(after[metric])]
    _assert_in_manuscript(expected)


@pytest.mark.parametrize(
    "artifact", ["A7_Tiered_Conformal.json", "A13_Tiered_ArkPlus.json", "A15_Mixup_Cutmix.json"]
)
def test_test_split_conformal_rows_match_each_configuration(artifact: str) -> None:
    run = _json(artifact)
    _assert_in_manuscript(
        [
            f3(run["conformal_empirical_coverage"]),
            f3(run["conformal_avg_set_size"]),
            pct(run["conformal_singleton_rate"]),
            pct(run["conformal_two_class_rate"]),
            f3(run["conformal_coverage_class1"]),
        ]
    )


def test_uncertainty_decomposition_variances_match_the_a6_run() -> None:
    run = _json("A6_Tiered_MC_TTA.json")
    _assert_in_manuscript([f"{run['mean_epistemic_var']:.4f}", f"{run['mean_tta_var']:.4f}"])


def test_statistical_table_matches_the_patient_clustered_bootstrap() -> None:
    expected = []
    for row in _csv("statistical_comparison.csv"):
        if row["Comparison"].startswith("Ark+ Swin (T2)"):
            continue
        expected += [
            signed(float(row["Delta"])),
            f"[{signed(float(row['Delta_CI_Lower']))}, {signed(float(row['Delta_CI_Upper']))}]",
        ]
    _assert_in_manuscript(expected)


def test_holm_adjusted_p_values_match_the_bootstrap_csv() -> None:
    def fmt(p: float) -> str:
        return "$<$0.001" if p < 0.001 else f3(p)

    rows = [
        r for r in _csv("statistical_comparison.csv") if "Ark+ Swin (T2)" not in r["Comparison"]
    ]
    _assert_in_manuscript([fmt(float(r["p_value_holm"])) for r in rows])


def test_chexpert_cohorts_report_wilson_and_patient_bootstrap_intervals() -> None:
    expected = []
    for artifact in ("A14_CheXpert_ZeroShot.json", "A14b_CheXpert_Large_ZeroShot.json"):
        run = _json(artifact)
        ci = run["confidence_intervals"]
        expected += [
            f3(run["metrics"]["auc_roc"]),
            f"[{f3(ci['auc_patient_bootstrap_95ci'][0])}, {f3(ci['auc_patient_bootstrap_95ci'][1])}]",
            f"[{f3(ci['sensitivity_wilson_95ci'][0])}, {f3(ci['sensitivity_wilson_95ci'][1])}]",
            f"[{f3(ci['specificity_wilson_95ci'][0])}, {f3(ci['specificity_wilson_95ci'][1])}]",
        ]
    recal = _json("A14b_CheXpert_Large_ZeroShot.json")["operating_points"][
        "recalibrated_from_reference"
    ]
    expected += [f3(recal["threshold"]), f3(recal["sensitivity"]), f3(recal["specificity"])]
    _assert_in_manuscript(expected)


def test_complexity_and_latency_table_matches_the_l4_benchmark() -> None:
    bench = _json("benchmark_latency.json")
    expected = [f"{bench['preprocessing_cpu']['mean_ms']:.2f}"]
    for model in bench["models"].values():
        expected += [
            f"{model['complexity']['total_params_millions']:.2f}",
            f"{model['complexity']['gflops']:.2f}",
            f"{model['single_pass_bs1']['mean_ms']:.2f}",
            f"{model['h2d_transfer']['mean_ms']:.2f}",
        ]
        for mode in ("mc_only_vectorized", "tta_only_vectorized", "mc_tta_vectorized"):
            if mode in model:
                expected += [
                    f"{model[mode]['mean_ms']:.1f}",
                    thousands(round(model[mode]["peak_vram_mb"])),
                ]
    _assert_in_manuscript(expected)


def test_synthetic_audit_numbers_match_the_generation_summary() -> None:
    audit = _json("synthetic_audit.json")
    _assert_in_manuscript(
        [
            thousands(audit["accepted_count"]),
            f"{audit['batches_accepted']} of {audit['batches_total']}",
            f"{audit['fid_accepted_mean']:.2f}",
            thousands(audit["unique_synthetic_patients"]),
            f"strength ${audit['strength']:.2f}$",
        ]
    )


def test_clinical_threshold_sweep_matches_the_95_percent_sensitivity_operating_point() -> None:
    row = next(r for r in _csv("clinical_threshold_sweep.csv") if "95" in r["operating_point"])
    _assert_in_manuscript(
        [
            f3(float(row["threshold"])),
            f3(float(row["sensitivity"])),
            f3(float(row["specificity"])),
            f3(float(row["fnr"])),
            thousands(int(row["false_alarms_n"])),
        ]
    )


# --- Response letter ---------------------------------------------------------------------


def test_response_letter_has_no_remaining_upgrade_placeholders() -> None:
    letter = RESPONSE.read_text(encoding="utf-8")
    assert re.findall(r"TRACK B UPGRADE|TODO|TBD|\bXX+\b|\?\?", letter) == []


def test_response_letter_answers_every_reviewer_remark() -> None:
    letter = RESPONSE.read_text(encoding="utf-8")
    headings = set(re.findall(r"^### (R1\.\d+|R2-C\d+)\b", letter, re.M))
    assert headings == {f"R1.{i}" for i in range(1, 10)} | {f"R2-C{i}" for i in range(1, 16)}


def test_response_letter_only_cites_tables_and_figures_that_exist() -> None:
    tex = _tex()
    tables = len(re.findall(r"\\begin\{table\}", tex))
    figures = len(re.findall(r"\\begin\{figure\}", tex))
    letter = RESPONSE.read_text(encoding="utf-8")
    cited_tables = {int(n) for n in re.findall(r"\bTable (\d+)", letter)}
    cited_figures = {int(n) for n in re.findall(r"\bFigure (\d+)", letter)}
    assert cited_tables and max(cited_tables) <= tables
    assert cited_figures and max(cited_figures) <= figures
