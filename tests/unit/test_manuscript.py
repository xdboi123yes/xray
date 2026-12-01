"""Manuscript package checks.

Every number the manuscript reports must come from the verified Stage 2 artifacts in
``outputs/results`` (SHA-256 pinned by ``outputs/provenance/rerun_manifest.json``). These tests
read the artifacts, format the values the way the manuscript prints them, and look for them in
the LaTeX source. Numbers from the superseded pre-rerun analysis must not survive.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "outputs" / "results"
PAPER_DIR = REPO_ROOT / "paper"
CLEAN = PAPER_DIR / "manuscript_clean.tex"
HIGHLIGHTED = PAPER_DIR / "manuscript_highlighted.tex"
RESPONSE = PAPER_DIR / "response_to_reviewers.md"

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


def _table(label: str) -> str:
    """LaTeX source of the table environment carrying ``\\label{<label>}``."""
    for chunk in _tex().split("\\begin{table}")[1:]:
        body = chunk.split("\\end{table}")[0]
        if f"\\label{{{label}}}" in body:
            return body
    raise AssertionError(f"no table labelled {label}")


def _row(label: str, start: str) -> str:
    """First line of a table that starts with ``start`` (a row label)."""
    rows = [line for line in _table(label).splitlines() if line.lstrip().startswith(start)]
    assert rows, f"{label}: no row starting with {start!r}"
    return rows[0]


def p_value(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f3(p)


# --- Package structure -------------------------------------------------------------------


def test_clean_and_highlighted_manuscripts_differ_only_in_the_revision_macro() -> None:
    clean = CLEAN.read_text(encoding="utf-8").splitlines()
    highlighted = HIGHLIGHTED.read_text(encoding="utf-8").splitlines()
    assert len(clean) == len(highlighted)
    differing = [(c, h) for c, h in zip(clean, highlighted, strict=True) if c != h]
    assert differing == [
        ("\\newcommand{\\rev}[1]{#1}", "\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}")
    ]


def test_every_included_figure_ships_inside_the_paper_folder() -> None:
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", _tex())
    assert {
        "ablation_overview.png",
        "reliability_diagram_15bin.png",
        "synthetic_quality_grid.png",
        "cross_dataset_generalization.png",
    } <= set(figures)
    assert [name for name in figures if not (PAPER_DIR / name).is_file()] == []


def test_superseded_pre_rerun_numbers_do_not_survive() -> None:
    tex = _tex()
    # Pre-rerun baseline: 74% Tier-1 resolution, legacy n=4,772 test split, Swin 30.25 GFLOPs,
    # A15 97.3% coverage with set size 1.84, legacy strength 0.30, early stopping on val loss.
    stale = ["74\\%", "4{,}772", "30.25", "97.3\\%", "1.84", "strength $0.30$", "validation loss"]
    assert [token for token in stale if token in tex] == []


def test_ensemble_is_only_ever_mentioned_to_rule_it_out() -> None:
    sentences = re.split(r"(?<=[.;])\s", _tex())
    loose = [
        s for s in sentences if "ensemble" in s.lower() and not re.search(r"\b(not|never)\b", s)
    ]
    assert loose == []


MANIFEST = REPO_ROOT / "outputs" / "provenance" / "rerun_manifest.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_hashes() -> dict[str, str]:
    hashes: dict[str, str] = json.loads(MANIFEST.read_text(encoding="utf-8"))["artifacts_sha256"]
    return hashes


def test_reliability_figure_copy_matches_the_provenance_manifest() -> None:
    expected = _manifest_hashes()["outputs/figures/reliability_diagram_15bin.png"]
    assert _sha256(PAPER_DIR / "reliability_diagram_15bin.png") == expected


def test_synthetic_grid_copy_matches_the_local_stage1_figure() -> None:
    source = REPO_ROOT / "outputs" / "figures" / "synthetic_quality_grid.png"
    if not source.is_file():
        pytest.skip("Stage 1 figure not present locally (not in the provenance manifest)")
    assert _sha256(PAPER_DIR / "synthetic_quality_grid.png") == _sha256(source)


def test_tracked_results_match_the_provenance_manifest() -> None:
    pinned = {
        key: digest
        for key, digest in _manifest_hashes().items()
        if key.startswith("outputs/results/") and (REPO_ROOT / key).is_file()
    }
    assert "outputs/results/ablation.json" in pinned
    changed = [key for key, digest in pinned.items() if _sha256(REPO_ROOT / key) != digest]
    assert changed == []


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


def test_calibration_table_matches_the_pre_and_post_temperature_report() -> None:
    calib = _json("calibration_summary.json")
    metrics = ("ece", "classwise_ece", "brier", "nll", "calibration_slope")
    for row_label, key in [
        ("Before temperature scaling", "before_temperature_scaling"),
        ("After temperature scaling", "after_temperature_scaling"),
    ]:
        cells = " & ".join(f3(calib[key][m]) for m in metrics)
        assert cells in _row("tab:calibration", row_label)


def test_conformal_table_calibration_split_row_matches_the_disjoint_calibration() -> None:
    c = _json("conformal_calibration_summary.json")
    keys = ("temperature", "q_hat", "marginal_coverage", "coverage_class0", "coverage_class1")
    cells = " & ".join([*(f3(c[k]) for k in keys), f3(c["avg_set_size"]), pct(c["singleton_rate"])])
    assert cells in _row("tab:conformal", "Calibration Split")


@pytest.mark.parametrize(
    ("row_label", "artifact"),
    [
        ("A7 (", "A7_Tiered_Conformal.json"),
        ("A13 (", "A13_Tiered_ArkPlus.json"),
        ("A15 (", "A15_Mixup_Cutmix.json"),
    ],
)
def test_conformal_table_row_matches_each_configuration(row_label: str, artifact: str) -> None:
    run = _json(artifact)
    cells = " & ".join(
        [
            f3(run["temperature_val_fitted"]),
            f3(run["conformal_q_hat"]),
            f3(run["conformal_empirical_coverage"]),
            f3(run["conformal_coverage_class0"]),
            f3(run["conformal_coverage_class1"]),
            f3(run["conformal_avg_set_size"]),
            pct(run["conformal_singleton_rate"]),
            pct(run["flagged_for_review_rate"]),
        ]
    )
    assert cells in _row("tab:conformal", row_label)
    two_class = f"{row_label.split()[0]} {pct(run['conformal_two_class_rate'])}"
    assert two_class in _table("tab:conformal")


def test_uncertainty_decomposition_variances_match_the_a6_run() -> None:
    run = _json("A6_Tiered_MC_TTA.json")
    _assert_in_manuscript([f"{run['mean_epistemic_var']:.4f}", f"{run['mean_tta_var']:.4f}"])


@pytest.mark.parametrize(
    "row",
    [
        r
        for r in _csv("statistical_comparison.csv")
        if not r["Comparison"].startswith("Ark+ Swin (T2)")
    ],
    ids=lambda r: f"{r['Comparison'].split()[0]}-{r['Metric']}",
)
def test_statistical_table_row_matches_the_patient_clustered_bootstrap(row: dict[str, str]) -> None:
    delta_ci = f"[{signed(float(row['Delta_CI_Lower']))}, {signed(float(row['Delta_CI_Upper']))}]"
    cells = (
        f"{f3(float(row['Model1_Score']))} & {f3(float(row['Model2_Score']))} & "
        f"{signed(float(row['Delta']))} {delta_ci} & {signed(float(row['Effect_Size']))} & "
        f"{p_value(float(row['p_value_raw']))} / {p_value(float(row['p_value_holm']))}"
    )
    assert cells in _table("tab:stats")


def _ci(bounds: list[float]) -> str:
    return f"[{f3(bounds[0])}, {f3(bounds[1])}]"


@pytest.mark.parametrize(
    ("row_label", "artifact"),
    [("A14 (", "A14_CheXpert_ZeroShot.json"), ("A14b (", "A14b_CheXpert_Large_ZeroShot.json")],
)
def test_chexpert_cohort_row_reports_wilson_and_patient_bootstrap_intervals(
    row_label: str, artifact: str
) -> None:
    run = _json(artifact)
    ci, m = run["confidence_intervals"], run["metrics"]
    cells = (
        f"{f3(m['auc_roc'])} {_ci(ci['auc_patient_bootstrap_95ci'])} & "
        f"{f3(m['sensitivity'])} {_ci(ci['sensitivity_wilson_95ci'])} & "
        f"{f3(m['specificity'])} {_ci(ci['specificity_wilson_95ci'])}"
    )
    assert cells in _row("tab:chexpert", row_label)


@pytest.mark.parametrize(
    ("operating_point", "row_label"),
    [("nih_val_youden", "NIH val"), ("recalibrated_from_reference", "A14 Youden")],
)
def test_chexpert_threshold_recalibration_rows_match_a14b(
    operating_point: str, row_label: str
) -> None:
    op = _json("A14b_CheXpert_Large_ZeroShot.json")["operating_points"][operating_point]
    cells = f"{f3(op['threshold'])} ({row_label}"
    row = next(line for line in _table("tab:chexpert").splitlines() if cells in line)
    assert (
        f"{f3(op['sensitivity'])} {_ci(op['sensitivity_wilson_95ci'])} & "
        f"{f3(op['specificity'])} {_ci(op['specificity_wilson_95ci'])}"
    ) in row



def _line(text: str, marker: str) -> str:
    """The single line of ``text`` containing ``marker`` (a paragraph, in the LaTeX source)."""
    lines = [line for line in text.splitlines() if marker in line]
    assert len(lines) == 1, f"expected one line containing {marker!r}, found {len(lines)}"
    return lines[0]


def _chexpert_runs() -> tuple[dict[str, Any], dict[str, Any]]:
    return _json("A14_CheXpert_ZeroShot.json"), _json("A14b_CheXpert_Large_ZeroShot.json")


def test_chexpert_prose_in_the_manuscript_matches_a14_and_a14b() -> None:
    a14, a14b = _chexpert_runs()
    tex = _tex()
    ci14, m14 = a14["confidence_intervals"], a14["metrics"]
    ci, m = a14b["confidence_intervals"], a14b["metrics"]
    nih, rec = (a14b["operating_points"][k] for k in ("nih_val_youden", "recalibrated_from_reference"))
    expected = {
        "\\abstract{": [f"AUC {f3(m['auc_roc'])} on 4,000 patients"],
        "\\textbf{External validation.}": [f"to {f3(m['auc_roc'])} on 4,000 CheXpert patients",
                                            f"rose to {pct(a14b['percent_tier2'] / 100)}"],
        "report zero-shot transfer of the proposed cascade": [
            f"AUC fell to {f3(m14['auc_roc'])} with a patient-bootstrap 95\\% CI of "
            f"{_ci(ci14['auc_patient_bootstrap_95ci'])}",
            f"sensitivity ({f3(m14['sensitivity'])}, Wilson CI {_ci(ci14['sensitivity_wilson_95ci'])})",
            f"AUC {f3(m['auc_roc'])} {_ci(ci['auc_patient_bootstrap_95ci'])}, sensitivity "
            f"{f3(m['sensitivity'])} {_ci(ci['sensitivity_wilson_95ci'])}, and specificity "
            f"{f3(m['specificity'])} {_ci(ci['specificity_wilson_95ci'])}",
            f"escalated {pct(a14b['percent_tier2'] / 100)} of A14b",
        ],
        "\\textbf{Threshold recalibration.}": [
            f"Youden point ({f3(nih['threshold'])}) barely changed A14b performance "
            f"(sensitivity {f3(nih['sensitivity'])}, specificity {f3(nih['specificity'])})",
            f"(Youden threshold {f3(rec['threshold'])})",
            f"raised specificity to {f3(rec['specificity'])} {_ci(rec['specificity_wilson_95ci'])} but cut "
            f"sensitivity to {f3(rec['sensitivity'])} {_ci(rec['sensitivity_wilson_95ci'])}",
        ],
    }
    missing = [(marker, token) for marker, tokens in expected.items() for token in tokens
               if token not in _line(tex, marker)]
    assert missing == []


def test_chexpert_numbers_in_the_response_letter_match_a14_and_a14b() -> None:
    a14, a14b = _chexpert_runs()
    letter = RESPONSE.read_text(encoding="utf-8")
    ci14, m14 = a14["confidence_intervals"], a14["metrics"]
    ci, m = a14b["confidence_intervals"], a14b["metrics"]
    nih, rec = (a14b["operating_points"][k] for k in ("nih_val_youden", "recalibrated_from_reference"))
    expected = {
        "Section 5.9, Table 11, and Figure 5 now report": [
            f"gives AUC {f3(m14['auc_roc'])} (patient-bootstrap 95% CI {_ci(ci14['auc_patient_bootstrap_95ci'])})",
            f"sensitivity {f3(m14['sensitivity'])} (Wilson CI {_ci(ci14['sensitivity_wilson_95ci'])})",
            f"gives AUC {f3(m['auc_roc'])} {_ci(ci['auc_patient_bootstrap_95ci'])}, sensitivity "
            f"{f3(m['sensitivity'])} {_ci(ci['sensitivity_wilson_95ci'])}, and specificity "
            f"{f3(m['specificity'])} {_ci(ci['specificity_wilson_95ci'])}",
            f"escalated {a14b['percent_tier2']:.1f}% of these",
            f"Youden threshold ({f3(nih['threshold'])})",
            f"recalibrated on A14 ({f3(rec['threshold'])}) raises specificity to {f3(rec['specificity'])} "
            f"but cuts sensitivity to {f3(rec['sensitivity'])}",
        ],
    }
    missing = [(marker, token) for marker, tokens in expected.items() for token in tokens
               if token not in _line(letter, marker)]
    assert missing == []

def test_complexity_and_latency_table_matches_the_l4_benchmark() -> None:
    bench = _json("benchmark_latency.json")
    models = [bench["models"][k] for k in ("mobilenet_v2", "efficientnet_b4", "ark_plus")]

    def timed(model: dict[str, Any], mode: str, ms_digits: int) -> str:
        if mode not in model:
            return "--"
        run = model[mode]
        return f"{run['mean_ms']:.{ms_digits}f} / {thousands(round(run['peak_vram_mb']))}"

    expected_rows = {
        "Parameters (M)": [f"{m['complexity']['total_params_millions']:.2f}" for m in models],
        "GFLOPs per forward pass": [f"{m['complexity']['gflops']:.2f}" for m in models],
        "Host-to-device transfer": [f"{m['h2d_transfer']['mean_ms']:.2f}" for m in models],
        "Single pass": [timed(m, "single_pass_bs1", 2) for m in models],
        "MC Dropout": [timed(m, "mc_only_vectorized", 1) for m in models],
        "TTA, $K=10$": [timed(m, "tta_only_vectorized", 1) for m in models],
        "MC $\\times$ TTA": [timed(m, "mc_tta_vectorized", 1) for m in models],
    }
    for row_label, cells in expected_rows.items():
        assert " & ".join(cells) in _row("tab:efficiency", row_label), row_label
    _assert_in_manuscript([f"{bench['preprocessing_cpu']['mean_ms']:.2f}~ms"])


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


@pytest.mark.parametrize(
    ("operating_point", "row_label"),
    [
        ("Default (0.50)", "Default"),
        ("Youden J Optimal", "Youden"),
        ("Target Sensitivity >= 90%", "Sensitivity $\\ge 90"),
        ("Target Sensitivity >= 95%", "Sensitivity $\\ge 95"),
        ("Target Sensitivity >= 98%", "Sensitivity $\\ge 98"),
    ],
)
def test_clinical_table_row_matches_the_threshold_sweep(
    operating_point: str, row_label: str
) -> None:
    row = next(
        r for r in _csv("clinical_threshold_sweep.csv") if r["operating_point"] == operating_point
    )
    cells = " & ".join(
        [
            *(f3(float(row[k])) for k in ("threshold", "sensitivity", "specificity", "fnr")),
            thousands(int(row["missed_pneumothorax_n"])),
            thousands(int(row["false_alarms_n"])),
            pct(float(row["positive_flag_rate"])),
        ]
    )
    assert cells in _row("tab:clinical", row_label)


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


# --- Training protocol versus the recorded Stage 1 runs ----------------------------------

STAGE1_RUNS = json.loads(
    (REPO_ROOT / "outputs" / "provenance" / "stage1_training_summary.json").read_text(encoding="utf-8")
)["models"]


def _power(value: float) -> str:
    """5e-05 -> ``5\\times 10^{-5}``; 1e-04 -> ``10^{-4}`` (the manuscript's notation)."""
    mantissa, exponent = f"{value:.0e}".split("e")
    power = f"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else f"{mantissa}\\times {power}"


@pytest.mark.parametrize(
    "step", ["train_tier1", "ablation_A8", "ablation_A9", "ablation_A11", "ablation_A12", "ablation_A15"]
)
def test_shared_training_protocol_matches_tier1_and_the_ablation_runs(step: str) -> None:
    run = STAGE1_RUNS[step]
    _assert_in_manuscript([
        f"learning rates of ${_power(run['lr_backbone'])}$ for the backbone and ${_power(run['lr_head'])}$ "
        f"for the head, batch size {run['batch_size']}, at most {run['epochs_configured']} epochs, "
        f"and patience {run['early_stopping_patience']}"
    ])


@pytest.mark.parametrize(("step", "label"), [("train_tier2_efficientnet", "EfficientNet-B4"),
                                              ("train_tier2_arkplus", "Swin-B")])
def test_base_tier2_protocol_matches_its_recorded_run(step: str, label: str) -> None:
    run = STAGE1_RUNS[step]
    _assert_in_manuscript([
        f"{label} ${_power(run['lr_backbone'])}$ / ${_power(run['lr_head'])}$ with batch size "
        f"{run['batch_size']} (at most {run['epochs_configured']} epochs, patience {run['early_stopping_patience']})"
    ])
    assert f"base {label} {run['batch_size']}" in _row("tab:hyper", "Batch size")


def test_transformer_tier2_is_described_as_the_imagenet_swin_b_it_was_trained_from() -> None:
    tex = _tex()
    assert "Ark+ Swin" not in tex and "domain-pretrained Ark" not in tex
    assert "pretrained on ImageNet-22k and fine-tuned on ImageNet-1k" in tex


def _reader_text(tex: str) -> str:
    """What a reader sees: title, abstract, and keywords (preamble macros in MDPI), then the body."""
    front = [line for line in tex.splitlines() if line.startswith(("\\Title{", "\\abstract{", "\\keyword{"))]
    return "\n".join(front) + "\n" + tex.split("\\begin{document}")[1].split("\\reftitle")[0]


# --- Reviewer-risk pass (ticket 12) ------------------------------------------------------


def _outside_rev(text: str) -> str:
    """``text`` with every ``\\rev{...}`` argument removed (what renders black when highlighted)."""
    out, i = [], 0
    while i < len(text):
        if text.startswith("\\rev{", i):
            j, depth = i + 5, 1
            while depth:
                if text[j] == "\\":
                    j += 2
                    continue
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                j += 1
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def test_swin_b_rename_always_renders_blue_in_the_highlighted_copy() -> None:
    body = _outside_rev(_reader_text(_tex()))
    assert "Swin-B" not in body and "Swin-Base" not in body


def test_every_result_table_body_is_highlighted() -> None:
    labels = ["tab:algo_routing", "tab:dataset", "tab:ablation", "tab:stats", "tab:calibration",
              "tab:conformal", "tab:routing", "tab:efficiency", "tab:clinical", "tab:chexpert"]
    assert [lab for lab in labels if "\\rev{\\begin{tabular}" not in _table(lab)] == []


def test_ablation_row_count_matches_the_stated_configurations() -> None:
    rows = _json("ablation.json")
    zero_shot = [r for r in rows if r["ablation_id"] in {"A14", "A14b"}]
    words = {15: "fifteen", 17: "seventeen"}
    assert (len(rows), len(rows) - len(zero_shot)) == (17, 15)
    _assert_in_manuscript([
        f"has {words[len(rows)]} rows: {words[len(rows) - len(zero_shot)]} configurations evaluated "
        "on the NIH test split and two zero-shot CheXpert evaluations",
        f"an ablation study of {words[len(rows) - len(zero_shot)]} configurations",
    ])
    assert "ixteen" not in _tex()
    letter = RESPONSE.read_text(encoding="utf-8")
    assert "sixteen" not in letter.lower()
    assert "All fifteen NIH configurations and the two zero-shot CheXpert evaluations" in letter


def _expected_costs() -> dict[str, dict[str, float]]:
    """Expected per-image cost T1 + e * T2 at the measured A13 escalation rate (Section 5.7)."""
    models = _json("benchmark_latency.json")["models"]
    rate = _json("A13_Tiered_ArkPlus.json")["percent_tier2"] / 100
    tier1 = models["mobilenet_v2"]
    costs = {}
    for key in ("efficientnet_b4", "ark_plus"):
        m = models[key]
        for mode, gflops, ms in (
            ("single", m["complexity"]["gflops"], m["single_pass_bs1"]["mean_ms"]),
            ("uq", 200 * m["complexity"]["gflops"], m["mc_tta_vectorized"]["mean_ms"]),
        ):
            tiered = tier1["complexity"]["gflops"] + rate * gflops
            costs[f"{key}_{mode}"] = {
                "gflops": tiered, "always_gflops": gflops,
                "ms": tier1["single_pass_bs1"]["mean_ms"] + rate * ms, "always_ms": ms,
                "saving_pct": 100 * (1 - tiered / gflops),
            }
    return costs


def test_expected_cost_paragraph_uses_the_measured_escalation_rate() -> None:
    c = _expected_costs()
    eff, swin = c["efficientnet_b4_single"], c["ark_plus_single"]
    eff_uq, swin_uq = c["efficientnet_b4_uq"], c["ark_plus_uq"]
    line = _line(_tex(), "the expected per-image cost of the tiered cascade")
    expected = [
        f"by {eff['saving_pct']:.1f}\\% for EfficientNet-B4 ({eff['gflops']:.2f} versus "
        f"{eff['always_gflops']:.2f} GFLOPs; {eff['ms']:.1f} versus {eff['always_ms']:.1f}~ms)",
        f"by {swin['saving_pct']:.1f}\\% for Swin-B ({swin['gflops']:.2f} versus "
        f"{swin['always_gflops']:.2f} GFLOPs; {swin['ms']:.1f} versus {swin['always_ms']:.1f}~ms)",
        f"by {eff_uq['saving_pct']:.1f}\\% for EfficientNet-B4 ({eff_uq['gflops']:.1f} versus "
        f"{eff_uq['always_gflops']:.1f} GFLOPs; {eff_uq['ms']:.1f} versus {eff_uq['always_ms']:.1f}~ms)",
        f"by {swin_uq['saving_pct']:.1f}\\% for Swin-B (",
    ]
    assert [token for token in expected if token not in line] == []
    assert (
        f"{swin_uq['gflops']:,.1f}".replace(",", "{,}") + " versus "
        + f"{swin_uq['always_gflops']:,.1f}".replace(",", "{,}") + " GFLOPs; "
        + f"{swin_uq['ms']:.1f} versus {swin_uq['always_ms']:.1f}~ms"
    ) in line
    saving = round((eff_uq["saving_pct"] + swin_uq["saving_pct"]) / 2)
    assert f"about {saving}\\% on an L4 GPU" in _line(_tex(), "We presented")
    assert f"Monte~Carlo Dropout and test-time augmentation by {saving}\\%" in _line(_tex(), "\\abstract{")
    low, high = (round(c[k]["saving_pct"]) for k in ("efficientnet_b4_single", "ark_plus_single"))
    assert f"{low}--{high}\\% for single-pass inference" in _tex()


def test_expected_cost_numbers_in_the_response_letter_match_section_5_7() -> None:
    c = _expected_costs()
    letter = RESPONSE.read_text(encoding="utf-8")
    eff, swin = c["efficientnet_b4_single"], c["ark_plus_single"]
    for marker in ("Section 5.7 and Table 9 now report, for each backbone",
                   "Section 5.7 and Table 9 now separate"):
        line = _line(letter, marker)
        assert f"{eff['saving_pct']:.1f}% (EfficientNet-B4)" in line
        assert f"{swin['saving_pct']:.1f}% (Swin-B)" in line
    uq = c["ark_plus_uq"]
    assert f"Swin-B {uq['ms']:.1f} ms vs. {uq['always_ms']:.1f} ms" in letter


def _selective() -> dict[str, Any]:
    summary: dict[str, Any] = _json("selective_comparison.json")
    return summary


def test_selective_comparison_summary_comes_from_the_pinned_predictions() -> None:
    summary = _selective()
    pinned = _manifest_hashes()["outputs/results/tiered_predictions.csv"]
    assert summary["source"]["input_sha256"] == pinned
    csv_path = RESULTS / "tiered_predictions.csv"
    if not csv_path.is_file():
        pytest.skip("per-image predictions stay local (NIH patient metadata)")
    # Imported here: it needs tcrp, and the manuscript CI job installs only pytest.
    from scripts.selective_comparison import compare

    assert _sha256(csv_path) == pinned
    assert compare(_csv("tiered_predictions.csv")) == {k: v for k, v in summary.items() if k != "source"}


def test_where_escalation_helps_paragraph_matches_the_selective_comparison() -> None:
    s = _selective()
    line = _line(_tex(), "\\textbf{Where escalation helps.}")
    expected = [
        f"escalates the {s['n_escalated']} test radiographs ({pct(float(s['escalation_rate']))})",
        f"Swin-B was correct for {pct(float(s['escalated_tier2_accuracy']))} and Tier~1 for "
        f"{pct(float(s['escalated_tier1_accuracy']))}",
        f"specificity ({f3(float(s['escalated_tier2_specificity']))} versus "
        f"{f3(float(s['escalated_tier1_specificity']))}; sensitivity "
        f"{f3(float(s['escalated_tier2_sensitivity']))} versus {f3(float(s['escalated_tier1_sensitivity']))})",
        f"accuracy of {f3(float(s['tier1_selective_accuracy']))} on the "
        f"{pct(float(s['tier1_selective_coverage']))} it answers",
        f"accuracy of {f3(float(s['cascade_accuracy_all']))} (Tier~1 alone: {f3(float(s['tier1_accuracy_all']))})",
    ]
    assert [token for token in expected if token not in line] == []
    stats = {r["Metric"]: r for r in _csv("statistical_comparison.csv") if r["Comparison"].startswith("MobileNetV2")}
    assert f3(float(stats["ACCURACY"]["Model1_Score"])) == f3(float(s["tier1_accuracy_all"]))
    assert f3(float(stats["ACCURACY"]["Model2_Score"])) == f3(_json("A13_Tiered_ArkPlus.json")["metrics"]["accuracy"])
    discussion = _line(_tex(), "Third, the heavy Tier-2 backbone")
    assert (f"({pct(float(s['escalated_tier2_accuracy']))} versus "
            f"{pct(float(s['escalated_tier1_accuracy']))})") in discussion


def test_standalone_tier2_is_reported_as_no_stronger_than_tier1() -> None:
    auc = {r["ablation_id"]: f3(r["metrics"]["auc_roc"]) for r in _json("ablation.json")}
    results = _line(_tex(), "Neither Tier-2 backbone discriminates better than Tier~1")
    assert f"AUC of ${auc['A11']}$ (A11)" in results and f"(${auc['A2']}$, A2)" in results
    discussion = _line(_tex(), "Third, the heavy Tier-2 backbone")
    assert f"(AUC {auc['A11']} for Swin-B and {auc['A2']} for EfficientNet-B4 versus {auc['A1']})" in discussion
    letter = _line(RESPONSE.read_text(encoding="utf-8"), "Where escalation helps")
    s = _selective()
    assert f"(AUC {auc['A11']} for Swin-B, A11, and {auc['A2']} for EfficientNet-B4, A2, versus {auc['A1']})" in letter
    assert f"on the {s['n_escalated']} radiographs ({float(s['escalation_rate']) * 100:.1f}%)" in letter
    assert (f"accuracy of {f3(float(s['tier1_selective_accuracy']))} on the "
            f"{float(s['tier1_selective_coverage']) * 100:.1f}% it answers") in letter


def test_response_letter_is_submission_ready() -> None:
    letter = RESPONSE.read_text(encoding="utf-8")
    assert "Internal note" not in letter and "co-authors" not in letter.lower()
    assert "`" not in letter.split("## Response to Reviewer 1")[0]


def _run_file(ablation_id: str) -> Path:
    files = [
        p for p in RESULTS.glob(f"{ablation_id}_*.json") if not p.name.endswith(".source.json")  # source sidecars, not results
    ]
    assert len(files) == 1, (ablation_id, files)
    return files[0]


@pytest.mark.parametrize("row", _json("ablation.json"), ids=lambda r: r["ablation_id"])
def test_ablation_table_escalation_sensitivity_and_specificity_match_each_run(row: dict[str, Any]) -> None:
    run = json.loads(_run_file(row["ablation_id"]).read_text(encoding="utf-8"))
    rate = run.get("percent_tier2")
    single_stage = "0\\%" if row["routing"] == "None" else "100\\%"  # Tier 1 only, or Tier 2 on all
    esc = single_stage if rate is None else pct(rate / 100)
    cells = f"& {esc} & {f3(run['metrics']['sensitivity'])} & {f3(run['metrics']['specificity'])} &"
    line = next(line for line in _table("tab:ablation").splitlines()
                if re.match(rf"(\\textbf\{{)?{re.escape(row['ablation_id'])}\}}? &", line))
    assert cells in line, line


def test_dynamic_rows_named_in_the_results_are_the_dynamic_nih_rows() -> None:
    rows = _json("ablation.json")
    dynamic = [r["ablation_id"] for r in rows
               if r["routing"] == "Dynamic Threshold" and r["ablation_id"] not in {"A14", "A14b"}]
    assert dynamic == ["A4", "A5", "A5b", "A6", "A7", "A8", "A9", "A13", "A15"]
    assert "escalated 43.9\\% on the NIH test split (A4--A9, A13, and A15)" in _tex()


def test_deferral_rates_in_the_response_letter_match_the_conformal_runs() -> None:
    rates = {run_id: _json(name)["flagged_for_review_rate"] for run_id, name in [
        ("A7", "A7_Tiered_Conformal.json"), ("A13", "A13_Tiered_ArkPlus.json"), ("A15", "A15_Mixup_Cutmix.json")]}
    line = _line(RESPONSE.read_text(encoding="utf-8"), "The human deferral burden is reported")
    cells = [f"{100 * rate:.1f}% ({run_id})" for run_id, rate in rates.items()]
    assert f"{', '.join(cells[:-1])}, and {cells[-1]}" in line


BASELINE = PAPER_DIR / "baseline" / "submitted_text.tex"
# Markup with no visible text: it may sit outside \rev{} without hiding a change.
_INVISIBLE = ("\\label", "\\begin{adjustwidth", "\\end{adjustwidth", "\\small", "}\\label",
              "\\includegraphics", "\\begin{tabular}", "\\par\\noindent{\\footnotesize{")


def test_every_change_against_the_submitted_text_renders_blue() -> None:
    """Text outside \\rev{} must appear verbatim in the baseline's own text outside \\rev{}."""
    baseline = " ".join(_outside_rev(_TEX_COMMENT_RE.sub("", BASELINE.read_text(encoding="utf-8"))
                                     .replace("\\rev{", "\x00\\rev{")).split())
    body = _reader_text(_tex())
    marked = body.replace("\\rev{", "\x00\\rev{")
    pieces = [" ".join(p.split()) for line in _outside_rev(marked).splitlines() for p in line.split("\x00")]
    black = [p for p in pieces if len(p) > 2 and p not in baseline and not p.startswith(_INVISIBLE)]
    assert black == []


# --- Number coverage ---------------------------------------------------------------------

# Numbers no tracked artifact holds. Each is a constant, a literature value, an affiliation, or a
# value whose source is local only; a new measured number belongs in an artifact, not here.
_UNTRACKED_NUMBERS = {
    "0.004": "AUC gain A15 (0.924) minus A1 (0.920)",
    "0.456": "ImageNet normalisation mean (constant)",
    "0.485": "ImageNet normalisation mean (constant)",
    "1.05": "TTA scale range 0.95-1.05 (config.yaml)",
    "2.7": "TikZ architecture diagram spacing (2.7cm)",
    "3.13": "Python 3.13 (requirements-lock.txt)",
    "6.3": "incidence, roberts2023bts",
    "100,000": "incidence denominator, roberts2023bts",
    "512": "synthetic output resolution 512x512",
    "2048": "Inception-v3 feature dimension",
    "1918": "affiliation name",
    "21.11": "funding contract date",
    "331722": "funding SMIS code",
    "390093": "funding contract number",
}


def _numeric_values(payload: Any) -> list[float]:
    if isinstance(payload, dict):
        return [v for item in payload.values() for v in _numeric_values(item)]
    if isinstance(payload, list):
        return [v for item in payload for v in _numeric_values(item)]
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        return [float(payload)]
    if isinstance(payload, str):
        try:
            return [float(payload)]
        except ValueError:
            return []
    return []


def _traceable_numbers() -> set[str]:
    """Every rendering (0-4 decimals, as fraction or percent) of a tracked artifact's numbers.

    A net for decimals and thousands: small integers (e.g. 55) render from unrelated values by
    chance, so a wrong rounded percentage needs its own derivation test, as the 56% one has.
    """
    values = [v for path in RESULTS.glob("*.json") for v in _numeric_values(json.loads(path.read_text()))]
    values += [v for path in RESULTS.glob("*.csv") if "predictions" not in path.name
               for v in _numeric_values(_csv(path.name))]
    provenance = REPO_ROOT / "outputs" / "provenance"
    for name in ("stage1_training_summary.json", "synthetic_generation_summary.json"):
        values += _numeric_values(json.loads((provenance / name).read_text(encoding="utf-8")))
    # Derived values the manuscript prints, each checked by its own test above.
    values += [v for cost in _expected_costs().values() for v in cost.values()]
    values += [run["wall_clock_seconds"] / 60 for run in STAGE1_RUNS.values() if "wall_clock_seconds" in run]
    splits = _json("dataset_audit.json")["splits"].values()
    totals = {k: sum(s[k] for s in splits) for k in ("images", "unique_patients", "pneumothorax", "normal")}
    values += [*totals.values(), 100 * totals["pneumothorax"] / totals["images"]]
    gen = json.loads((provenance / "synthetic_generation_summary.json").read_text(encoding="utf-8"))
    values += [gen["total_seeds"] * gen["num_variations"]]
    return {f"{scale * abs(v):.{d}f}" for v in values if v == v and abs(v) != float("inf")
            for scale in (1, 100) for d in range(5)}


def test_every_manuscript_number_traces_to_an_artifact_or_a_stated_reason() -> None:
    body = _reader_text(_tex()).replace("SHA-256", "SHA")
    body = re.sub(r"\\(ref|cite|label|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}", "", body)
    numbers = re.findall(r"(?<![\w.])\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?", body)
    traceable = _traceable_numbers()
    untraced = sorted({n for n in numbers if n.replace("{,}", "").replace(",", "") not in traceable
                       and n.replace("{,}", ",") not in _UNTRACKED_NUMBERS})
    assert untraced == []
    stale = [n for n in _UNTRACKED_NUMBERS if n not in {m.replace("{,}", ",") for m in numbers}]
    assert stale == []


AUDIT = REPO_ROOT / "docs" / "references-audit.md"


def test_every_cited_key_has_exactly_one_audit_record() -> None:
    cited = {k.strip() for group in re.findall(r"\\cite\{([^}]*)\}", _tex()) for k in group.split(",")}
    rows = re.findall(r"^\| `([^`]+)` \|", AUDIT.read_text(encoding="utf-8"), re.M)
    assert len(rows) == len(set(rows))
    assert (sorted(cited - set(rows)), sorted(set(rows) - cited)) == ([], [])


def test_prose_quotes_the_a13_run_that_table_4_and_table_7_print():
    """Every sentence that quotes A13 uses the same run as its Table 4 and Table 7 rows."""
    run = _json("A13_Tiered_ArkPlus.json")
    sens = f3(run["metrics"]["sensitivity"])
    coverage = run["conformal_empirical_coverage"]
    tex = " ".join(_tex().split())
    for phrase in (
        f"95.0--{pct(coverage)} empirical coverage",  # abstract
        f"(0.727 versus {sens})",  # Section 5.1
        f"sensitivity to {sens} while",  # discussion
        f"(0.950--{f3(coverage)})",  # Section 5.4
        f"A13 for {pct(run['conformal_singleton_rate'])}",
        f"(20.6--{pct(run['flagged_for_review_rate'])} of all test radiographs)",
        f"46.8--{pct(run['conformal_two_class_rate'])} of cases",  # limitations
    ):
        assert phrase in tex, phrase
    letter = RESPONSE.read_text(encoding="utf-8")
    for phrase in (
        f"{f3(coverage)} (A13)",
        f"{100 * run['conformal_singleton_rate']:.1f}%, and 53.2%",
        f"{100 * run['flagged_for_review_rate']:.1f}% (A13)",
        f"(now {sens} and {f3(run['metrics']['specificity'])})",
    ):
        assert phrase in letter, phrase
