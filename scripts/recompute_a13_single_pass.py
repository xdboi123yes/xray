"""Recompute Tables 5, 6 and 10 and Figure 3 for A13 from its per-image CSV (CPU only).

The published versions of these analyses use the single-pass static cascade
(``tiered_predictions.csv``: tau = 0.75, one Tier 2 forward). This script runs the same
analysis functions on the A13 cascade (dynamic routing, MC 20 x TTA 10, temperature-scaled
Tier 2) and writes them to their own directory, so both versions can be compared side by side:

- Table 5, cascade block: Tier 1 MobileNetV2 vs the A13 cascade (patient-clustered bootstrap).
  The backbone block (EfficientNet-B4 vs Swin-B, Tier 2 on every image) does not depend on the
  cascade and is not recomputed.
- Table 6 and Figure 3: before = Tier 1 kept + raw Tier 2 on escalated cases; after = the A13
  cascade probability (Tier 1 kept + temperature-scaled Tier 2). Tier 1 is raw in both, as in A13.
- Table 10: the clinical threshold sweep on the A13 cascade probability.

Usage::

    python -m scripts.recompute_a13_single_pass \
        [--predictions outputs/results/A13_Tiered_ArkPlus_predictions.csv] \
        [--output-dir outputs/results/a13_single_pass] [--n-iterations 2000]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tcrp.evaluation.provenance import result_source, write_source_sidecar

from scripts.revision_experiments import run_calibration_report, run_threshold_sweep
from scripts.statistical_tests import _extract_patient_ids, _write_csv, run_comparison

PUBLISHED_DIR = Path(_PROJECT_ROOT) / "outputs" / "results"
DEFAULT_PREDICTIONS = PUBLISHED_DIR / "A13_Tiered_ArkPlus_predictions.csv"
DEFAULT_OUTPUT_DIR = PUBLISHED_DIR / "a13_single_pass"
INPUTS_NAME = "A13_analysis_inputs.csv"
REQUIRED_COLUMNS = (
    "image_id", "y_true", "tier1_prob", "escalated", "tier2_prob_raw", "tier2_prob_cal",
    "tiered_prob",
)


def analysis_inputs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Map the A13 per-image records onto the columns the single-pass analyses read."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(predictions.columns))
    if missing:
        raise SystemExit(
            f"A13 predictions lack {missing}; rerun the batched A13 evaluator (ticket 14) first"
        )
    if predictions["escalated"].dtype != bool:
        raise SystemExit("A13 predictions: the escalated column must hold only True/False")
    escalated = predictions["escalated"]
    for column in ("tier1_prob", "tiered_prob"):
        if predictions[column].isna().any():
            raise SystemExit(f"A13 predictions hold missing {column} values")
    if predictions.loc[escalated, ["tier2_prob_raw", "tier2_prob_cal"]].isna().any().any():
        raise SystemExit("A13 predictions hold an escalated image without Tier 2 probabilities")
    return pd.DataFrame(
        {
            "image_id": predictions["image_id"],
            "y_true": predictions["y_true"].astype(int),
            "tier1_prob": predictions["tier1_prob"],
            "tiered_prob": predictions["tiered_prob"],
            "prob_uncal": predictions["tier2_prob_raw"].where(escalated, predictions["tier1_prob"]),
            "prob_cal": predictions["tiered_prob"],
        }
    )


def recompute(
    predictions_csv: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_iterations: int = 2000,
    seed: int = 42,
) -> Path:
    """Write the A13 versions of Tables 5, 6 and 10 and Figure 3 to ``output_dir``; return it."""
    out = Path(output_dir)
    if out.resolve() == PUBLISHED_DIR.resolve():
        raise SystemExit(f"{out} holds the published single-pass results; choose another directory")
    out.mkdir(parents=True, exist_ok=True)

    inputs = analysis_inputs(pd.read_csv(predictions_csv))
    inputs_csv = out / INPUTS_NAME
    inputs.to_csv(inputs_csv, index=False)
    write_source_sidecar(
        inputs_csv,
        result_source(
            "scripts/recompute_a13_single_pass.py",
            [str(predictions_csv)],
            prob_uncal="Tier 1 raw on kept cases, Tier 2 raw (T = 1, same MC x TTA draws) on escalated",
            prob_cal="A13 tiered_prob: Tier 1 raw on kept cases, Tier 2 temperature-scaled on escalated",
        ),
    )

    # Table 5, cascade block.
    comparison = run_comparison(
        inputs["y_true"].to_numpy(),
        inputs["tier1_prob"].to_numpy(dtype=float),
        inputs["tiered_prob"].to_numpy(dtype=float),
        "MobileNetV2 (T1)",
        "Tiered System",
        n_iterations=n_iterations,
        seed=seed,
        patient_ids=_extract_patient_ids(inputs["image_id"]),
    )
    stats_csv = out / "statistical_comparison.csv"
    _write_csv([comparison], str(stats_csv))
    write_source_sidecar(
        stats_csv,
        result_source(
            "scripts/recompute_a13_single_pass.py",
            [str(inputs_csv)],
            resampling_unit="patient",
            n_iterations=n_iterations,
            seed=seed,
            multiplicity="Holm-Bonferroni across the five metrics of the comparison",
        ),
    )

    # Table 6 and Figure 3; Table 10.
    run_calibration_report(
        str(inputs_csv),
        output_json=str(out / "calibration_summary.json"),
        output_fig=str(out / "reliability_diagram_15bin.png"),
    )
    run_threshold_sweep(str(inputs_csv), output_csv=str(out / "clinical_threshold_sweep.csv"))
    return out


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", default=str(DEFAULT_PREDICTIONS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n-iterations", type=int, default=2000,
                        help="Bootstrap resamples (2,000 as in the published Table 5)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not os.path.exists(args.predictions):
        raise SystemExit(f"{args.predictions} not found - run the A13 evaluator first")
    out = recompute(args.predictions, args.output_dir, n_iterations=args.n_iterations, seed=args.seed)
    print(f"A13 versions of Tables 5, 6, 10 and Figure 3 written to {out}")


if __name__ == "__main__":
    main()
