"""Stage 2 runner: calibration, every evaluation, analyses, figures, latency benchmark, provenance.

Runs after Stage 1 (``scripts/run_stage1.py``) or after the released checkpoints are downloaded.
The checkpoints are first checked against the SHA-256 digests in ``stage1_training_summary.json``,
so Stage 2 can never silently evaluate a retrained or corrupted model. Steps resume like Stage 1
(see ``scripts/pipeline.py``).

Usage (from the repo root)::

    python -m scripts.run_stage2 [--drive-sync-dir DIR] [--chexpert-cache-dir DIR]
    python -m scripts.run_stage2 --rerun eval_A14 eval_A14b [--drive-sync-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tcrp.data.splits import PROTOCOL_VERSION
from tcrp.evaluation.provenance import check_result_files, compute_file_sha256

from scripts.pipeline import (
    Stage,
    Step,
    forget_completions,
    load_state,
    pending_steps,
    run,
    save_state,
    select_steps,
)

STATE_PATH = "outputs/provenance/stage2_state.json"
STAGE1_SUMMARY_PATH = "outputs/provenance/stage1_training_summary.json"
LOG_DIR = "outputs/logs/stage2"
STAGE2 = Stage("stage2", STATE_PATH, LOG_DIR,
               sync_dirs=("outputs/results", "outputs/figures", "outputs/provenance", "paper"))

T1 = "outputs/models/best_tier1_mobilenet.pth"
EFF = "outputs/models/best_tier2_efficientnet.pth"
ARK = "outputs/models/best_tier2_ark_plus.pth"
THRESHOLD = "outputs/models/tier1_mobilenet_threshold.json"
TEMPERATURE = "outputs/results/temperature.pt"
Q_HAT = "outputs/results/q_hat.pt"
Q_HAT_ARK = "outputs/results/q_hat_ark_plus.pt"
TEST_CSV = "data/processed/test.csv"
CHEXPERT_CSV = "data/processed/chexpert_test.csv"
CHEXPERT_LARGE_CSV = "data/processed/chexpert_large_test.csv"
ARK_PRED = "outputs/results/tiered_predictions.csv"
ARK_VAL_PRED = "outputs/results/val_predictions.csv"
EFF_PRED = "outputs/results/tiered_predictions_efficientnet.csv"

# Artifacts Stage 1 produces (or the release and scripts.preprocess restore) before Stage 2 starts.
STAGE1_INPUTS: tuple[str, ...] = (
    "data/raw/Data_Entry_2017.csv",
    "data/processed/train.csv",
    "data/processed/val.csv",
    "data/processed/calibration.csv",
    TEST_CSV,
    "outputs/provenance/split_manifest.json",
    STAGE1_SUMMARY_PATH,
    "data/synthetic/fid_log.csv",
    "data/synthetic/synthetic_metadata.csv",
    "data/synthetic/generation_complete.json",
    T1,
    EFF,
    ARK,
    THRESHOLD,
    "outputs/models/A8_NoSynthetic/best_model.pth",
    "outputs/models/A9_NoAugmentation/best_model.pth",
    "outputs/models/A11_ArkPlus_Only_NoMCTTA/best_model.pth",
    "outputs/models/A12_ArkPlus_Only_MC_TTA/best_model.pth",
    "outputs/models/A15_Mixup_Cutmix/best_model.pth",
)

# The checkpoints (and routing threshold) Stage 2 evaluates, each pinned by the Stage 1 summary.
STAGE1_CHECKPOINTS: tuple[str, ...] = tuple(p for p in STAGE1_INPUTS if p.startswith("outputs/models/"))

# (ablation id, run name, extra weight inputs) evaluated by scripts/evaluate_ablation.py.
_ABLATION_EVALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("A1", "A1_Tier1_Only", (T1,)),
    ("A2", "A2_Tier2_EfficientNet_Only", (EFF,)),
    ("A3", "A3_Tiered_Static", (T1, EFF)),
    ("A4", "A4_Tiered_Dynamic", (T1, EFF)),
    ("A5", "A5_Tiered_MC_Only", (T1, EFF)),
    ("A5b", "A5b_Tiered_TTA_Only", (T1, EFF)),
    ("A6", "A6_Tiered_MC_TTA", (T1, EFF)),
    ("A7", "A7_Tiered_Conformal", (T1, EFF)),
    ("A8", "A8_NoSynthetic", (T1, "outputs/models/A8_NoSynthetic/best_model.pth")),
    ("A9", "A9_NoAugmentation", (T1, "outputs/models/A9_NoAugmentation/best_model.pth")),
    ("A10", "A10_Always_Tier2", (EFF,)),
    ("A11", "A11_ArkPlus_Only_NoMCTTA", ("outputs/models/A11_ArkPlus_Only_NoMCTTA/best_model.pth",)),
    ("A12", "A12_ArkPlus_Only_MC_TTA", ("outputs/models/A12_ArkPlus_Only_MC_TTA/best_model.pth",)),
    ("A15", "A15_Mixup_Cutmix", (T1, "outputs/models/A15_Mixup_Cutmix/best_model.pth")),
)


# Images per full run: NIH test, NIH test + val (prediction exports), CheXpert cohorts.
_N_TEST, _N_VAL, _N_CHX_LARGE = 4850, 3259, 4000


def _smoke_profile(name: str) -> tuple[str, int | None]:
    # A14 runs in full: 202 images, and a subsample may hold no positive to derive the
    # Youden threshold that A14b recalibrates from.
    if name in ("calibrate_temperature", "calibrate_conformal", "prepare_chexpert", "eval_A14"):
        return "run", None
    if name == "eval_A14b":
        return "scale", _N_CHX_LARGE
    if name.startswith("eval_"):
        return "scale", _N_TEST
    if name.startswith("predictions_"):
        return "scale", _N_TEST + _N_VAL
    return "skip", None


def build_stage2_plan(
    python: str = sys.executable,
    n_boot: int = 2000,
    mc_passes: int = 20,
    tta_passes: int = 10,
    micro_batch: int = 512,
    batch_size: int = 16,
    num_workers: int = 8,
    n_permutations: int = 10,
    chexpert_cache_dir: str | None = None,
) -> list[Step]:
    """Return the ordered Stage 2 plan: calibration first, provenance gate last."""
    py = (python, "-u")
    calibrated = (TEMPERATURE, Q_HAT)
    steps: list[Step] = [
        Step(
            "calibrate_temperature",
            (*py, "scripts/calibrate.py", "temperature"),
            inputs=(EFF, "data/processed/val.csv"),
            outputs=(TEMPERATURE, "outputs/figures/reliability_tier2_eff.png"),
        ),
        Step(
            "calibrate_conformal",
            (*py, "scripts/calibrate.py", "conformal"),
            inputs=(TEMPERATURE, "data/processed/calibration.csv"),
            outputs=(Q_HAT, "outputs/results/conformal_calibration_summary.json"),
        ),
    ]
    for ablation_id, run_name, weights in _ABLATION_EVALS:
        steps.append(
            Step(
                f"eval_{ablation_id}",
                (
                    *py, "scripts/evaluate_ablation.py", "--ablation", ablation_id,
                    "--batch-size", str(batch_size), "--micro-batch", str(micro_batch),
                    "--num-workers", str(num_workers), "--amp",
                    "--mc-passes", str(mc_passes), "--tta-passes", str(tta_passes),
                ),
                inputs=(TEST_CSV, *calibrated, *weights),
                outputs=(f"outputs/results/{run_name}.json",),
            )
        )
    steps += [
        Step(
            "eval_A13",
            (*py, "scripts/evaluate_tiered.py", "--run-name", "A13_Tiered_ArkPlus",
             "--tier2-backbone", "ark_plus", "--dynamic-threshold", "true",
             "--batch-size", str(batch_size), "--micro-batch", str(micro_batch),
             "--num-workers", str(num_workers), "--amp"),
            inputs=(TEST_CSV, T1, ARK, THRESHOLD, *calibrated),
            outputs=(
                "outputs/results/A13_Tiered_ArkPlus.json",
                "outputs/results/A13_Tiered_ArkPlus_predictions.csv",
                "outputs/results/A13_Tiered_ArkPlus_predictions.csv.source.json",
                Q_HAT_ARK,
            ),
        ),
        Step(
            "prepare_chexpert",
            (*py, "scripts/prepare_chexpert.py",
             *(("--drive-cache-dir", chexpert_cache_dir) if chexpert_cache_dir else ())),
            outputs=(CHEXPERT_CSV, CHEXPERT_LARGE_CSV),
        ),
        Step(
            "eval_A14",
            (*py, "scripts/evaluate_chexpert.py", "--run-name", "A14_CheXpert_ZeroShot",
             "--tier2-backbone", "ark_plus", "--csv", CHEXPERT_CSV, "--n-bootstrap", str(n_boot)),
            inputs=(CHEXPERT_CSV, T1, ARK, Q_HAT_ARK),
            outputs=("outputs/results/A14_CheXpert_ZeroShot.json",),
        ),
        Step(
            "eval_A14b",
            (*py, "scripts/evaluate_chexpert.py", "--run-name", "A14b_CheXpert_Large_ZeroShot",
             "--tier2-backbone", "ark_plus", "--csv", CHEXPERT_LARGE_CSV, "--n-bootstrap", str(n_boot),
             "--recalibrate-from", "outputs/results/A14_CheXpert_ZeroShot.json"),
            inputs=(CHEXPERT_LARGE_CSV, T1, ARK, Q_HAT_ARK, "outputs/results/A14_CheXpert_ZeroShot.json"),
            outputs=("outputs/results/A14b_CheXpert_Large_ZeroShot.json",),
        ),
        Step(
            "predictions_arkplus",
            (*py, "scripts/export_predictions.py", "--tier2-backbone", "ark_plus",
             "--mc-passes", str(mc_passes), "--output", ARK_PRED, "--val-output", ARK_VAL_PRED),
            inputs=(TEST_CSV, T1, ARK, THRESHOLD),
            outputs=(ARK_PRED, ARK_VAL_PRED),
        ),
        Step(
            "predictions_efficientnet",
            (*py, "scripts/export_predictions.py", "--tier2-backbone", "efficientnet_b4",
             "--mc-passes", str(mc_passes), "--output", EFF_PRED,
             "--val-output", "outputs/results/val_predictions_efficientnet.csv"),
            inputs=(TEST_CSV, T1, EFF, THRESHOLD),
            outputs=(EFF_PRED, "outputs/results/val_predictions_efficientnet.csv"),
        ),
    ]
    eval_jsons = tuple(o for s in steps if s.name.startswith("eval_") for o in s.outputs if o.endswith(".json"))
    steps += [
        Step(
            "ablation_json",
            (*py, "scripts/build_ablation_json.py"),
            inputs=eval_jsons,
            outputs=("outputs/results/ablation.json",),
        ),
        Step(
            "statistical_tests",
            (*py, "scripts/statistical_tests.py", "--n-iterations", str(n_boot)),
            inputs=(ARK_PRED, EFF_PRED),
            outputs=("outputs/results/statistical_comparison.csv",),
        ),
        Step(
            "compare_models",
            (*py, "scripts/compare_models.py", "--n-iterations", str(n_boot)),
            inputs=(ARK_PRED,),
            outputs=("outputs/results/model_comparison_bootstrap.csv",),
        ),
        Step(
            "revision_experiments",
            (*py, "scripts/revision_experiments.py", "--all", "--require-inputs",
             "--test-predictions", ARK_PRED, "--val-predictions", ARK_VAL_PRED,
             "--n-permutations", str(n_permutations)),
            inputs=(ARK_PRED, ARK_VAL_PRED, "data/synthetic/fid_log.csv"),
            outputs=(
                "outputs/results/dataset_audit.json",
                "outputs/results/routing_grid_val.csv",
                "outputs/results/order_sensitivity.json",
                "outputs/results/clinical_threshold_sweep.csv",
                "outputs/results/calibration_summary.json",
                "outputs/figures/reliability_diagram_15bin.png",
                "outputs/results/synthetic_audit.json",
            ),
        ),
        Step(
            "figures",
            (*py, "scripts/build_figures.py"),
            inputs=("outputs/results/ablation.json", "outputs/results/A13_Tiered_ArkPlus.json",
                    "outputs/results/A14_CheXpert_ZeroShot.json",
                    "outputs/results/A14b_CheXpert_Large_ZeroShot.json"),
            outputs=("paper/ablation_overview.png", "paper/cross_dataset_generalization.png",
                     "paper/reliability_diagram_15bin.png", "paper/synthetic_quality_grid.png"),
        ),
        Step(
            "benchmark_latency",
            (*py, "scripts/benchmark_latency.py", "--mc-passes", str(mc_passes),
             "--tta-passes", str(tta_passes), "--output", "outputs/results/benchmark_latency.json",
             "--escalation-from", "outputs/results/A13_Tiered_ArkPlus.json"),
            inputs=(T1, EFF, ARK, "outputs/results/A13_Tiered_ArkPlus.json"),
            outputs=("outputs/results/benchmark_latency.json",),
        ),
    ]
    steps = [replace(s, smoke=_smoke_profile(s.name)[0], full_n=_smoke_profile(s.name)[1]) for s in steps]
    produced = tuple(dict.fromkeys(o for s in steps for o in s.outputs))
    steps.append(
        Step(
            "provenance_gate",
            (*py, "scripts/verify_provenance.py"),
            inputs=produced,
            outputs=("outputs/provenance/requirements-lock.txt", "outputs/provenance/rerun_manifest.json"),
        )
    )
    return steps


def build_smoke_plan(plan: list[Step], n_images: int) -> list[Step]:
    """Steps a smoke rehearsal runs: calibration/data prep as-is, every evaluation on ``n_images``."""
    return [
        replace(s, argv=(*s.argv, "--limit", str(n_images))) if s.smoke == "scale" else s
        for s in plan
        if s.smoke != "skip"
    ]


def run_smoke(plan: list[Step], root: Path, n_images: int) -> dict[str, Any]:
    """Rehearse ``plan`` (already a smoke plan) and extrapolate each step to a full run.

    Every step must exit 0, write its outputs, and hold only finite numbers. Outputs of
    ``scale`` steps are deleted afterwards so no subsampled result can pass for a real one.
    """
    if load_state(root, STATE_PATH).get("completed"):
        raise SystemExit(f"[smoke] {STATE_PATH} records a real Stage 2 run; smoke would clobber its outputs.")
    log_dir = root / "outputs/logs/stage2_smoke"
    log_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    try:
        for step in plan:
            log_path = log_dir / f"{step.name}.log"
            t0 = time.time()
            with log_path.open("w") as log:
                rc = subprocess.call(list(step.argv), cwd=root, stdout=log, stderr=subprocess.STDOUT)
            seconds = round(time.time() - t0, 2)
            missing = [p for p in step.outputs if not (root / p).is_file()]
            problems = ([f"rc={rc}"] if rc else []) + ([f"missing {missing}"] if missing else [])
            problems += check_result_files(root / p for p in step.outputs if (root / p).is_file())
            if not problems:
                for p in step.outputs:
                    if p.endswith(".json") and (root / p).is_file():
                        try:
                            payload = json.loads((root / p).read_text(encoding="utf-8"))
                        except json.JSONDecodeError as exc:
                            problems.append(f"{Path(p).name}: invalid JSON ({exc})")
                            continue
                        if isinstance(payload, dict) and payload.get("dynamic_threshold") and payload.get("percent_tier2") == 0.0:
                            problems.append(f"{Path(p).name}: 0% escalated under dynamic routing (use --smoke >= 128 so W=50 activates)")
            estimate = seconds * step.full_n / n_images if step.smoke == "scale" and step.full_n else seconds
            rows.append({"step": step.name, "status": "failed" if problems else "ok", "seconds": seconds,
                         "estimated_full_seconds": round(estimate, 2), "detail": "; ".join(problems)})
            print(f"[smoke] {rows[-1]['status'].upper():<6} {step.name:<26} {seconds:>8.1f}s "
                  f"-> full ~{estimate / 3600:.2f} h {rows[-1]['detail']}", flush=True)
            if rc != 0:
                break
    finally:
        for step in plan:
            if step.smoke == "scale":
                for out in step.outputs:
                    (root / out).unlink(missing_ok=True)
    report = {"n_images": n_images, "green": all(r["status"] == "ok" for r in rows) and len(rows) == len(plan),
              "estimated_full_hours": round(sum(r["estimated_full_seconds"] for r in rows) / 3600, 2), "steps": rows}
    (log_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[smoke] {'GREEN' if report['green'] else 'RED'}: ~{report['estimated_full_hours']} h for the "
          f"rehearsed steps (upper bound; fixed per-step overhead is extrapolated too)", flush=True)
    return report


def verify_stage1_inputs(root: Path, summary_path: Path) -> list[str]:
    """Check every checkpoint Stage 2 reads against its digest in the Stage 1 summary."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary.get("protocol") != PROTOCOL_VERSION:
        return [f"Stage 1 protocol mismatch: expected {PROTOCOL_VERSION!r}, got {summary.get('protocol')!r}"]
    recorded = summary.get("checkpoint_sha256", {})
    errors: list[str] = []
    for rel in STAGE1_CHECKPOINTS:
        path = root / rel
        if rel not in recorded:
            errors.append(f"Stage 1 summary records no digest for {rel}")
        elif not path.is_file():
            errors.append(f"Stage 1 artifact missing: {rel}")
        elif compute_file_sha256(path) != recorded[rel]:
            errors.append(f"Stage 1 SHA-256 mismatch: {rel}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive-sync-dir", type=Path, default=None,
                        help="Copy each step's outputs here when it finishes (a Google Drive folder).")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--tta-passes", type=int, default=10)
    parser.add_argument("--micro-batch", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--chexpert-cache-dir", default=None,
                        help="Drive folder caching the CheXpert valid/ and large_sample/ images.")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="Rehearse calibration + every evaluation on N images, report NaNs and "
                             "extrapolated runtimes, then discard the subsampled outputs.")
    parser.add_argument("--rerun", nargs="+", default=None, metavar="STEP",
                        help="Re-run these steps of a finished run plus every step built from their "
                             "outputs (e.g. --rerun eval_A14 eval_A14b); other results stay as they are.")
    parser.add_argument("--stop-after", default=None, metavar="STEP",
                        help="Stop once STEP finishes; later steps keep their outputs and completion "
                             "records (e.g. --rerun eval_A13 --stop-after eval_A13).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the steps this launch would run and exit without running or "
                             "changing anything.")
    parser.add_argument("--skip-stage1-check", action="store_true",
                        help="Do not verify Stage 1 checkpoint hashes (never for paper runs).")
    args = parser.parse_args()

    root = Path.cwd()
    plan = build_stage2_plan(
        n_boot=args.n_boot, mc_passes=args.mc_passes, tta_passes=args.tta_passes,
        micro_batch=args.micro_batch, num_workers=args.num_workers,
        chexpert_cache_dir=args.chexpert_cache_dir,
    )
    if args.smoke is not None and (args.rerun or args.stop_after):
        sys.exit("[stage2] --smoke rehearses the whole plan; drop --rerun and --stop-after")
    try:
        selected = select_steps(plan, args.rerun, args.stop_after)
    except ValueError as exc:
        sys.exit(f"[stage2] {exc}")
    if args.dry_run:
        steps = selected if args.rerun else pending_steps(selected, root, load_state(root, STATE_PATH))
        print(f"[stage2] DRY RUN would run: {' '.join(s.name for s in steps) or '(nothing)'}", flush=True)
        sys.exit(0)

    missing = [p for p in STAGE1_INPUTS if not (root / p).is_file()]
    if missing:
        sys.exit(f"[stage2] Stage 1 artifacts missing; restore them from Drive first: {missing}")
    if not args.skip_stage1_check:
        errors = verify_stage1_inputs(root, root / STAGE1_SUMMARY_PATH)
        if errors:
            sys.exit("[stage2] Stage 1 verification failed: " + "; ".join(errors))
        print("[stage2] Stage 1 checkpoints match stage1_training_summary.json SHA-256 digests.", flush=True)

    if args.smoke is not None:
        sys.exit(0 if run_smoke(build_smoke_plan(plan, args.smoke), root, args.smoke)["green"] else 1)
    if args.rerun:
        state = load_state(root, STATE_PATH)
        forget_completions(state, selected)
        save_state(root, STATE_PATH, state)
        print(f"[stage2] RERUN {' '.join(s.name for s in selected)}", flush=True)
    sys.exit(run(selected, root, STAGE2, args.drive_sync_dir))


if __name__ == "__main__":
    main()
