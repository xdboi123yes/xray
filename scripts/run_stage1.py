"""Stage 1 runner: patient-disjoint splits, synthetic batches, the eight checkpoints, routing threshold.

Every hyperparameter comes from ``config.yaml``. The last step writes
``outputs/provenance/stage1_training_summary.json`` (training histories and SHA-256 of every
checkpoint), which Stage 2 checks before it evaluates anything. Steps resume after an interruption
(see ``scripts/pipeline.py``).

    python -m scripts.run_stage1 --image-dir /content/nih_data/images [--drive-sync-dir DIR]
    python -m scripts.run_stage1 --rerun train_A15
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tcrp.config import Settings, get_settings
from tcrp.data.splits import PROTOCOL_VERSION
from tcrp.evaluation.provenance import compute_file_sha256

from scripts.pipeline import (
    Stage,
    Step,
    build_rerun_plan,
    forget_completions,
    load_state,
    run,
    save_state,
)

SUMMARY_PATH = "outputs/provenance/stage1_training_summary.json"
STAGE1 = Stage("stage1", "outputs/provenance/stage1_state.json", "outputs/logs/stage1",
               sync_dirs=("outputs/figures",))
SPLITS = tuple(f"data/processed/{s}.csv" for s in ("train", "val", "calibration", "test"))
SPLIT_MANIFEST = "outputs/provenance/split_manifest.json"
SYNTHETIC = ("data/synthetic/synthetic_metadata.csv", "data/synthetic/fid_log.csv",
             "data/synthetic/generation_complete.json")
THRESHOLD = "outputs/models/tier1_mobilenet_threshold.json"


def _run_outputs(settings: Settings, name: str) -> tuple[str, ...]:
    spec = settings.runs[name]
    run_dir = f"{settings.paths.models}/{spec.run_name}"
    return (f"{run_dir}/best_model.pth", f"{run_dir}/training_history.json",
            *((spec.checkpoint,) if spec.checkpoint else ()))


def build_stage1_plan(python: str = sys.executable, image_dir: str | None = None,
                      settings: Settings | None = None, drive_dir: Path | None = None) -> list[Step]:
    """Return the ordered Stage 1 plan: data first, then training, threshold, and the summary.

    With ``drive_dir``, synthetic generation also checkpoints its accepted images there after every
    batch, so a new session can restore them and resume.
    """
    settings = settings or get_settings()
    py = (python, "-u")
    synthetic_sync = ("--drive-sync-dir", str(drive_dir / settings.paths.data_synthetic)) if drive_dir else ()
    steps = [
        Step("splits",
             (*py, "scripts/preprocess.py", *(("--image-dir", image_dir) if image_dir else ())),
             inputs=("data/raw/Data_Entry_2017.csv",), outputs=(*SPLITS, SPLIT_MANIFEST)),
        Step("synthetic_generation",
             (*py, "scripts/generate_synthetics.py", "--resume", *synthetic_sync,
              "--qualitative-grid-path", "outputs/figures/synthetic_quality_grid.png"),
             inputs=("data/processed/train.csv",),
             outputs=(*SYNTHETIC, "outputs/provenance/synthetic_generation_summary.json")),
    ]
    for name, spec in settings.runs.items():
        inputs: tuple[str, ...] = ("data/processed/train.csv", "data/processed/val.csv")
        if spec.use_synthetic:
            inputs += (SYNTHETIC[0],)
        steps.append(Step(f"train_{name}", (*py, "scripts/train.py", "--run", name),
                          inputs=inputs, outputs=_run_outputs(settings, name)))
        if name == "tier1":
            steps.append(Step("routing_threshold", (*py, "scripts/calibrate.py", "threshold"),
                              inputs=(str(spec.checkpoint), "data/processed/val.csv"), outputs=(THRESHOLD,)))
    trained = tuple(out for s in steps if s.name.startswith("train_") for out in s.outputs)
    steps.append(Step("stage1_summary", (*py, "-m", "scripts.run_stage1", "--summary-only"),
                      inputs=(*trained, THRESHOLD), outputs=(SUMMARY_PATH,)))
    return steps


def write_stage1_summary(root: Path, settings: Settings) -> None:
    """Collect each run's training history and pin every checkpoint Stage 2 may read."""
    models, digests = {}, {}
    for name, spec in settings.runs.items():
        run_dir = root / settings.paths.models / spec.run_name
        models[name] = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
        for path in (run_dir / "best_model.pth", *((root / spec.checkpoint,) if spec.checkpoint else ())):
            digests[str(path.relative_to(root))] = compute_file_sha256(path)
    digests[THRESHOLD] = compute_file_sha256(root / THRESHOLD)
    summary = {
        "protocol": PROTOCOL_VERSION,
        "models": models,
        "routing_threshold": json.loads((root / THRESHOLD).read_text(encoding="utf-8")),
        "checkpoint_sha256": digests,
        "total_training_wall_clock_seconds": round(sum(m.get("wall_clock_seconds", 0.0) for m in models.values()), 2),
    }
    (root / SUMMARY_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / SUMMARY_PATH).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", default=None, help="Flat folder of NIH PNGs (default: config paths.image_dir).")
    parser.add_argument("--drive-sync-dir", type=Path, default=None, help="Mirror each step's outputs here.")
    parser.add_argument("--rerun", nargs="+", default=None, metavar="STEP",
                        help="Re-run these steps and every later step built from their outputs.")
    parser.add_argument("--summary-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    root, settings = Path.cwd(), get_settings()
    if args.summary_only:
        write_stage1_summary(root, settings)
        return
    plan = build_stage1_plan(image_dir=args.image_dir, settings=settings, drive_dir=args.drive_sync_dir)
    if args.rerun:
        plan = build_rerun_plan(plan, args.rerun)
        state = load_state(root, STAGE1.state_path)
        forget_completions(state, plan)
        save_state(root, STAGE1.state_path, state)
    sys.exit(run(plan, root, STAGE1, args.drive_sync_dir))


if __name__ == "__main__":
    main()
