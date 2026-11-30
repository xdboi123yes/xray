"""CLI script to generate multi-batch FID-gated Synthetic Augmentation Batches.

Iterates across Patient-Disjoint Partition training pneumothorax seeds (both
isolated and comorbid positive cases by default), generates Stable Diffusion
img2img variations, evaluates each batch with Inception-v3 FID against real
training pneumothorax radiographs, logs batch metrics, routes images into
accepted/rejected directories, persists accepted metadata and a qualitative
comparison grid, and supports crash-safe checkpoint/resume.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tcrp.config import Settings, get_settings
from tcrp.data.synthetic import (
    MultiBatchGenerationSummary,
    SyntheticBatchPipeline,
    SyntheticGenerationConfig,
)


def _resolve_default_image_dir(settings: Settings) -> str:
    image_dir_txt = os.path.join(settings.paths.data_processed, "image_dir.txt")
    if os.path.exists(image_dir_txt):
        with open(image_dir_txt, encoding="utf-8") as fh:
            resolved = fh.read().strip()
            if resolved:
                return resolved
    return settings.paths.image_dir


def write_generation_summary(
    args: argparse.Namespace, summary: MultiBatchGenerationSummary, wall_clock_seconds: float
) -> None:
    """Record parameters, FID statistics, and the training-only patient check of a finished run."""
    import pandas as pd

    fid = pd.read_csv(summary.fid_log_path)
    meta = pd.read_csv(summary.metadata_csv_path)
    train_patients = set(pd.read_csv(args.train_csv)["Patient ID"].astype(str))
    synthetic_patients = set(meta["Patient ID"].astype(str))
    accepted_dir = os.path.join(args.output_dir, "accepted")
    record = {
        "total_seeds": summary.total_seeds,
        "total_batches": summary.total_batches,
        "batches_accepted": summary.batches_accepted,
        "batches_rejected": summary.batches_rejected,
        "accepted_images": summary.accepted_images,
        "rejected_images": summary.rejected_images,
        "seed_scope": args.seed_scope,
        "batch_size": args.batch_size,
        "num_variations": args.num_variations,
        "strength": args.strength,
        "fid_threshold": args.fid_threshold,
        "output_resolution": "512x512_grayscale_rgb",
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "fid_mean": round(float(fid["fid"].mean()), 4),
        "fid_std": round(float(fid["fid"].std()), 4),
        "fid_min": round(float(fid["fid"].min()), 4),
        "fid_max": round(float(fid["fid"].max()), 4),
        "accepted_files_on_disk": len(os.listdir(accepted_dir)) if os.path.isdir(accepted_dir) else 0,
        "metadata_rows": len(meta),
        "unique_synthetic_patients": len(synthetic_patients),
        "non_train_patient_overlap": len(synthetic_patients - train_patients),
        "qualitative_grid_exists": bool(summary.qualitative_grid_path and os.path.isfile(summary.qualitative_grid_path)),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_path)), exist_ok=True)
    with open(args.summary_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)


def build_parser(settings: Settings | None = None) -> argparse.ArgumentParser:
    """Build argument parser for configurable multi-batch synthetic generation."""
    cfg = settings or get_settings()
    parser = argparse.ArgumentParser(
        description=(
            "Generate multi-batch FID-gated Synthetic Augmentation Batches "
            "from Patient-Disjoint Partition training pneumothorax seeds."
        )
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        default=os.path.join(cfg.paths.data_processed, "train.csv"),
        help="Path to Patient-Disjoint Partition training split CSV.",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Directory containing real NIH radiographs (defaults to image_dir.txt / config).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=cfg.paths.data_synthetic,
        help="Output directory for accepted/, rejected/, fid_log.csv, metadata, and resume state.",
    )
    parser.add_argument(
        "--seed-scope",
        type=str,
        choices=["all", "isolated"],
        default=cfg.augmentation.seed_scope,
        help="Seed scope: 'all' (isolated + comorbid Pneumothorax) or 'isolated' only.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=cfg.augmentation.batch_size,
        help="Number of real training pneumothorax seeds per FID-evaluated batch.",
    )
    parser.add_argument(
        "--num-variations",
        type=int,
        default=cfg.augmentation.num_variations,
        help="Number of synthetic variations generated per real seed radiograph.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.training.seed,
        help="Base random seed for deterministic variation generation.",
    )
    parser.add_argument(
        "--fid-threshold",
        type=float,
        default=cfg.augmentation.fid_threshold,
        help="Maximum Inception-v3 FID score to accept a generated batch (default: 50.0).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=cfg.augmentation.strength,
        help="Stable Diffusion img2img denoising strength.",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Optional cap on total real seeds processed (default: None = all training seeds).",
    )
    parser.add_argument(
        "--fid-reference-count",
        type=int,
        default=None,
        help="Optional cap on real training pneumothorax reference images used for FID.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from last completed batch in resume_state.json (use --no-resume for fresh run).",
    )
    parser.add_argument(
        "--qualitative-grid-path",
        type=str,
        default=None,
        help="Optional output path for the real-vs-synthetic qualitative comparison grid PNG.",
    )
    parser.add_argument(
        "--qualitative-grid-samples",
        type=int,
        default=4,
        help="Maximum number of real/synthetic pairs shown in the qualitative comparison grid.",
    )
    parser.add_argument(
        "--summary-path",
        default="outputs/provenance/synthetic_generation_summary.json",
        help="Where to record the generation parameters, FID statistics, and patient checks.",
    )
    parser.add_argument(
        "--drive-sync-dir",
        type=str,
        default=None,
        help="Optional directory (e.g. Google Drive path) to mirror synthetic checkpoints into.",
    )
    parser.add_argument(
        "--drive-sync-every",
        type=int,
        default=5,
        help="Mirror synthetic outputs to --drive-sync-dir every N completed batches (default: 5).",
    )
    return parser


def parse_args(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
) -> argparse.Namespace:
    """Parse CLI arguments for synthetic generation."""
    return build_parser(settings=settings).parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline: SyntheticBatchPipeline | None = None,
    settings: Settings | None = None,
) -> MultiBatchGenerationSummary | None:
    """Execute multi-batch FID-gated synthetic generation from CLI arguments."""
    cfg = settings or get_settings()
    args = parse_args(argv, settings=cfg)

    if not cfg.data.synthetic_augmentation:
        print("Synthetic augmentation is disabled in configuration settings.")
        return None

    if not os.path.exists(args.train_csv):
        raise FileNotFoundError(f"{args.train_csv} not found. Run preprocess.py first.")

    real_images_dir = args.image_dir or _resolve_default_image_dir(cfg)
    active_pipeline = pipeline or SyntheticBatchPipeline(
        fid_threshold=args.fid_threshold,
        settings=cfg,
    )

    gen_config = SyntheticGenerationConfig(
        train_csv=args.train_csv,
        real_images_dir=real_images_dir,
        output_dir=args.output_dir,
        seed_scope=args.seed_scope,
        batch_size=args.batch_size,
        num_variations=args.num_variations,
        seed=args.seed,
        fid_threshold=args.fid_threshold,
        strength=args.strength,
        max_seeds=args.max_seeds,
        fid_reference_count=args.fid_reference_count,
        resume=args.resume,
        qualitative_grid_path=args.qualitative_grid_path,
        qualitative_grid_samples=args.qualitative_grid_samples,
    )

    def _sync_to_drive(src_dir: str, dst_dir: str) -> None:
        os.makedirs(dst_dir, exist_ok=True)
        for fname in (
            "fid_log.csv",
            "synthetic_metadata.csv",
            "resume_state.json",
            "generation_complete.json",
            "qualitative_grid.png",
        ):
            sp = os.path.join(src_dir, fname)
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(dst_dir, fname))
        accepted_src = os.path.join(src_dir, "accepted")
        accepted_dst = os.path.join(dst_dir, "accepted")
        if os.path.isdir(accepted_src):
            os.makedirs(accepted_dst, exist_ok=True)
            for fn in os.listdir(accepted_src):
                sp = os.path.join(accepted_src, fn)
                dp = os.path.join(accepted_dst, fn)
                if os.path.isfile(sp) and not os.path.exists(dp):
                    shutil.copy2(sp, dp)

    on_batch_complete = None
    if args.drive_sync_dir:
        sync_dir = str(args.drive_sync_dir)
        sync_every = max(1, int(args.drive_sync_every))

        def _checkpoint_callback(batch_idx: int, total_batches: int, _rec: object) -> None:
            if batch_idx % sync_every == 0 or batch_idx == total_batches:
                _sync_to_drive(args.output_dir, sync_dir)
                print(f"  [drive-sync] checkpointed batch {batch_idx}/{total_batches} -> {sync_dir}")

        on_batch_complete = _checkpoint_callback

    started = time.time()
    summary = active_pipeline.run_multi_batch(gen_config, on_batch_complete=on_batch_complete)
    write_generation_summary(args, summary, wall_clock_seconds=time.time() - started)
    if args.drive_sync_dir:
        _sync_to_drive(args.output_dir, str(args.drive_sync_dir))
        if summary.qualitative_grid_path and os.path.isfile(summary.qualitative_grid_path):
            shutil.copy2(
                summary.qualitative_grid_path,
                os.path.join(str(args.drive_sync_dir), os.path.basename(summary.qualitative_grid_path)),
            )
    print(
        f"Synthetic generation complete: seeds={summary.processed_seeds}/{summary.total_seeds} "
        f"(skipped={summary.skipped_seeds}), batches={summary.batches_executed}/{summary.total_batches} "
        f"(accepted={summary.batches_accepted}, rejected={summary.batches_rejected}), "
        f"images accepted={summary.accepted_images}, rejected={summary.rejected_images}"
    )
    print(f"  FID log:  {summary.fid_log_path}")
    print(f"  Metadata: {summary.metadata_csv_path}")
    if summary.qualitative_grid_path:
        print(f"  Grid:     {summary.qualitative_grid_path}")
    return summary


if __name__ == "__main__":
    main()
