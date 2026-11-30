"""Build the four-way Patient-Disjoint Partition of NIH ChestX-ray14.

Writes ``train.csv``, ``val.csv``, ``calibration.csv`` and ``test.csv`` to ``data/processed/`` and
the split manifest (counts, zero patient overlap, SHA-256 of each CSV) to
``outputs/provenance/split_manifest.json``. Split ratios, seed, class cap and calibration share come
from ``config.yaml``. The NIH release is complete, so ``--metadata-only`` reproduces the paper's
splits from ``Data_Entry_2017.csv`` without the images; it writes its manifest beside the splits,
leaving the paper's pinned provenance manifest untouched.

    python -m scripts.preprocess --image-dir data/raw/images
    python -m scripts.preprocess --metadata-only
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tcrp.config import get_settings
from tcrp.data.splits import SplitSummary, build_patient_disjoint_splits

RAW_CSV = "data/raw/Data_Entry_2017.csv"
PROCESSED_DIR = "data/processed"
SPLIT_MANIFEST = "outputs/provenance/split_manifest.json"


def split_data(
    csv_path: str,
    image_dir: str,
    output_dir: str,
    manifest_path: str = SPLIT_MANIFEST,
    verify_images: bool = True,
    min_images: int | None = None,
    min_positives: int | None = None,
) -> SplitSummary:
    """Build the splits with the ``config.yaml`` protocol and fail on an incomplete image set."""
    data, seed = get_settings().data, get_settings().training.seed
    summary = build_patient_disjoint_splits(
        csv_path=csv_path,
        image_dir=image_dir,
        output_dir=output_dir,
        train_split=data.train_split,
        val_split=data.val_split,
        test_split=data.test_split,
        seed=seed,
        max_ratio=data.max_ratio,
        calibration_fraction=data.calibration_fraction,
        verify_images=verify_images,
        manifest_path=manifest_path,
    )
    rows, positives = summary.totals["rows"], summary.totals["positives"]
    if min_images is not None and rows < min_images:
        raise ValueError(f"Incomplete dataset in '{image_dir}': matched {rows} images, expected at least {min_images}.")
    if min_positives is not None and positives < min_positives:
        raise ValueError(
            f"Incomplete dataset in '{image_dir}': matched {positives} pneumothorax images, "
            f"expected at least {min_positives}."
        )
    for name, counts in summary.splits.items():
        print(f"  {name:11s}: {counts.rows:6d} images ({counts.patients:5d} patients), "
              f"{counts.positives} pneumothorax, {counts.negatives} No Finding")
    print(f"Verified zero patient overlap: {summary.pairwise_patient_overlaps} -> {manifest_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", default=None, help="Flat folder of NIH PNGs (default: config paths.image_dir).")
    parser.add_argument("--metadata-only", action="store_true",
                        help="Do not check the images on disk (the NIH release is complete).")
    parser.add_argument("--manifest", default=None,
                        help=f"Split manifest path (default: {SPLIT_MANIFEST}; with --metadata-only, data/processed/).")
    parser.add_argument("--min-images", type=int, default=None, help="Fail below this many matched images.")
    parser.add_argument("--min-positives", type=int, default=None, help="Fail below this many pneumothorax images.")
    args = parser.parse_args()

    if not os.path.exists(RAW_CSV):
        sys.exit(f"{RAW_CSV} not found: download NIH ChestX-ray14 and place its metadata CSV there.")
    default_manifest = f"{PROCESSED_DIR}/split_manifest.json" if args.metadata_only else SPLIT_MANIFEST
    split_data(
        csv_path=RAW_CSV,
        image_dir=args.image_dir or get_settings().paths.image_dir,
        output_dir=PROCESSED_DIR,
        manifest_path=args.manifest or default_manifest,
        verify_images=not args.metadata_only,
        min_images=args.min_images,
        min_positives=args.min_positives,
    )


if __name__ == "__main__":
    main()
