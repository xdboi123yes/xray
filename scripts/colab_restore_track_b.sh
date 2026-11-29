#!/usr/bin/env bash
# Restore the Track B Stage 1 + Stage 2 trees from Drive onto a fresh Colab VM (never retrain).
#
# Run on the VM after `colab drivemount`, with the repo cloned at REPO, in the foreground of a
# `colab ssh` call (locally under run_in_background): a setsid/nohup copy was killed partway.
#   bash scripts/colab_restore_track_b.sh [REPO] [DRIVE_TREE] [--no-nih]
# The CheXpert copy skips images already present, so a rerun finishes an interrupted restore;
# the Drive trees overwrite the repo copies (git tracks older split CSVs and results). --no-nih skips
# the 12 GB NIH image tar, which only steps reading NIH images need (not CheXpert or the gate).
# Ends with "RESTORE_DONE" on success; any failed copy or missing CheXpert image exits non-zero.
#
# Gotchas this script encodes:
# - data/raw/Data_Entry_2017.csv is not in the Drive tree: `colab upload` it to REPO/data/raw/
#   (or /content/Data_Entry_2017.csv) before running.
# - The CheXpert cohort CSVs hold absolute paths under /content/chexpert_data, so the CheXpert
#   cache must land exactly there.
# - Only the synthetic CSV/JSON summaries are copied: Stage 2 never reads the 8,400 PNGs, and
#   listing that Drive folder takes minutes.
set -euo pipefail

repo="${1:-/content/xray}"
drive="${2:-/content/drive/MyDrive/xray_outputs_track_b}"
with_nih=1
[ "${3:-}" = "--no-nih" ] && with_nih=0
chexpert_cache="/content/drive/MyDrive/chexpert_track_b"
nih_images="/content/nih_data/images"

[ -d "$drive" ] || { echo "Drive tree $drive missing; run 'colab drivemount -s <session>' first" >&2; exit 1; }
if [ ! -f "$repo/data/raw/Data_Entry_2017.csv" ]; then
  [ -f /content/Data_Entry_2017.csv ] || { echo "upload Data_Entry_2017.csv to /content first" >&2; exit 1; }
  mkdir -p "$repo/data/raw" && cp /content/Data_Entry_2017.csv "$repo/data/raw/"
fi

mkdir -p "$nih_images" "$repo/data/synthetic" "$repo/outputs" "$repo/paper" ~/.kaggle
cp /content/drive/MyDrive/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
cp -r "$drive/data/processed" "$repo/data/"
cp "$drive"/data/synthetic/*.csv "$drive"/data/synthetic/*.json "$repo/data/synthetic/"
for d in models provenance results figures logs; do cp -r "$drive/outputs/$d" "$repo/outputs/"; done
cp "$drive"/paper/*.png "$repo/paper/"
echo "$nih_images" > "$repo/data/processed/image_dir.txt"
mkdir -p /content/chexpert_data && cp -r --update=none "$chexpert_cache/." /content/chexpert_data/
python3 - "$repo" <<'PY'
import csv, os, sys
for name in ("chexpert_test.csv", "chexpert_large_test.csv"):
    with open(os.path.join(sys.argv[1], "data/processed", name)) as handle:
        paths = [row["Path"] for row in csv.DictReader(handle)]
    missing = [p for p in paths if not os.path.isfile(p)]
    print(f"{name}: {len(paths)} images, {len(missing)} missing")
    if missing:
        sys.exit(f"CheXpert cache incomplete, first missing: {missing[0]}")
PY
if [ "$with_nih" = 1 ]; then
  tar -xf "$drive/nih_31812_selected.tar" -C "$nih_images"
  echo "NIH images: $(find "$nih_images" -maxdepth 1 -name '*.png' | wc -l)"
fi
echo RESTORE_DONE
