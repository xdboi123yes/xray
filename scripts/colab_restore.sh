#!/usr/bin/env bash
# Restore the Stage 1 + Stage 2 trees from the Drive output folder onto a fresh Colab VM (never retrain).
#
# Run on the VM after `colab drivemount`, with the repo cloned at REPO, in the foreground of a
# `colab ssh` call (locally under run_in_background): a setsid/nohup copy was killed partway.
#   bash scripts/colab_restore.sh [REPO] [DRIVE_TREE] [--no-nih] [--no-chexpert]
# The CheXpert copy skips images already present, so a rerun finishes an interrupted restore;
# the Drive trees overwrite the repo copies. --no-nih skips
# the 12 GB NIH image tar, which only steps reading NIH images need (not CheXpert or the gate).
# --no-chexpert skips the CheXpert cache (about 2 hours from Drive), which only prepare_chexpert,
# eval_A14, and eval_A14b read; NIH-only reruns such as eval_A13 do not need it.
# Ends with "RESTORE_DONE" on success; any failed copy or missing CheXpert image exits non-zero.
#
# Gotchas this script encodes:
# - The CheXpert cohort CSVs hold absolute paths under /content/chexpert_data, so the CheXpert
#   cache must land exactly there.
# - Only the synthetic CSV/JSON summaries are copied: Stage 2 never reads the 8,400 PNGs, and
#   listing that Drive folder takes minutes.
set -euo pipefail

with_nih=1
with_chexpert=1
positional=()
for arg in "$@"; do
  case "$arg" in
    --no-nih) with_nih=0 ;;
    --no-chexpert) with_chexpert=0 ;;
    --*) echo "unknown flag $arg; expected --no-nih or --no-chexpert" >&2; exit 2 ;;
    *) positional+=("$arg") ;;
  esac
done
repo="${positional[0]:-/content/xray}"
drive="${positional[1]:-/content/drive/MyDrive/tcrp_outputs}"
chexpert_cache="$drive/chexpert"
nih_images="/content/nih_data/images"

[ -d "$drive" ] || { echo "Drive tree $drive missing; run 'colab drivemount -s <session>' first" >&2; exit 1; }

mkdir -p "$nih_images" "$repo/data/synthetic" "$repo/outputs" "$repo/paper" ~/.kaggle
cp /content/drive/MyDrive/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
cp -r "$drive/data/processed" "$repo/data/"
cp "$drive"/data/synthetic/*.csv "$drive"/data/synthetic/*.json "$repo/data/synthetic/"
for d in models provenance results figures logs; do cp -r "$drive/outputs/$d" "$repo/outputs/"; done
cp "$drive"/paper/*.png "$repo/paper/"
echo "$nih_images" > "$repo/data/processed/image_dir.txt"
if [ "$with_chexpert" = 1 ]; then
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
fi
if [ "$with_nih" = 1 ]; then
  tar -xf "$drive/nih_31812_selected.tar" -C "$nih_images"
  echo "NIH images: $(find "$nih_images" -maxdepth 1 -name '*.png' | wc -l)"
fi
echo RESTORE_DONE
