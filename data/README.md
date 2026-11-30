# Data

Only `raw/Data_Entry_2017.csv` (the NIH ChestX-ray14 metadata) is tracked. Everything else here is local and git-ignored.

```
data/
├── raw/
│   ├── Data_Entry_2017.csv     # NIH metadata (tracked)
│   └── images/                 # NIH PNGs, one flat folder
├── processed/                  # train / val / calibration / test splits, CheXpert cohorts
└── synthetic/                  # FID-accepted Stable Diffusion images and their logs
```

- Splits: `make splits` rebuilds them from the metadata alone, byte-identical to the digests in `outputs/provenance/rerun_manifest.json`.
- NIH images: `kaggle datasets download -d nih-chest-xrays/data -p data/raw --unzip`, then move every PNG into `data/raw/images/` (see the README).
- CheXpert and synthetic images: Stage 2 and Stage 1 produce them (`scripts/prepare_chexpert.py`, `scripts/generate_synthetics.py`).
