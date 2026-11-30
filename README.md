# TCR-P: Tiered Confidence Routing for Pneumothorax Detection

This repository holds the code, configuration, results and manuscript for

> D.-M. Cristea, A. Yörük, H. Müller and L. B. Iantovics. *TCR-P: A Tiered Confidence-Routing System for Pneumothorax Detection in Chest Radiographs.* Submitted to *Diagnostics* (MDPI), revision 1.

Repository: https://github.com/xdboi123yes/xray. Revision release: [`v1.0-mdpi-rev1`](https://github.com/xdboi123yes/xray/releases/tag/v1.0-mdpi-rev1).

The release holds the trained Track B model weights, the frozen library versions (`requirements-lock.txt`) and the provenance manifest (`rerun_manifest.json`). The manifest records the git commit and the SHA-256 digest of every checkpoint, split file and result table in the paper.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## The system

TCR-P screens every radiograph with a lightweight Tier 1 network (MobileNetV2). When Tier 1 is confident, its answer is final. When it is not, the radiograph escalates to one Tier 2 backbone. Tier 2 is EfficientNet-B4 in configurations A2–A10 and Ark+ Swin in A11–A15; the two are never run together. Tier 2 runs with Monte Carlo Dropout (20 passes), test-time augmentation (10 passes), temperature scaling and split conformal prediction. The escalation threshold starts at the Tier 1 validation Youden point (τ₀ = 0.548). A label-free deadband controller then adjusts it from a rolling window of Tier 1 confidences (W = 50, δ = 0.05).

All NIH results use a four-way patient-disjoint partition of NIH ChestX-Ray14 (Pneumothorax vs. No Finding) with zero patient overlap between any two splits:

| Split | Images | Used for |
|---|--:|---|
| Training | 22,234 | Model training (plus 8,400 FID-gated synthetic pneumothorax images for Tier 2) |
| Validation | 3,259 | Early stopping, routing threshold, temperature |
| Calibration | 1,469 | Conformal q̂ only |
| Test | 4,850 | Every reported NIH metric |

Selected results (Table 4 of the manuscript; `python -m scripts.show_results outputs/results/ablation.json`):

| Configuration | Tier 2 | Test set | AUC | Accuracy |
|---|---|---|:--:|:--:|
| A1: Tier 1 only | — | NIH (n = 4,850) | 0.920 | 0.847 |
| **A13: proposed tiered cascade** | Ark+ Swin | NIH (n = 4,850) | **0.926** | 0.868 |
| A15: A13 trained with Mixup/CutMix | Ark+ Swin | NIH (n = 4,850) | 0.924 | 0.891 |
| A14: A13 zero-shot | Ark+ Swin | CheXpert valid (n = 202) | 0.708 | 0.436 |
| A14b: A13 zero-shot | Ark+ Swin | CheXpert expanded (n = 4,000) | 0.776 | 0.669 |

A13 escalates 43.9% of the NIH test radiographs to Tier 2.

## Repository layout

```
src/tcrp/            the tcrp package: data, models, routing, uncertainty, evaluation, training
scripts/             command-line entry points (preprocessing, training, evaluation, tables, release)
config.yaml          every hyperparameter used in the paper
outputs/results/     the result artifacts behind each table (SHA-256 pinned by the manifest)
outputs/figures/     reliability diagrams and the synthetic-image grids
outputs/provenance/  split manifest, Stage 1 training summary, lockfile, rerun manifest
paper/mdpi/          manuscripts (clean and highlighted) and the response to reviewers
docs/                reproducibility notes, architecture, ablation definitions
tests/               unit, integration and end-to-end tests
```

`paper/mdpi/track_b_rerun/` is the revised submission. `paper/mdpi/track_a_no_rerun/` is kept as the fallback revision that did not rerun the experiments.

## Installation

Python 3.12 or 3.13. The paper's runs used Python 3.13.16, PyTorch 2.14.1 + CUDA 13.0 on an NVIDIA L4. The exact environment is `outputs/provenance/requirements-lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-training.txt
pip install -e . --no-build-isolation --no-deps
```

On Google Colab, use `requirements-colab.txt`.

## Download and verify the weights

Download every asset of [`v1.0-mdpi-rev1`](https://github.com/xdboi123yes/xray/releases/tag/v1.0-mdpi-rev1) into one folder, then check it:

```bash
gh release download v1.0-mdpi-rev1 --repo xdboi123yes/xray --dir release
cd release && shasum -a 256 -c SHA256SUMS.txt && cd ..
```

Each asset goes to the repository path the provenance manifest names. In asset names, `__` stands for a `/` in the path.

| Asset | Repository path | Content |
|---|---|---|
| `best_tier1_mobilenet.pth` | `outputs/models/` | Tier 1, MobileNetV2 |
| `best_tier2_efficientnet.pth` | `outputs/models/` | Tier 2, EfficientNet-B4 (A2–A10) |
| `best_tier2_ark_plus.pth` | `outputs/models/` | Tier 2, Ark+ Swin (A13, A14, A14b) |
| `A8_NoSynthetic__best_model.pth` | `outputs/models/A8_NoSynthetic/best_model.pth` | A8, no synthetic data |
| `A9_NoAugmentation__best_model.pth` | `outputs/models/A9_NoAugmentation/best_model.pth` | A9, no classical augmentation |
| `A11_ArkPlus_Only_NoMCTTA__best_model.pth` | `outputs/models/A11_ArkPlus_Only_NoMCTTA/best_model.pth` | A11 |
| `A12_ArkPlus_Only_MC_TTA__best_model.pth` | `outputs/models/A12_ArkPlus_Only_MC_TTA/best_model.pth` | A12 |
| `A15_Mixup_Cutmix__best_model.pth` | `outputs/models/A15_Mixup_Cutmix/best_model.pth` | A15, Mixup/CutMix |
| `tier1_mobilenet_threshold.json` | `outputs/models/` | Validation Youden threshold τ₀ |
| `requirements-lock.txt` | `outputs/provenance/` | Frozen library versions |
| `split_manifest.json` | `outputs/provenance/` | Patient-disjoint split counts and digests |
| `stage1_training_summary.json` | `outputs/provenance/` | Training wall clock, VRAM and checkpoint digests |
| `rerun_manifest.json` | `outputs/provenance/` | Git commit and SHA-256 of every artifact |
| `SHA256SUMS.txt` | — | Digests of the assets above |

With the assets in place in a git clone, this command checks every digest against the manifest. It also checks that your checkout descends from the commit that produced the results. In a source archive without git history, use the `shasum` check above instead.

```bash
rm -rf /tmp/tcrp-check && python -m scripts.release_assets stage --out /tmp/tcrp-check && python -m scripts.release_assets verify --assets /tmp/tcrp-check
```

## Prepare the datasets

**NIH ChestX-Ray14** ([Kaggle `nih-chest-xrays/data`](https://www.kaggle.com/datasets/nih-chest-xrays/data); needs `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d nih-chest-xrays/data -p data/raw --unzip
mkdir -p data/raw/images && find data/raw -path data/raw/images -prune -o -name '*.png' -exec mv {} data/raw/images/ \;
python -m scripts.preprocess --image-dir data/raw/images
```

This writes `train.csv`, `val.csv`, `calibration.csv` and `test.csv` to `data/processed/`. Their SHA-256 digests must equal the ones in `outputs/provenance/rerun_manifest.json`:

```bash
shasum -a 256 data/raw/Data_Entry_2017.csv data/processed/{train,val,calibration,test}.csv
```

**CheXpert** (zero-shot A14 / A14b; Kaggle `ashery/chexpert`). This builds `chexpert_test.csv` (the official validation set) and `chexpert_large_test.csv` (800 positives, 3,200 negatives):

```bash
python -m scripts.prepare_chexpert --data-root data/chexpert
```

**Synthetic augmentation** (Tier 2 training only; Stable Diffusion img2img, batches accepted at FID ≤ 50):

```bash
make generate-synthetic
```

## Reproduce the tables and figures

Every number in the manuscript comes from a file in `outputs/results/`. Print the headline numbers of any of them with `python -m scripts.show_results <file>`. [`docs/reproducibility.md`](docs/reproducibility.md#track-b-result-sources) records, for each file, its inputs, routing, number of passes, and whether the probabilities are raw or calibrated.

**From the released weights (GPU).** Run the whole evaluation stage: calibration, every ablation row, CheXpert, predictions, statistics, figures, latency benchmark and the provenance gate. The runner refuses to start unless every checkpoint matches its pinned digest.

```bash
python -m scripts.run_track_b_stage2 --smoke 32   # rehearsal on 32 images, about 15 min on an L4
python -m scripts.run_track_b_stage2              # full run
```

To regenerate a single result instead:

| Manuscript item | Command | Output |
|---|---|---|
| Table 2 (splits) | `python -m scripts.preprocess` | `outputs/provenance/split_manifest.json` |
| Table 4, Figure 2 (ablation) | `python -m scripts.evaluate_ablation --all`, `python -m scripts.evaluate_tiered --run-name A13_Tiered_ArkPlus --tier2-backbone ark_plus --dynamic-threshold true`, then `python -m scripts.build_ablation_json` and `python -m scripts.build_thesis_figures` | `outputs/results/A*.json`, `ablation.json`, `paper/ablation_overview.png` |
| Table 5 (paired comparisons) | `python -m scripts.export_predictions --tier2-backbone ark_plus` (and `efficientnet_b4`), then `python -m scripts.statistical_tests` and `python -m scripts.compare_models` | `statistical_comparison.csv`, `model_comparison_bootstrap.csv` |
| Tables 6, 8, 10 and Figure 3 (calibration, routing, clinical operating points) | `python -m scripts.revision_experiments --all --require-inputs` | `calibration_summary.json`, `routing_grid_val.csv`, `order_sensitivity.json`, `clinical_threshold_sweep.csv`, `outputs/figures/reliability_diagram_15bin.png` |
| Table 7 (conformal) | `python -m scripts.calibrate_track_b temperature`, then `python -m scripts.calibrate_track_b conformal` | `temperature.pt`, `q_hat.pt`, `conformal_calibration_summary.json` |
| Table 9 (L4 efficiency) | `python -m scripts.benchmark_latency --escalation-from outputs/results/A13_Tiered_ArkPlus.json` | `benchmark_latency.json`; training time and VRAM from `outputs/provenance/stage1_training_summary.json` |
| Table 11, Figure 5 (CheXpert) | `python -m scripts.evaluate_chexpert --run-name A14_CheXpert_ZeroShot --tier2-backbone ark_plus --csv data/processed/chexpert_test.csv` (A14b: `--csv data/processed/chexpert_large_test.csv --recalibrate-from outputs/results/A14_CheXpert_ZeroShot.json`) | `A14*.json`, `paper/cross_dataset_generalization.png` |
| Figure 4 (synthetic grid) | `make generate-synthetic` (needs the Training Split) | `outputs/figures/synthetic_quality_grid.png` |

`run_track_b_stage2.py` passes the exact flags (passes, bootstrap iterations, batch sizes) for each step. `--rerun <step>` refreshes one step and everything that depends on it.

**Without a GPU.** The figures and manuscripts rebuild from the committed results. Building the manuscripts needs TeX Live (or TinyTeX) and Ghostscript.

```bash
python -m scripts.build_thesis_figures
make paper-deps && make paper
```

**Retraining (optional).** The paper's checkpoints are the released ones. To train new ones with the hyperparameters in `config.yaml`, use `make train-tier1`, `make train-tier2` and `make train-tier2-ark`, then `python -m scripts.train_tier2` with `--no-synthetic`, `--no-classical-augmentation` or `--mixup-cutmix` for A8, A9 and A15. Retrained weights will not match the pinned digests.

## Hardware and timing (NVIDIA L4, 24 GB)

All Track B training and evaluation ran on one Colab Pro NVIDIA L4. Stage 1 training of all eight checkpoints took 27,516 s (7.6 h) of wall clock. Latency is CUDA-synchronised, batch size 1, mean of 100 timed iterations after 20 warm-up iterations (`outputs/results/benchmark_latency.json`):

| Model | Single pass | MC 20 × TTA 10 | Training (wall clock) | Peak training VRAM |
|---|--:|--:|--:|--:|
| MobileNetV2 (Tier 1) | 5.7 ms | — | 978 s | 1.3 GB |
| EfficientNet-B4 (Tier 2) | 17.8 ms | 374 ms | 3,413 s | 2.0 GB |
| Ark+ Swin (Tier 2) | 24.9 ms | 1,297 ms | 6,558 s | 2.9 GB |

CPU preprocessing adds 0.57 ms per image. Table 9 of the manuscript gives the full breakdown, including the ablation checkpoints.

## Tests

```bash
pytest tests/
ruff check src/tcrp/ tests/ scripts/
mypy src/tcrp/
lint-imports
```

CI (`.github/workflows/ci.yml`) runs these and also builds both manuscripts with a citation check.

## Citation

```bibtex
@article{cristea2026tcrp,
  title   = {{TCR-P}: A Tiered Confidence-Routing System for Pneumothorax Detection in Chest Radiographs},
  author  = {Cristea, Daniela-Maria and Y{\"o}r{\"u}k, Alperen and M{\"u}ller, Henning and Iantovics, L{\'a}szl{\'o} Barna},
  journal = {Diagnostics},
  year    = {2026},
  note    = {Under review. Code and weights: https://github.com/xdboi123yes/xray, release v1.0-mdpi-rev1}
}
```

Please also cite NIH ChestX-Ray14 (Wang et al., CVPR 2017) and CheXpert (Irvin et al., AAAI 2019) when you use the data.

## License

MIT; see [LICENSE](LICENSE). The NIH ChestX-Ray14 and CheXpert datasets keep their own licenses and terms of use.
