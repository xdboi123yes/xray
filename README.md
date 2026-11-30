# TCR-P: Tiered Confidence Routing for Pneumothorax Detection

This repository holds the code, configuration, results and manuscript for

> D.-M. Cristea, A. Yörük, H. Müller and L. B. Iantovics. *TCR-P: A Tiered Confidence-Routing System for Pneumothorax Detection in Chest Radiographs.* Submitted to *Diagnostics* (MDPI), revision 1.

Repository: https://github.com/xdboi123yes/xray. Revision release: [`v1.0-mdpi-rev1`](https://github.com/xdboi123yes/xray/releases/tag/v1.0-mdpi-rev1).

The release holds the trained model weights, the frozen library versions (`requirements-lock.txt`) and the provenance manifest (`rerun_manifest.json`). The manifest records the git commit and the SHA-256 digest of every checkpoint, split file and result table in the paper.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xdboi123yes/xray/blob/main/notebooks/reproduce_on_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## The system

TCR-P screens every radiograph with a lightweight Tier 1 network (MobileNetV2). When Tier 1 is confident, its answer is final. When it is not, the radiograph escalates to one Tier 2 backbone: EfficientNet-B4 in configurations A2–A10, or Swin-B in A11–A15. The two are never run together. Tier 2 runs with Monte Carlo Dropout (20 passes), test-time augmentation (10 passes), temperature scaling and split conformal prediction. The escalation threshold starts at the Tier 1 validation Youden point (τ₀ = 0.548). A label-free deadband controller then adjusts it from a rolling window of Tier 1 confidences (W = 50, δ = 0.05).

All three backbones start from ImageNet weights. Swin-B uses timm's `swin_base_patch4_window7_224` (ImageNet-22k, fine-tuned on ImageNet-1k). In code and result files it keeps its internal key `ark_plus` (for example `A13_Tiered_ArkPlus.json`), because the loader can also take Ark+ chest-radiograph weights. The paper's runs did not use them.

All NIH results use a four-way patient-disjoint partition of NIH ChestX-Ray14 (Pneumothorax vs. No Finding), with zero patient overlap between any two splits. The splits are rebuilt from the metadata alone (`make splits`), byte-identical to the ones the manifest pins:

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
| **A13: proposed tiered cascade** | Swin-B | NIH (n = 4,850) | **0.926** | 0.868 |
| A15: A13 trained with Mixup/CutMix | Swin-B | NIH (n = 4,850) | 0.924 | 0.891 |
| A14: A13 zero-shot | Swin-B | CheXpert valid (n = 202) | 0.708 | 0.436 |
| A14b: A13 zero-shot | Swin-B | CheXpert expanded (n = 4,000) | 0.776 | 0.669 |

A13 escalates 43.9% of the NIH test radiographs to Tier 2.

## Repository layout

```
src/tcrp/            the tcrp package: data, models, routing, uncertainty, evaluation, training
scripts/             command-line entry points (pipeline stages, training, evaluation, release)
config.yaml          every hyperparameter behind the paper, including each checkpoint's training run
notebooks/           reproduce_on_colab.ipynb: the whole pipeline on one Colab GPU
outputs/results/     the result artifacts behind each table (SHA-256 pinned by the manifest)
outputs/provenance/  split manifest, training and synthetic summaries, lockfile, rerun manifest
paper/               manuscript (clean and highlighted), figures, response to reviewers
docs/                reproducibility notes, architecture, ablation definitions
tests/               unit, integration and end-to-end tests
```

## Installation

Python 3.10 to 3.13. The paper's runs used Python 3.13.16 and PyTorch 2.14.1 + CUDA 13.0 on an NVIDIA L4. The exact environment is `outputs/provenance/requirements-lock.txt`. `requirements.txt` is the single dependency list (training, evaluation, tests, lint).

```bash
python -m venv .venv
source .venv/bin/activate
make install
```

## Reproduce on Google Colab

Open [`notebooks/reproduce_on_colab.ipynb`](notebooks/reproduce_on_colab.ipynb) on a GPU runtime (the paper used an L4) and run all cells. You need a Kaggle API token (`kaggle.json`) for NIH ChestX-Ray14 and CheXpert. The notebook:

1. installs the repository without replacing Colab's CUDA builds of PyTorch and NumPy;
2. downloads NIH ChestX-Ray14, rebuilds the splits and checks them against the paper's digests;
3. downloads and verifies the released checkpoints (`WEIGHTS = "release"`), or retrains them (`WEIGHTS = "train"`);
4. runs Stage 2 (every table and figure) and prints the ablation table.

Every finished step is mirrored to Google Drive. After a disconnect, run all cells again and the pipeline resumes.

## Reproduce from the command line

```bash
make splits    # patient-disjoint splits from data/raw/Data_Entry_2017.csv
make weights   # download the release, check every SHA-256 against the manifest, put files in place
make stage2    # calibration, every evaluation, statistics, figures, latency benchmark, provenance gate
make figures   # rebuild the manuscript figures from outputs/ (no GPU)
make paper     # build paper/manuscript_clean.pdf and manuscript_highlighted.pdf
```

To retrain instead of downloading, run `make stage1` in place of `make weights`. Stage 1 runs synthetic generation, all eight training runs from `config.yaml`, and the routing threshold, then writes `outputs/provenance/stage1_training_summary.json`. Retrained weights will not match the pinned digests. Stage 1 and Stage 2 need a GPU and the NIH images (`python -m scripts.run_stage1 --image-dir <folder of PNGs>`). Stage 2 also needs a Kaggle token for CheXpert. Both stages resume after an interruption, and `--rerun <step>` refreshes one step and everything built from it.

### Data

- **NIH ChestX-Ray14** ([Kaggle `nih-chest-xrays/data`](https://www.kaggle.com/datasets/nih-chest-xrays/data)): put every PNG in one folder. `data/raw/Data_Entry_2017.csv` is already in the repository.

  ```bash
  kaggle datasets download -d nih-chest-xrays/data -p data/raw --unzip
  mkdir -p data/raw/images && find data/raw -path data/raw/images -prune -o -name '*.png' -exec mv {} data/raw/images/ \;
  ```

- **CheXpert** (zero-shot A14 / A14b; Kaggle `ashery/chexpert`): Stage 2 downloads it itself (`scripts/prepare_chexpert.py`). It builds the official validation cohort (202 images) and an expanded cohort of 800 positives and 3,200 negatives.

### Weights

`make weights` runs `python -m scripts.release_assets fetch`. It downloads every asset of the release into `release/`, refuses to install anything unless all of them match the manifest, and then copies each file to its repository path. To check a manual download instead:

```bash
gh release download v1.0-mdpi-rev1 --repo xdboi123yes/xray --dir release
cd release && shasum -a 256 -c SHA256SUMS.txt && cd ..
```

In asset names, `__` stands for a `/` in the repository path.

| Asset | Repository path | Content |
|---|---|---|
| `best_tier1_mobilenet.pth` | `outputs/models/` | Tier 1, MobileNetV2 |
| `best_tier2_efficientnet.pth` | `outputs/models/` | Tier 2, EfficientNet-B4 (A2–A10) |
| `best_tier2_ark_plus.pth` | `outputs/models/` | Tier 2, Swin-B (A13, A14, A14b) |
| `A8_NoSynthetic__best_model.pth` | `outputs/models/A8_NoSynthetic/best_model.pth` | A8, no synthetic data |
| `A9_NoAugmentation__best_model.pth` | `outputs/models/A9_NoAugmentation/best_model.pth` | A9, no classical augmentation |
| `A11_ArkPlus_Only_NoMCTTA__best_model.pth` | `outputs/models/A11_ArkPlus_Only_NoMCTTA/best_model.pth` | A11, Swin-B |
| `A12_ArkPlus_Only_MC_TTA__best_model.pth` | `outputs/models/A12_ArkPlus_Only_MC_TTA/best_model.pth` | A12, Swin-B |
| `A15_Mixup_Cutmix__best_model.pth` | `outputs/models/A15_Mixup_Cutmix/best_model.pth` | A15, Swin-B with Mixup/CutMix |
| `tier1_mobilenet_threshold.json` | `outputs/models/` | Validation Youden threshold τ₀ |
| `fid_log.csv` | `data/synthetic/` | FID of every synthetic batch |
| `synthetic_metadata.csv` | `data/synthetic/` | Accepted synthetic images and their seeds |
| `generation_complete.json` | `data/synthetic/` | Synthetic generation totals |
| `requirements-lock.txt` | `outputs/provenance/` | Frozen library versions |
| `split_manifest.json` | `outputs/provenance/` | Patient-disjoint split counts and digests |
| `stage1_training_summary.json` | `outputs/provenance/` | Training histories and checkpoint digests |
| `rerun_manifest.json` | `outputs/provenance/` | Git commit and SHA-256 of every artifact |
| `SHA256SUMS.txt` | — | Digests of the assets above |

### Tables and figures

Every number in the manuscript comes from a file in `outputs/results/`. Print the headline numbers of any of them with `python -m scripts.show_results <file>`. [`docs/reproducibility.md`](docs/reproducibility.md#result-sources) records, for each file, its inputs, routing, number of passes, and whether the probabilities are raw or calibrated. `make stage2` runs all of these with the exact flags; each can also run alone:

| Manuscript item | Command | Output |
|---|---|---|
| Table 2 (splits) | `python -m scripts.preprocess --metadata-only` | `data/processed/split_manifest.json` (the paper's copy: `outputs/provenance/split_manifest.json`) |
| Table 3 (hyperparameters) | `config.yaml`; `python -m scripts.train --run <name>` | `outputs/provenance/stage1_training_summary.json` |
| Table 4, Figure 2 (ablation) | `python -m scripts.evaluate_ablation --all`, `python -m scripts.evaluate_tiered --run-name A13_Tiered_ArkPlus --tier2-backbone ark_plus --dynamic-threshold true`, then `python -m scripts.build_ablation_json` and `python -m scripts.build_figures` | `outputs/results/A*.json`, `ablation.json`, `paper/ablation_overview.png` |
| Table 5 (paired comparisons) | `python -m scripts.export_predictions --tier2-backbone ark_plus` (and `efficientnet_b4`), then `python -m scripts.statistical_tests` and `python -m scripts.compare_models` | `statistical_comparison.csv`, `model_comparison_bootstrap.csv` |
| Tables 6, 8, 10 and Figure 3 (calibration, routing, clinical operating points) | `python -m scripts.revision_experiments --all --require-inputs` | `calibration_summary.json`, `routing_grid_val.csv`, `order_sensitivity.json`, `clinical_threshold_sweep.csv`, `outputs/figures/reliability_diagram_15bin.png` |
| Table 7 (conformal) | `python -m scripts.calibrate temperature`, then `python -m scripts.calibrate conformal` | `temperature.pt`, `q_hat.pt`, `conformal_calibration_summary.json` |
| Table 9 (L4 efficiency) | `python -m scripts.benchmark_latency --escalation-from outputs/results/A13_Tiered_ArkPlus.json` | `benchmark_latency.json`; training time from `stage1_training_summary.json` |
| Table 11, Figure 5 (CheXpert) | `python -m scripts.evaluate_chexpert --run-name A14_CheXpert_ZeroShot --tier2-backbone ark_plus --csv data/processed/chexpert_test.csv` (A14b: `--csv data/processed/chexpert_large_test.csv --recalibrate-from outputs/results/A14_CheXpert_ZeroShot.json`) | `A14*.json`, `paper/cross_dataset_generalization.png` |
| Figure 4 (synthetic grid) | `python -m scripts.generate_synthetics --qualitative-grid-path outputs/figures/synthetic_quality_grid.png` (needs the Training Split images) | `outputs/figures/synthetic_quality_grid.png` |

## Hardware and timing (NVIDIA L4, 24 GB)

All training and evaluation ran on one Colab Pro NVIDIA L4. Synthetic generation took 2.3 h. Training all eight checkpoints took 27,516 s (7.6 h), and Stage 2 about 11 h. Latency is CUDA-synchronised, batch size 1, mean of 100 timed iterations after 20 warm-up iterations (`outputs/results/benchmark_latency.json`):

| Model | Single pass | MC 20 × TTA 10 | Training (wall clock) | Peak training VRAM |
|---|--:|--:|--:|--:|
| MobileNetV2 (Tier 1) | 5.7 ms | — | 978 s | 1.3 GB |
| EfficientNet-B4 (Tier 2) | 17.8 ms | 374 ms | 3,413 s | 2.0 GB |
| Swin-B (Tier 2) | 24.9 ms | 1,297 ms | 6,558 s | 2.9 GB |

CPU preprocessing adds 0.57 ms per image. Table 9 of the manuscript gives the full breakdown.

## Tests

```bash
make test
make lint
```

CI (`.github/workflows/ci.yml`) runs both and also builds the manuscript with a citation check.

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
