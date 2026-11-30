# TCR-P

Technical documentation for TCR-P, a **confidence-routed, uncertainty-aware tiered classifier** for pneumothorax detection on chest radiographs (MDPI *Diagnostics*, revision 1).

A lightweight screening model (Tier 1, MobileNetV2) resolves confident radiographs and escalates the rest to one Tier 2 backbone (EfficientNet-B4 or Swin-B), which adds Monte Carlo Dropout, test-time augmentation, temperature scaling and split conformal prediction for calibrated, flag-for-review uncertainty.

- **Training data:** NIH ChestX-ray14 (patient-disjoint splits)
- **Out-of-domain test:** CheXpert (zero-shot)

| Page | What it covers |
|------|----------------|
| [Architecture](architecture.md) | The `tcrp` package, its modules, and the import contracts between them. |
| [Ablation Studies](ablations.md) | The A1-A15 ablation matrix and how its genuine metrics are produced. |
| [Reproducibility](reproducibility.md) | Stage 1 and Stage 2, the CI gate, and what produced every reported number. |

!!! note "Clinical disclaimer"
    This project is a research artifact. It is **not** a medical device and must not be used for clinical diagnosis.
