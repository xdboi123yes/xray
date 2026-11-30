# Reference audit

One row per key cited in `paper/manuscript_clean.tex`: what the manuscript cites it for, and what that claim was checked against. `tests/unit/test_manuscript.py` fails when a cited key has no row or a row names a key the manuscript no longer cites. Check a DOI with `python -m scripts.verify_references doi <DOI>` (prints the record and abstract).

Basis values:
- **abstract**: the citing sentence was checked against the work's abstract.
- **full text**: the abstract is silent on the claim; it rests on the work's body (named section).
- **known result**: the work's central, widely reproduced contribution, which needs no DOI lookup (no DOI exists for most of these proceedings).

| Key | DOI or venue | Cited for | Basis | Checked |
|---|---|---|---|---|
| `diagnostics1` | 10.3390/diagnostics16010066 | chest radiography is among the most used imaging examinations; CNNs detect chest pathologies | abstract | 2026-11-30 |
| `roberts2023bts` | 10.1136/thorax-2023-220304 | pneumothorax incidence figures (spontaneous, iatrogenic, traumatic, tension) | full text (BTS guideline, epidemiology section); no abstract in Europe PMC | 2026-11-30 |
| `tschopp2015ers` | 10.1183/09031936.00219214 | primary spontaneous pneumothorax affects young healthy people (cited with `roberts2023bts` for incidence) | abstract (population); incidence numbers rest on `roberts2023bts` | 2026-11-30 |
| `diagnostics2` | 10.3390/diagnostics16162519 | automated detection on chest computed tomography (pleural plaques) | abstract | 2026-11-30 |
| `rajpurkar2018chexnext` | 10.1371/journal.pmed.1002686 | CheXNeXt approached radiologist-level discrimination | abstract | 2026-11-30 |
| `irvin2019chexpert` | AAAI 2019 | CheXpert dataset and evaluation framework; zero-shot cohorts | known result | 2026-11-30 |
| `sandler2018mobilenetv2` | CVPR 2018 | MobileNetV2, inverted residuals with linear bottlenecks | known result | 2026-11-30 |
| `aladhaileh2025dlaad` | 10.3389/fmed.2024.1511389 | MobileNetV2 used for chest X-ray classification | abstract (ticket 08) | 2026-11-29 |
| `tan2019efficientnet` | ICML 2019 | EfficientNet compound scaling | known result | 2026-11-30 |
| `ucan2025efficientnet` | 10.7717/peerj-cs.2968 | EfficientNet used for chest X-ray classification | abstract (ticket 08) | 2026-11-29 |
| `yao2025evax` | 10.1038/s41746-025-02032-z | multi-modal chest radiograph frameworks | abstract (ticket 08) | 2026-11-29 |
| `Cristea2026` | KES 2026, in press | multi-modal chest radiograph frameworks (authors' own work) | full text (authors' manuscript) | 2026-11-30 |
| `awasthi2025collaborative` | 10.1148/ryai.240277 | human-AI collaborative referral | abstract (ticket 08) | 2026-11-29 |
| `hunter2025realworld` | 10.1016/j.acra.2024.10.012 | subtle pneumothorax signs defeat automated detection | abstract (ticket 08) | 2026-11-29 |
| `mozannar2020consistent` | ICML 2020 | learning to defer; ambiguity near the decision boundary | known result | 2026-11-30 |
| `gal2016dropout` | ICML 2016 | MC Dropout as approximate Bayesian inference | known result | 2026-11-30 |
| `lambert2024trustworthy` | 10.1016/j.artmed.2024.102830 | review of uncertainty in trustworthy clinical AI; MC Dropout variance | abstract (ticket 08) | 2026-11-29 |
| `geifman2017selective` | NeurIPS 2017 | selective classification with a reject option | known result | 2026-11-30 |
| `liu2021swin` | ICCV 2021 | Swin Transformer, shifted-window self-attention | known result | 2026-11-30 |
| `vovk2005algorithmic` | Springer book, 2005 | conformal prediction, finite-sample coverage under exchangeability | known result | 2026-11-30 |
| `shafer2008tutorial` | JMLR 2008 | conformal prediction tutorial, coverage guarantee | known result | 2026-11-30 |
| `rombach2022high` | CVPR 2022 | latent diffusion (Stable Diffusion) | known result | 2026-11-30 |
| `wang2017chestxray` | CVPR 2017 | NIH ChestX-Ray14 dataset | known result | 2026-11-30 |
| `litjens2017survey` | 10.1016/j.media.2017.07.005 | deep learning became a method of choice across medical image analysis | abstract | 2026-11-30 |
| `guo2017calibration` | ICML 2017 | modern networks are poorly calibrated; temperature scaling; ECE | known result | 2026-11-30 |
| `baur2025benchmarking` | 10.48550/arXiv.2508.04457 | benchmark of how well uncertainty methods disentangle epistemic and aleatoric uncertainty in multi-label chest X-ray | abstract (arXiv) | 2026-11-30 |
| `ma2025arkplus` | 10.1038/s41586-025-09079-8 | Ark+ pretrained on expert labels from numerous chest-radiograph datasets | abstract | 2026-11-30 |
| `aperstein2025multipathology` | 10.48550/arXiv.2509.10348 | rejection mechanisms defer ambiguous chest radiographs to clinical experts | abstract (arXiv) | 2026-11-30 |
| `wang2019aleatoric` | Neurocomputing 2019 | TTA measures sensitivity to input perturbations | known result | 2026-11-30 |
| `romano2020classification` | NeurIPS 2020 | conformal classification for deep classifiers (APS) | known result | 2026-11-30 |
| `angelopoulos2021uncertainty` | ICLR 2021 | conformal sets for image classifiers (RAPS) | known result | 2026-11-30 |
| `angelopoulos2023gentle` | Found. Trends ML 2023 | introduction to conformal prediction | known result | 2026-11-30 |
| `penso2025conformal` | MICCAI 2025 | conformal prediction under label noise | full text (no Crossref record) | 2026-11-30 |
| `zhang2018mixup` | ICLR 2018 | mixup | known result | 2026-11-30 |
| `yun2019cutmix` | ICCV 2019 | CutMix | known result | 2026-11-30 |
| `selvaraju2017gradcam` | ICCV 2017 | Grad-CAM | known result | 2026-11-30 |
| `draelos2020hirescam` | arXiv 2020 | HiResCAM, faithful for convolutional layers | known result | 2026-11-30 |
| `zuiderveld1994contrast` | Graphics Gems IV, 1994 | CLAHE | known result | 2026-11-30 |
| `loshchilov2019decoupled` | ICLR 2019 | AdamW | known result | 2026-11-30 |
