# Point-by-Point Response to Reviewers — MDPI *Diagnostics*

**Manuscript title:** *TCR-P: A Tiered Confidence-Routing System for Pneumothorax Detection in Chest Radiographs*
**Authors:** Daniela-Maria Cristea, Alperen Yörük, Henning Müller, and László Barna Iantovics
**Revision package:** full patient-disjoint rerun: `paper/manuscript_clean.tex` and `manuscript_highlighted.tex` (revisions in blue)

---

> **Internal note for co-authors (Prof. László Barna Iantovics and Prof. Henning Müller):**
> This letter accompanies the revised manuscript. Every number in it comes from the verified Stage 2 artifacts of the Colab Pro NVIDIA L4 rerun (git commit `3644503`, with A14, A14b, the ablation table, and Figures 2 and 5 rerun at `4ec755c` using the validation temperature while every other artifact kept its SHA-256; provenance gate passed, 59 artifacts SHA-256 verified, `outputs/provenance/rerun_manifest.json`). `tests/unit/test_manuscript.py` re-reads those artifacts and checks that the manuscript prints the same values.
>
> **Results that differ from the submitted manuscript** (please review before submission):
> - The Tier-1 resolution rate is **56.1%** (43.9% escalation), not 74%. The deadband controller saturates at τ_max = 0.95 on NIH streams (Table 8).
> - Synthetic augmentation gave **no measurable benefit** (A8 without synthetics: AUC 0.919 vs. A6: 0.913). The manuscript now says so.
> - MC Dropout and TTA **do not improve calibration** in the rerun. Calibration gains come from temperature scaling, which also *increases* class-wise ECE (0.097 → 0.126).
> - The Tier-1 vs. TCR-P AUC difference is **not significant** (Δ = −0.003, p_Holm = 0.443). Accuracy, specificity, and F1 gains are significant.
> - CheXpert zero-shot AUC is 0.708 on the 202-image cohort and **0.776 on the expanded 4,000-patient cohort**.
> - The Transformer Tier 2 is now called **Swin-B (ImageNet-22k)**, not "domain-pretrained Swin-B". The rerun trained it from `timm` ImageNet weights; the official Ark+ checkpoint was never loaded. Every number is unchanged. Ark+ is now cited only as related and future work (new Limitation 6), and Section 4.2 and Table 3 give each model's actual initialisation and hyperparameters (the base EfficientNet-B4 and Swin-B runs used lower learning rates and smaller batches than Tier 1).
> - A14 and A14b now apply the A13 Tier-2 validation temperature (T_cal = 1.6205). Compared with the earlier raw-probability run, A14b AUC moved from 0.780 to 0.776 and ECE from 0.205 to 0.169, and the A14-Youden threshold applied to A14b now gives sensitivity 0.487 (previously 0.610). The conclusions are unchanged.
>
> **Reference audit (2026-11-29):** The five flagged `ref.bib` entries (`sharma2025mobilenetv2`, `chen2026efficientnet`, `patel2025vision`, `gupta2026calibrated`, `jmir2026luana`) and `graham2023uncertainty` (whose DOI resolves to an unrelated article) were removed. Each use now cites a DOI-verified work: `aladhaileh2025dlaad` (doi:10.3389/fmed.2024.1511389), `ucan2025efficientnet` (doi:10.7717/peerj-cs.2968), `yao2025evax` (doi:10.1038/s41746-025-02032-z), `awasthi2025collaborative` (doi:10.1148/ryai.240277), `lambert2024trustworthy` (doi:10.1016/j.artmed.2024.102830), and `hunter2025realworld` (doi:10.1016/j.acra.2024.10.012). The arXiv preprints `baur2025benchmarking` and `aperstein2025multipathology` now carry their DataCite DOIs (10.48550/arXiv.2508.04457 and 10.48550/arXiv.2509.10348, both resolving to the arXiv records). Two cited entries still lack a DOI: `penso2025conformal` (MICCAI 2025; no Crossref record found for the title) and `Cristea2026` (KES 2026, in press). 16 of the 39 cited references (41%) date from 2022–2026.

---

We sincerely thank both reviewers for their thorough and constructive feedback. To answer the methodological concerns completely, we did more than edit the text: we **retrained and re-evaluated every model** on strictly patient-disjoint partitions, fitted temperature scaling and conformal quantiles on two disjoint splits, ran the complete revision analysis suite, and benchmarked all backbones on a single GPU. All revisions are highlighted in blue in `manuscript_highlighted.tex`. Section, table, and figure numbers below refer to the revised manuscript.

**Summary of the rerun.** NIH ChestX-Ray14 was re-partitioned at the patient level into Training (10,549 patients / 22,234 images), Validation (1,582 / 3,259), Calibration (679 / 1,469), and test (2,261 / 4,850) splits with zero pairwise patient overlap (Table 2). Tier 1, both Tier-2 backbones, and the A8, A9, A11, A12, and A15 ablation models were retrained on an NVIDIA L4 GPU. All sixteen configurations were re-evaluated with one evaluator (Table 4, Figure 2).

---

## Response to Reviewer 1

### R1.1 — English language and long sentences
> *"The English could be improved to more clearly express the research... Some of the longer sentences need grammar enhancement."*

**Response:**
We edited the whole manuscript for grammar and clarity. We split long sentences (in the Introduction, Section 3.5, and the Discussion), removed redundant qualifiers, and corrected errors such as *"such models are poor probability calibration"* → *"deep classifiers routinely exhibit poor probability calibration"* and *"Unlike Gradient-weighted Grad-CAM"* → *"Unlike Gradient-weighted Class Activation Mapping (Grad-CAM)"*. We also aligned the terminology throughout: *escalation* (Tier 1 → Tier 2, an automated compute decision) is now distinguished from *human deferral* (radiologist review of a Tier-2 output), and the dataset subsets are consistently called the *Validation Split* and the *Calibration Split* (Section 3.1).

### R1.2 — Undefined parameters on page 4 ($f_1$, outer indices of $p_1$, etc.)
> *"Some of the parameters on page 4, lines 144-145, are not defined. e.g. f1, the outer indices of p1, etc."*

**Response:**
Section 3.2 (*Tiered Classifier and Notation*) now defines all of these symbols. The label space is $\mathcal{Y} = \{0, 1\}$ (0 = No Finding, 1 = Pneumothorax). The Tier-1 network $f_1 : \mathbb{R}^{3\times 224\times 224} \to \mathbb{R}^2$ outputs the logits $(f_1(x)_0, f_1(x)_1)$. The softmax vector is $p_1(x) = (p_1(x)_0, p_1(x)_1)$, whose outer indices 0 and 1 refer to the two classes. The confidence is $c_1(x) = \max(p_1(x)_0, p_1(x)_1) \in [0.5, 1]$, and $f_2$ denotes the Tier-2 network.

### R1.3 — How the 74% Tier-1 resolution rate was established
> *"How the level of 74% cases handled by the Tier 1 has been established (page 4, line 158) - what was the experimental setup, the dataset(s) used, etc.?"*

**Response:**
Thank you for this question; answering it rigorously changed the number. Section 3.2 ("Empirical Tier-1 resolution rate") and the caption of Figure 1 now state that the rate was **measured on the patient-disjoint NIH ChestX-Ray14 test split** ($n = 4{,}850$ radiographs, 2,261 patients) under the dynamic routing of Section 3.3 ($W = 50$, $\delta = 0.05$, deadband $[0.65, 0.85]$, $\tau \in [0.50, 0.95]$). In the retrained system, Tier 1 resolved **56.1%** of radiographs and escalated **43.9%**. Across ten random permutations of the test stream, the escalation rate was **43.74 ± 0.08%** (Table 8). The submitted 74% came from the legacy, non-patient-disjoint split and is superseded. Section 5.5 explains why escalation is close to 44%: the rolling mean Tier-1 confidence exceeds the upper deadband bound early, so the threshold rises to τ_max.

### R1.4 — Empirical selection of $\tau_0$, $W$, and $\delta$
> *"Is it possible to set tau0, W and delta empirically (and more correctly) rather than 'non-optimized engineering defaults' as stated on page 4, lines 166-167? How this could be achieved?"*

**Response:**
Yes. Section 3.3 now describes a **validation-only grid search** over $(\tau_0, W, \delta) \in \{0.65, \dots, 0.85\} \times \{25, 50, 100\} \times \{0.00, 0.02, 0.05, 0.10\}$ (60 configurations), and Section 5.5 and Table 8 report its results. Every dynamic configuration ($\delta > 0$) converged to $\bar\tau \approx 0.94$ and 42.2–44.8% escalation, whatever $\tau_0$ and $W$. Static thresholds escalated 8.4–25.0%. Dynamic routing bought higher validation AUC (0.892–0.901 vs. 0.882–0.887) and specificity (0.883 vs. 0.862–0.877) with a larger escalation budget. It did not improve sensitivity at the 0.50 decision threshold (0.755–0.760 vs. 0.762–0.777). The grid therefore shows empirically that the routing parameters trade compute for AUC and specificity, while sensitivity targets must be met by the decision threshold (Section 5.8, Table 10). To avoid test-set tuning, the test results keep the pre-specified parameters, and Section 3.3 now states exactly how $\tau_0$ was initialised.

### R1.5 — Definition of $y$ and $\hat{f}$ in Equation (2)
> *"What are y and f_hat from Eq. (2)?"*

**Response:**
In Section 3.5, $y \in \mathcal{Y} = \{0, 1\}$ is a candidate class label (No Finding or Pneumothorax) over which the prediction set ranges. $\hat{f}(x)_y \in [0, 1]$ is the Tier-2 probability for class $y$, temperature-scaled and averaged over the MC Dropout and TTA passes. Equation (3) (the conformal set) is followed by an explicit sentence defining both symbols.

### R1.6 — Meaning of CLAHE $224\times 224$ in Figure 1 and selection of 224
> *"What is the meaning of CLAHE 224x224 from the preprocessing block in Fig. 1? Why the value of 224 was selected?"*

**Response:**
Section 4.2 now states that the block denotes two steps: Contrast-Limited Adaptive Histogram Equalisation (CLAHE; clip limit 2.0, 8 × 8 tiles), which enhances faint pleural lines while limiting noise amplification, followed by resizing to 224 × 224 pixels. We chose 224 because it is the native input geometry of all three pretrained backbones. Swin-Base (`swin_base_patch4_window7_224`) partitions a 224 × 224 input into 4 × 4 patches and 7 × 7 attention windows, and the ImageNet MobileNetV2 and EfficientNet-B4 checkpoints were pretrained at the same resolution. Table 3 lists the preprocessing parameters.

### R1.7 — Definition of $\Delta$ on page 8
> *"What is capital_delta on page 8, line 295?"*

**Response:**
Section 5.2 and the caption of Table 5 now define $\Delta$ at first use as the paired difference **Model 2 minus Model 1** on the same test radiographs (positive values favour Model 2), reported with its patient-clustered 95% confidence interval. For the backbone comparison, Model 2 is Swin-B and Model 1 is EfficientNet-B4.

### R1.8 — Legibility of Figure 2 at 100% zoom
> *"The text in Fig. 2 is too small to read at 100% zoom. It should be enlarged."*

**Response:**
We regenerated Figure 2 (`ablation_overview.png`) from the rerun results at 300 DPI with enlarged typography: axis labels 14 pt, configuration labels 13 pt bold, and value annotations 12 pt bold. The AUC axis is widened so that the CheXpert rows (A14, A14b) remain readable. All other figures (Figures 3–5) are also rendered at 300 DPI.

### R1.9 — Theoretical and experimental computational complexity
> *"There are no theoretical (computational complexities) or experimental (execution times for training, testing, etc.) time consumption levels in the paper..."*

**Response:**
Section 5.7 and Table 9 now report, for each backbone, the exact parameter count and GFLOPs at 224 × 224: MobileNetV2 2.88 M / 0.60; EfficientNet-B4 18.47 M / 3.01; Swin-B 87.27 M / 30.86. They also give CUDA-synchronised NVIDIA L4 latency (batch size 1, 20 warm-up and 100 timed iterations), peak VRAM, and training wall-clock time. Single-pass inference takes 5.67 ms (MobileNetV2), 17.82 ms (EfficientNet-B4), and 24.87 ms (Swin-B). Vectorised 200-pass MC Dropout × TTA takes 374.0 ms (EfficientNet-B4) and 1297.2 ms (Swin-B). Preprocessing costs 0.57 ms and host-to-device transfer 0.21–0.22 ms per image. Training took 16.3 min (Tier 1), 56.9 min (EfficientNet-B4), and 109.3 min (Swin-B). At the measured 43.9% escalation rate, routing reduces expected FLOPs relative to always running Tier 2 by 36.1% (EfficientNet-B4) and 54.1% (Swin-B) for single-pass inference, and by 56.0–56.1% with full uncertainty quantification.

---

## Response to Reviewer 2

### R2-C1 — Ambiguity in the actual structure of Stage 2 (independent alternatives vs. ensemble)
**Response:**
Thank you for catching this inconsistency. EfficientNet-B4 and Swin-B are **independent, mutually exclusive Tier-2 alternatives**; TCR-P never combines them. Configurations A2–A10 use EfficientNet-B4 and A11–A15 use Swin-B. Swin-B is the Tier-2 backbone of the proposed configurations (A13, A15) because the paired comparison favours it in AUC (Δ = +0.025, 95% CI [+0.014, +0.037], p_Holm < 0.001) and sensitivity (Δ = +0.102, Cohen's h = +0.246, p_Holm = 0.002; Table 5). The Abstract, Introduction, Section 3.1 (new paragraph "Tier-2 backbone selection"), Figure 1 (now labelled "One selected Tier-2 backbone: either EfficientNet-B4 or Swin-B"), Table 3, Table 4, and the Conclusions now all describe this single-backbone design. We also corrected how the Transformer backbone is described: every model in the rerun was trained from ImageNet weights, so the revision calls it Swin-B (ImageNet-22k pretrained, ImageNet-1k fine-tuned) rather than the domain-pretrained Ark+ model, and Limitation 6 notes that domain-pretrained initialisation was not evaluated.

### R2-C2 — Clarifying patient-level data partitioning and patient counts
**Response:**
Section 4.1 ("Patient-disjoint partitioning") now describes the grouping rule: all images sharing the 8-digit NIH patient identifier (the `Image Index` prefix) go to exactly one partition by stratified patient-level sampling. Table 2 reports images, unique patients, class counts, and prevalence for each split. An automated assertion verifies zero patient overlap for all six split pairs before any training, generation, or calibration step, and the split files are hashed into the provenance manifest. Our audit of the submitted baseline found patient overlap in the legacy split files, so **all models were retrained and all results recomputed** on the new partitions (Training 10,549 patients / 22,234 images; Validation 1,582 / 3,259; Calibration 679 / 1,469; test 2,261 / 4,850). Limitation 1 in Section 6.2 records this correction.

### R2-C3 — Ambiguity in diagnostic label extraction and exclusion criteria
**Response:**
Section 4.1 now gives the exact criteria, verified against `Data_Entry_2017.csv` (112,120 radiographs, 30,805 patients):
- **Positive (y = 1, Pneumothorax):** any radiograph whose `Finding Labels` contains `Pneumothorax`: 2,194 isolated plus 3,108 co-occurring with other findings, for 5,302 images from 1,487 patients.
- **Negative (y = 0, No Finding):** only radiographs labelled exactly `No Finding` (60,361 images, 24,907 patients), capped at a 5:1 negative-to-positive ratio (seed 42).
- **Excluded:** the 46,457 radiographs (14,141 patients) with non-pneumothorax pathologies only.

Limitation 5 in Section 6.2 discusses how excluding other pathologies simplifies the negative class relative to an unselected reading list.

### R2-C4 — Details on synthetic data generation and quality evaluation
**Response:**
Section 3.6 and Table 3 now give the full protocol. We used off-the-shelf Stable Diffusion v1.5 img2img (no fine-tuning), conditioned on **all 3,609 Training Split pneumothorax radiographs** (three variations per seed, strength 0.15, guidance 7.5, 50 steps, exact positive and negative prompts). Generation runs in resumable batches of 200 seeds, and a batch is admitted only if its Inception-v3 FID against real training pneumothorax radiographs is ≤ 50.0. Section 5.6 reports the outcome: **14 of 19 batches** passed, admitting **8,400** synthetic radiographs from 853 training patients (mean accepted FID 44.53, range 39.24–49.56; rejected batches reached 154.46), with zero overlap with non-training patients. Figure 4 is the requested qualitative grid of real seeds and accepted variations. The downstream comparison is reported honestly: A8 (no synthetics) reached AUC 0.919 and ECE 0.048 versus A6 (with synthetics) at 0.913 and 0.046, so **synthetic augmentation showed no measurable benefit** in this study. The absence of radiologist adjudication of synthetic images is listed as Limitation 5.

### R2-C5 — Independence of calibration and validation sets
**Response:**
The contradiction is resolved in both the text and the pipeline. Temperature scaling ($T_{\text{cal}}$) is fitted **only on the Validation Split** (n = 3,259) by minimising NLL. The split-conformal quantile $\hat{q}$ is then computed **only on the disjoint Calibration Split** (n = 1,469; 679 patients) from temperature-scaled probabilities. No radiograph is used in both steps (Section 3.5). The pipeline enforces this order and fails otherwise. For the EfficientNet-B4 reference pipeline, $T_{\text{cal}} = 1.576$ and $\hat{q} = 0.781$ (Table 7).

### R2-C6 — Adaptive threshold mechanism and pseudocode
**Response:**
Section 3.3 specifies the deadband controller (Equation 1), and Algorithm 1 (Table 1) gives step-by-step pseudocode covering the warm-up over the first W radiographs, the FIFO window, the deadband [0.65, 0.85], clamping to [0.50, 0.95], and the label-free update. Section 3.3 also states the initial threshold exactly. The ablation evaluator starts from the Tier-1 validation Youden point (τ₀ = 0.548), and the arrival-order analysis runs the same controller from τ₀ = 0.75. Both converge to about 44% escalation because the controller saturates at τ_max (Section 5.5). The paired statistical comparisons and the clinical operating points (Tables 5 and 10) instead use a single-pass cascade with a static τ = 0.75 (15.7% escalation), so that both models in each pair are scored on identical radiographs.

### R2-C7 — Sensitivity to sample arrival order
**Response:**
Section 5.5 and Table 8 now report the arrival-order experiment. Across **ten random permutations** of the test stream, escalation was 43.74 ± 0.08% (range 43.57–43.88%), AUC 0.9211 ± 0.0003, sensitivity 0.832 ± 0.001, and specificity 0.880. Adversarial orderings matter more: easy-to-hard lowered escalation to 36.3% and hard-to-easy to 19.9%, because a hard-first stream drives τ down to τ_min. Sensitivity stayed within 0.829–0.834 and AUC within 0.920–0.922 in every ordering, while accuracy fell to 0.850 in the hard-first stream. Prevalence blocks (negatives first, positives first) changed no metric by more than 0.003. Limitation 4 discusses the implications.

### R2-C8 — Separating sources of uncertainty (MC Dropout vs. TTA)
**Response:**
Section 3.4 formalises the **Law of Total Variance** decomposition (Equation 2) into within-view epistemic variance $\sigma^2_{\text{MC}}$ and between-view perturbation variance $\sigma^2_{\text{TTA}}$, with batch normalisation held in evaluation mode during MC Dropout. It also states the human deferral rule ($\sigma^2_{\text{total}}(x)_{\hat{y}} > 0.10$ or $|C(x)| > 1$). We added the TTA-only configuration **A5b** to complete the $2\times 2$ ablation: A4 (none) AUC 0.915 / ECE 0.046, A5 (MC only) 0.913 / 0.047, A5b (TTA only) 0.913 / 0.050, and A6 (MC + TTA) 0.913 / 0.046 (Table 4). In A6, the mean epistemic variance (0.0016) is an order of magnitude smaller than the TTA variance (0.0214), so input-perturbation sensitivity dominates. Section 5.3 states the consequence plainly: in the rerun, MC Dropout and TTA improve neither calibration nor discrimination; their role is to supply the deferral signal.

### R2-C9 — Calibration probability assessment (15 bins, Brier, NLL, class-ECE, reliability plots)
**Response:**
Section 3.5 defines ECE over $M = 15$ equal-width bins on [0, 1] and states which rows of Table 4 use temperature-scaled probabilities. Section 5.3 adds Table 6 and the 15-bin pre/post-temperature reliability diagrams (Figure 3). Temperature scaling reduced top-label ECE from 0.070 to 0.016, Brier from 0.110 to 0.104, and NLL from 0.395 to 0.346, and moved the calibration slope from 0.592 to 1.065. We also report a less favourable result: class-wise ECE rose from 0.097 to 0.126, and the positive-class reliability curve stays below the diagonal, which a single global temperature cannot correct.

### R2-C10 — Revising the conformal prediction coverage claim
**Response:**
Section 3.5, Section 5.4, and Limitation 3 now distinguish **finite-sample statistical coverage under exchangeability** from **clinical utility**. Table 7 reports marginal and class-conditional coverage, mean set size, and singleton, two-class, and empty-fallback rates. On the Calibration Split, coverage was 0.952 (No Finding 0.963, Pneumothorax 0.891) with 79.2% singletons, 20.8% two-class sets, and no empty fallbacks. On escalated test radiographs, coverage was 0.950 (A7), 0.976 (A13), and 0.959 (A15), but singletons were only 41.3%, 27.8%, and 53.2%, and A15 covered just 0.861 of escalated pneumothoraces. We state explicitly that two-class sets are calibrated abstentions and that adaptive (APS/RAPS) and class-conditional conformal methods are needed.

### R2-C11 — Statistical comparisons in Table 4 (CIs, resampling unit, multiplicity, effect sizes)
**Response:**
The statistical comparison is now Table 5, and Section 4.3 describes the method. We use **2,000 patient-clustered bootstrap resamples** (patients, not images, are resampled) with 95% percentile CIs for every score and difference, DeLong (AUC), McNemar (accuracy), and bootstrap (other proportions) tests, **Holm–Bonferroni adjustment** across the five metrics of each comparison, and **effect sizes** (Δ for AUC, Cohen's h for proportions). Both models in each pair are scored on identical test radiographs. For Swin-B versus EfficientNet-B4: AUC +0.025 [+0.014, +0.037], p_Holm < 0.001; sensitivity +0.102 [+0.070, +0.140], h = +0.246, p_Holm = 0.002; specificity −0.021 [−0.032, −0.009], p_Holm = 0.003; F1 +0.032, p_Holm = 0.012; accuracy not significant (p_Holm = 0.638).

### R2-C12 — Tempering claims of superiority over single-stage MobileNetV2
**Response:**
We agree, and the rerun confirms your concern. Table 5 now includes a **direct paired comparison of Tier 1 (MobileNetV2) against the TCR-P cascade**. The AUC difference is not significant (Δ = −0.003 [−0.010, +0.003], p_Holm = 0.443), and neither is sensitivity (p_Holm = 0.642). Accuracy (+0.021, p_Holm < 0.001), specificity (+0.024, p_Holm = 0.002), and F1 (+0.033, p_Holm = 0.002) improve, with small effect sizes (h ≤ 0.071). The Abstract, Sections 5.1, 5.2, and 6.1, and the Conclusions now explicitly avoid claiming discriminative superiority. They position TCR-P around selective computation, accuracy and specificity, calibrated probabilities, and explicit human deferral.

### R2-C13 — External evaluation limitations on CheXpert
**Response:**
Section 5.9, Table 11, and Figure 5 now report two zero-shot cohorts. **A14** (202 expert-adjudicated validation frontals, 7 positives) gives AUC 0.708 (patient-bootstrap 95% CI [0.443, 0.937]) and sensitivity 0.714 (Wilson CI [0.359, 0.918]); we state that seven positives cannot support conclusions. **A14b** (expanded cohort: 4,000 patients, 800 positives, one definitive-label frontal per patient) gives AUC 0.776 [0.758, 0.794], sensitivity 0.811 [0.783, 0.837], and specificity 0.633 [0.616, 0.650]; Tier 1 escalated 72.9% of these radiographs. The threshold-recalibration analysis shows that the NIH-validation Youden threshold (0.548) barely changes performance. A threshold recalibrated on A14 (0.910) raises specificity to 0.852 but cuts sensitivity to 0.487, so a small external sample cannot recalibrate the operating point. Limitation 2 calls for site-specific calibration cohorts of adequate size.

### R2-C14 — Computational efficiency assessment and MC+TTA timing
**Response:**
Section 5.7 and Table 9 now separate single-pass inference from full uncertainty-enabled inference. All timings are CUDA-synchronised on one NVIDIA L4 (batch size 1, 20 warm-up and 100 timed iterations), with preprocessing (0.57 ms) and host-to-device transfer (0.21–0.22 ms) reported separately. Per backbone, Table 9 gives single-pass, MC-only (T = 20), TTA-only (K = 10), and vectorised MC × TTA (200 passes) latency with peak VRAM, plus training wall-clock time. Expected-cost reductions are computed at the **measured** 43.9% escalation rate, not an assumed one: −36.1% (EfficientNet-B4) and −54.1% (Swin-B) GFLOPs for single-pass inference, and −56.0% and −56.1% with MC × TTA (e.g., Swin-B 575.6 ms vs. 1297.2 ms per image). We also state that MC × TTA dominates the cost: an escalated Swin-B case takes about 1.3 s even when vectorised (Limitation 7).

### R2-C15 — Clinical error analysis and reproducibility
**Response:**
Section 5.8 (Table 10) and Section 6.1 now analyse the asymmetry between false negatives and false positives. At the default 0.50 threshold, the cascade missed 133 of 918 pneumothoraces (FNR 0.145) with 504 false alarms. Reaching ≥ 95% sensitivity needs a threshold of 0.163: sensitivity 0.952 (FNR 0.048, 44 missed), specificity 0.593, and 1,601 false alarms, so 51.0% of radiographs are flagged. We note that a deployment threshold must be fixed on validation data. For reproducibility, the Data Availability Statement now points to the public repository and release `v1.0-mdpi-rev1`. The release provides the trained model weights, the frozen library versions (`requirements-lock.txt`), the exact split and preprocessing code, `config.yaml`, the CI-verified tests, and a provenance manifest that records the git commit and SHA-256 digests of every checkpoint, split file, and result table.
