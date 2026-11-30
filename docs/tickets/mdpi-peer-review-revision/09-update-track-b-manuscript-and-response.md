# 09: Update MDPI Track B manuscript (clean & highlighted), figures, and point-by-point response letter

**What to build:** Update the MDPI Diagnostics manuscript package anchored to the submitted baseline into complete Track B clean and blue-highlighted LaTeX documents populated with every verified Track B table, metric, confidence interval, print-legible 300-DPI Figure 2, 15-bin reliability diagram, synthetic quality comparison grid, and L4 complexity/latency table; perform a thorough English grammar and clarity edit aligned with the domain glossary; finalize the point-by-point reviewer response letter addressing every Reviewer 1 remark and all 15 Reviewer 2 comments with zero remaining placeholder upgrade markers; keep Track A intact as a fallback; verify clean PDF compilation with zero missing citations or cross-references.

**Blocked by:** 07: Execute Track B calibration, full ablation/revision analyses, CheXpert, and L4 latency benchmarks; 08: Audit and replace five unverified bibliography entries with DOI-verified 2024–2026 publications

**Status:** resolved

- [x] Clean and blue-highlighted Track B LaTeX manuscripts compile into valid PDFs with zero undefined citations, broken cross-references, or missing figure assets.
- [x] All numbers across Abstract, Methods, Experimental Design, Results, Discussion, Conclusions, Tables 1–5, and Figures match the verified Track B artifacts identically.
- [x] Architecture text and diagrams unambiguously present Tier 2 as a single selected specialist backbone (never an ensemble) and distinguish Escalation from Human Deferral per the domain glossary.
- [x] All Reviewer 1 remarks (English polish, symbol definitions, 74% empirical basis, validation routing optimization, CLAHE 224x224 rationale, Delta definition, enlarged Figure 2, complexity/timing) and Reviewer 2 Comments 1–15 are fully addressed with exact Track B evidence.
- [x] The point-by-point response letter contains zero remaining temporary upgrade placeholders and matches every manuscript edit and table/figure reference.
- [x] Track A remains preserved untouched as an emergency fallback package.

## Comments

**2026-11-29 — reference issues found after ticket 08.** `python -m scripts.verify_references bib paper/mdpi/track_a_no_rerun/ref.bib` reports:

- ~~`graham2023uncertainty`~~: resolved under ticket 08 (replaced by `hunter2025realworld` and `lambert2024trustworthy`).
- Cited 2025–2026 entries without a DOI: `baur2025benchmarking` and `aperstein2025multipathology` (arXiv preprints; add `10.48550/arXiv.<id>` or a published version), `penso2025conformal` (MICCAI 2025), and `Cristea2026` (KES 2026, "Ongoing publication").

**2026-11-29 — resolved.** Track B package in `paper/mdpi/track_b_rerun/`: `manuscript_clean.tex` / `manuscript_highlighted.tex` (differ only in the `\rev` macro; 20 pages each, zero undefined citations or references, no overfull boxes), `response_to_reviewers_track_b.md` (R1.1–R1.9, R2-C1–C15, no upgrade placeholders), Figures 2–5 at 300 DPI (ablation overview, 15-bin reliability, real-vs-synthetic grid, NIH vs. A14/A14b cross-dataset), Tables 1–11. `make paper` builds Track A and Track B; Track A is byte-for-byte unchanged.

- `tests/unit/test_track_b_manuscript.py` re-reads the verified artifacts and checks every reported number (splits, ablation rows, calibration, conformal, bootstrap/Holm, CheXpert Wilson/bootstrap CIs, L4 benchmarks, synthetic audit, threshold sweep), clean/highlighted parity, figure assets, superseded Track A numbers, "ensemble" wording, and the response letter. `tests/unit/test_bibliography.py` now covers both packages; CI runs both. The Track B evidence files in `outputs/results/` are now tracked (per-image prediction CSVs stay local).
- Results that differ from the submitted paper are flagged for co-authors at the top of the response letter: Tier-1 resolution is 56.1% (the deadband controller saturates at τ_max on NIH), synthetic augmentation showed no measurable benefit (A8 vs. A6), MC Dropout/TTA do not improve calibration (temperature scaling does, but class-wise ECE rises 0.097 → 0.126), and the Tier 1 vs. TCR-P AUC difference is not significant.
- Ticket 07 comment correction: the 15-bin pre/post-temperature report (ECE 0.0699 → 0.0156) is the single-pass Ark+ cascade (T = 1.800), not EfficientNet-B4. The A3–A15 evaluator starts routing at τ₀ = 0.548 (Tier-1 validation Youden), not 0.75.
- Track B `ref.bib`: added arXiv DOIs for `baur2025benchmarking` and `aperstein2025multipathology`. Still without a DOI: `penso2025conformal` (no Crossref record for the title) and `Cristea2026` (in press).

**2026-11-29 — retro follow-up.** Scripts now write a `source` record with every result (`tcrp.evaluation.provenance.result_source` / `write_source_sidecar`); the existing Stage 2 artifacts' sources are in `docs/reproducibility.md#track-b-result-sources`. Tracing them found that `scripts/evaluate_chexpert.py` built `TieredSystem` without the validation temperature, so A14/A14b scored raw Tier-2 probabilities while q̂ was fitted on scaled ones. `TieredSystem` now inherits the conformal predictor's temperature; the manuscript captions describe A14/A14b as raw, and the 0.50 decisions and Wilson intervals are unaffected. Rerun `eval_A14`/`eval_A14b` on the L4 to align them with A13. The clinical sweep thresholds are on `prob_cal` (T = 1.800), and Table 10 now says so. `order_sensitivity.json` `expected_single_pass_ms` uses Track A latencies (not reported in the manuscript).
