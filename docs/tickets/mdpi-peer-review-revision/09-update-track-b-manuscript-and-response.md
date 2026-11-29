# 09: Update MDPI Track B manuscript (clean & highlighted), figures, and point-by-point response letter

**What to build:** Update the MDPI Diagnostics manuscript package anchored to the submitted baseline into complete Track B clean and blue-highlighted LaTeX documents populated with every verified Track B table, metric, confidence interval, print-legible 300-DPI Figure 2, 15-bin reliability diagram, synthetic quality comparison grid, and L4 complexity/latency table; perform a thorough English grammar and clarity edit aligned with the domain glossary; finalize the point-by-point reviewer response letter addressing every Reviewer 1 remark and all 15 Reviewer 2 comments with zero remaining placeholder upgrade markers; keep Track A intact as a fallback; verify clean PDF compilation with zero missing citations or cross-references.

**Blocked by:** 07: Execute Track B calibration, full ablation/revision analyses, CheXpert, and L4 latency benchmarks; 08: Audit and replace five unverified bibliography entries with DOI-verified 2024–2026 publications

**Status:** open

- [ ] Clean and blue-highlighted Track B LaTeX manuscripts compile into valid PDFs with zero undefined citations, broken cross-references, or missing figure assets.
- [ ] All numbers across Abstract, Methods, Experimental Design, Results, Discussion, Conclusions, Tables 1–5, and Figures match the verified Track B artifacts identically.
- [ ] Architecture text and diagrams unambiguously present Tier 2 as a single selected specialist backbone (never an ensemble) and distinguish Escalation from Human Deferral per the domain glossary.
- [ ] All Reviewer 1 remarks (English polish, symbol definitions, 74% empirical basis, validation routing optimization, CLAHE 224x224 rationale, Delta definition, enlarged Figure 2, complexity/timing) and Reviewer 2 Comments 1–15 are fully addressed with exact Track B evidence.
- [ ] The point-by-point response letter contains zero remaining temporary upgrade placeholders and matches every manuscript edit and table/figure reference.
- [ ] Track A remains preserved untouched as an emergency fallback package.

## Comments

**2026-11-29 — reference issues found after ticket 08.** `python -m scripts.verify_references bib paper/mdpi/track_a_no_rerun/ref.bib` reports:

- `graham2023uncertainty` (cited twice in the Introduction): its DOI `10.1016/j.artmed.2023.102511` resolves to an unrelated article ("Midwifery learning and forecasting…"), and a Crossref title search finds no matching paper. Treat it as an unverified placeholder and replace it. `lambert2024trustworthy` (already in the bibliography, a review of uncertainty quantification for medical image analysis) fits both citing sentences.
- Cited 2025–2026 entries without a DOI: `baur2025benchmarking` and `aperstein2025multipathology` (arXiv preprints; add `10.48550/arXiv.<id>` or a published version), `penso2025conformal` (MICCAI 2025), and `Cristea2026` (KES 2026, "Ongoing publication").
