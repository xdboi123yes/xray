# 08: Audit and replace five unverified bibliography entries with DOI-verified 2024–2026 publications

**What to build:** Audit the five flagged placeholder bibliography entries from the submitted manuscript against real scholarly publication records, replace every unverifiable entry with a real, DOI-verified 2024–2026 peer-reviewed publication matching each citation's scholarly context, update all corresponding in-text citations, verify zero undefined LaTeX citations, and maintain the strong recent-5-year citation ratio across both Track A and the upcoming Track B manuscript baseline.

**Blocked by:** 01: Clone repository, archive full-stack application, and prune to research-only layout

**Status:** resolved

- [x] All five flagged placeholder entries are removed completely from the bibliography and manuscript text.
- [x] Each replacement citation is a real, peer-reviewed 2024–2026 publication with a verified DOI, accurate authors, title, venue, volume/pages, and year.
- [x] Every in-text citation maps cleanly to its replacement bibliography key and fits the surrounding scholarly claim accurately.
- [x] The bibliography preserves >40% references published within the last five years and compiles with zero undefined citation warnings.
- [x] The internal co-author reference-audit warning is resolved and documented.

## Comments

**2026-11-29 — audit and replacement.** None of the five flagged entries has a Crossref or Europe PMC record, so all five were confirmed as placeholders and removed. Each replacement's DOI resolves at doi.org; authors, venue, volume, article number, and year come from its Crossref record, and its abstract (via Europe PMC) was checked against the citing sentence.

| Removed key | Replacement key | DOI |
|---|---|---|
| `sharma2025mobilenetv2` | `aladhaileh2025dlaad` | 10.3389/fmed.2024.1511389 |
| `chen2026efficientnet` | `ucan2025efficientnet` | 10.7717/peerj-cs.2968 |
| `patel2025vision` | `yao2025evax` | 10.1038/s41746-025-02032-z |
| `gupta2026calibrated` (Introduction) | `awasthi2025collaborative` | 10.1148/ryai.240277 |
| `gupta2026calibrated` (Related Work) | `lambert2024trustworthy` | 10.1016/j.artmed.2024.102830 |
| `jmir2026luana` | none (never cited in the text) | — |

`gupta2026calibrated` backed two different claims, so each use got its own source. Both sentences were reworded under `\rev{}` to match what the cited work actually reports. The recent-reference share (2022–2026) among cited works rose from 15/38 (39.5%, already below the 40% target) to 16/39 (41.0%). The same bibliography serves Track A and the Track B baseline (ticket 09).

`tests/unit/test_bibliography.py` checks placeholder removal, that every `\cite` resolves (by text and by a BibTeX probe with `mdpi.bst`), the pinned DOIs and years, and the recent share. The full `latexmk` build test skips locally because the TinyTeX install lacks 21 packages the MDPI class needs (`lineno`, `soul`, `cleveref`, `microtype`, …). See the build-verification comment below.

Out of scope, noted for ticket 09: `baur2025benchmarking` and `aperstein2025multipathology` cite arXiv preprints without DOIs, `penso2025conformal` (MICCAI 2025) has no DOI, and `Cristea2026` is marked "Ongoing publication".

**2026-11-29 — full build verified.** Installed the missing TeX Live packages via `tlmgr` (the list above, plus `frankenstein`, `was`, `translations`, `palatino`, `mathpazo`, `fpl`). `latexmk -pdf` builds both `manuscript_clean.tex` and `manuscript_highlighted.tex` (exit 0) with no undefined citations or references in the LaTeX log and zero BibTeX warnings. With Ghostscript 10.08.0 installed (`brew install ghostscript`), `test_manuscript_compiles_with_no_undefined_citations_or_references` runs end to end on both manuscripts with the real `.eps` logos and passes. It skips only on machines without `latexmk`, `pdflatex`, `bibtex`, or `gs`.

**2026-11-29 — sixth placeholder.** A full `python -m scripts.verify_references bib` audit found that `graham2023uncertainty`'s DOI (`10.1016/j.artmed.2023.102511`) resolves to an unrelated article, and no paper with its title exists. It was removed. Its first use (subtle radiographic features defeat automated classification) now cites `hunter2025realworld` (doi:10.1016/j.acra.2024.10.012; real-world pneumothorax AI sensitivity 0.60 overall vs. 0.89 for moderate/large), and its second use (Monte Carlo Dropout variance) cites `lambert2024trustworthy`. Using two sources keeps the 2022–2026 share at 16/39 (41.0%); `lambert2024trustworthy` alone would have dropped it to 39.5%. All 12 DOIs in `ref.bib` now pass the audit.

