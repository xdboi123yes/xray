# Coding standards

Read during review. Mechanical rules live in the linters and CI (`make lint`, `make check-imports`, `make check-lang`); this file holds the judgement calls.

## Pipeline scripts fail loudly

Scripts under `scripts/` that produce paper evidence exit non-zero when an input is missing, a fit diverges, a cohort is empty, or a number is non-finite. Flag any path that prints a warning and carries on: evaluating randomly initialised weights, falling back to `T=1.0`, skipping an analysis, or `return`-ing with exit 0 before writing its output. The Stage 2 runner treats exit 0 plus present outputs as success, so a soft failure becomes a published number.

## Parameters come from the recorded artifact

Experiment parameters (generation strength, escalation rate, thresholds, pass counts) are read from the artifact that recorded them (`synthetic_generation_summary.json`, a result JSON, `tier1_mobilenet_threshold.json`) or passed explicitly by `scripts/run_stage2.py`. Flag a literal or CLI default that restates a measured value: it silently diverges when the experiment changes.

## Citations match their source

For every added or changed `\cite` in `paper/`, the key's row in `docs/references-audit.md` names the cited work and its DOI and states what the sentence cites it for, and the citing sentence claims only what that work's abstract supports. A row whose "Cited for" no longer matches the sentence is stale. Flag a citation whose sentence overstates the source (a review cited as an empirical result, a CT study cited for radiograph benchmarks). `python -m scripts.verify_references doi <DOI>` prints the record and abstract to check against.

## Manuscript numbers trace to an artifact

For every added or changed number in `paper/`, `tests/unit/test_manuscript.py` either checks it against the result file that produced it (scoped to its table row with `_row`/`_table`) or checks the inputs it is derived from (e.g. 56.1% = 100 − escalation rate). Flag a number with neither, and a caption or sentence that describes a result differently from its source record (routing, passes, raw vs. temperature-scaled probabilities; see `docs/reproducibility.md#track-b-result-sources`).
