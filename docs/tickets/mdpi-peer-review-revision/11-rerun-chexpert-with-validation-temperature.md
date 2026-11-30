# 11: Re-run A14/A14b with the validation temperature and refresh the Track B manuscript

**What to build:** The A14 and A14b zero-shot CheXpert evaluations scored raw Tier-2 probabilities against a conformal q̂ fitted on temperature-scaled ones, because `scripts/evaluate_chexpert.py` built `TieredSystem` without `T_cal` (fixed in `366d606`: the cascade now inherits the conformal predictor's temperature). Re-run only those two evaluations and everything built from them on the Colab L4, then update the Track B manuscript and response letter with the new numbers, so the CheXpert rows use the same probability scale as A13 before the release is tagged.

**Blocked by:** 09: Update MDPI Track B manuscript (clean & highlighted), figures, and point-by-point response letter

**Status:** resolved (2026-11-30). A14 and A14b ran with `T_cal=1.6205`; the provenance gate passed with 59 artifacts, and only A14, A14b, `ablation.json`, and the lock file's commit line changed against the previous manifest.

- [x] On the L4, with the Stage 1 and Stage 2 trees restored from Drive, `python -m scripts.run_track_b_stage2 --rerun eval_A14 eval_A14b --drive-sync-dir <Track B Drive dir> --chexpert-cache-dir <cache>` finishes `eval_A14`, `eval_A14b`, `ablation_json`, `thesis_figures`, and `provenance_gate`. The A14/A14b logs show `T_cal=1.6205`, and every other result keeps its SHA-256 from the previous manifest.
- [x] The new `A14*.json`, `ablation.json`, `rerun_manifest.json`, `requirements-lock.txt`, and `paper/*.png` are pulled locally, and the two figures are copied into `paper/mdpi/track_b_rerun/`.
- [x] `tests/unit/test_track_b_manuscript.py` passes after the A14/A14b numbers are updated wherever they appear (Abstract, Table 4, Section 5.9, Table 11, Limitation 2, response letter R2-C13 and internal note), and the "raw Tier-2 probabilities" caveats are removed from Section 3.5, Table 4, and Table 11.
- [x] `docs/reproducibility.md#track-b-result-sources` marks A14/A14b as temperature-scaled.

Cost: A14 is ~8 min (202 images); A14b is ~4 h (4,000 images at ~3.7 s each with MC Dropout × TTA). `eval_A14b` reads its recalibration threshold from the A14 JSON, so `--rerun eval_A14` always runs A14b too: check that `outputs/logs/stage2/eval_A14.log` shows `T_cal=1.6205` once A14 finishes (~8 min), and kill the run if it does not.
