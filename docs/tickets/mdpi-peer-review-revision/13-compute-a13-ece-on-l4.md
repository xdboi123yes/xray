# 13: Compute the pooled ECE of the proposed cascade (A13) on the Colab L4

**What to build:** Table 4 prints "--" for the ECE of A13, the proposed configuration, because `scripts/evaluate_tiered.py` writes only `compute_all_metrics` (accuracy, AUC, sensitivity, specificity, F1, precision, MCC) and no per-image probabilities. Make the evaluator also record the 15-bin ECE (and the per-image probabilities it was computed from), rerun `eval_A13` on the Colab L4, and replace "--" in the manuscript with the measured value.

**Blocked by:** 12: Close the remaining reviewer risks in the revised manuscript and response letter

**Status:** claimed

- [x] `scripts/evaluate_tiered.py` adds `ece` (15 equal-width bins, `tcrp.evaluation.metrics`) to the result JSON `metrics`, and writes the per-image probabilities beside it (with a source record, see `docs/reproducibility.md#result-sources`). A unit test covers the new key on a smoke run.
- [ ] On the L4, with the Stage 1 and Stage 2 trees restored from Drive (`docs/agents/colab-l4.md`), `python -m scripts.run_stage2 --rerun eval_A13` reruns A13 and its dependents (`ablation_json`, figures, `provenance_gate`). Cost: about 4.5 L4 hours (4,850 test images, MC Dropout 20 × TTA 10 on the 43.9% escalated).
- [ ] Before accepting the run, compare the new A13 JSON with the pinned one: AUC 0.926, accuracy 0.868, sensitivity 0.845, specificity 0.874, escalation 43.9%, T_cal 1.621, and every conformal statistic in Table 7 must be unchanged. If MC Dropout sampling makes any printed number move, stop and decide with the user before touching the manuscript.
- [ ] The rerun changes the SHA-256 of `A13_Tiered_ArkPlus.json`, `ablation.json`, and `ablation_overview.png`, so `outputs/provenance/rerun_manifest.json` changes. Coordinate with the `v1.0-mdpi-rev1` release (ticket 10) before pushing new pinned files.
- [ ] Manuscript: Table 4 A13 ECE, the Table 4 footnote and Section 3.5 sentence that explain the missing value, Figure 2 (rebuilt from `ablation.json`), and the response letter (R2-C9) are updated; `tests/unit/test_manuscript.py` already checks the Table 4 row against `ablation.json`.
- [ ] `make lint`, `make test`, and `make paper` pass.

## Comments

- 2026-11-30: Evaluator part done. `write_results()` in `scripts/evaluate_tiered.py` writes `metrics.ece` (15 bins), a `source` record, and `A13_Tiered_ArkPlus_predictions.csv` with a `.source.json` sidecar; `eval_A13` in `scripts/run_stage2.py` declares both new files as outputs (so the pinned Drive tree fails `provenance_gate` until A13 reruns). Tests: `tests/unit/test_evaluate_tiered.py`, `tests/unit/test_stage2.py::test_a13_step_declares_its_per_image_probabilities_and_their_source`. A write failure now fails the step instead of printing a warning. Remaining: the L4 rerun and the items after it.
