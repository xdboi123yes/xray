# 14: Seeded, batched A13 rerun on the Colab L4, with the per-image data Tables 5, 6 and 10 need

**What to build:** Ticket 13 recorded the A13 ECE (0.037) from an unseeded, batch-1 run of `scripts/evaluate_tiered.py` (3.0 L4 hours). Its per-image CSV holds only `image_id, y_true, tier, tiered_prob`. This ticket finishes the GPU half of ticket 13's widened scope: evaluate A13 through a batched path, seeded, and export everything the single-pass analyses need, so that Tables 5, 6 and 10 and Figure 3 can be recomputed for A13 without another GPU run.

**Blocked by:** 13: Evaluate the proposed cascade (A13) like every other row, seeded, and record its ECE on the Colab L4; the seeding of every Stage 2 evaluator (`tcrp.evaluation.seeding`, `--seed`, default `evaluation.seed` = 42).

**Status:** claimed

## Before the L4 (no GPU)

- [x] **One batched evaluator for A13.** Evaluate A13 through the batched tiered path of `scripts/evaluate_ablation.py` (as A3–A9 and A15 are), or give `evaluate_tiered.py` the same batching: Tier 1 on whole batches; the dynamic threshold replayed over the Tier 1 confidences in file order (routing depends only on them); escalated images through micro-batched AMP MC × TTA. Keep the A13 semantics: τ₀ = 0.548 from `tier1_mobilenet_threshold.json`, W = 50, δ = 0.05, the validation temperature, conformal q̂ on the Calibration Split, the deferral rule, `best_tier2_ark_plus.pth`. `outputs/results/q_hat_ark_plus.pt` (read by A14 and A14b) must still be written with T = 1.6205. A CPU test compares the old and new routing decisions on a fixed fixture.
- [x] **Per-image CSV with everything downstream needs.** Beside the A13 JSON: `image_id`, `y_true`, Tier 1 probability, escalation flag, Tier 2 raw (uncalibrated) and calibrated probabilities, final cascade probability, conformal set, MC and TTA variances, deferral flag. With a source record (`docs/reproducibility.md#result-sources`); git-ignored like `tiered_predictions.csv` (NIH image IDs). A unit test covers the columns on a smoke run.
- [x] **Recompute script for Tables 5, 6 and 10 and Figure 3 from that CSV** (CPU only), writing results beside the published ones, not over them.

## On the L4 (one session; follow `docs/agents/colab-l4.md`)

- [ ] Restore with `bash scripts/colab_restore.sh /content/xray /content/drive/MyDrive/tcrp_outputs --no-chexpert` (A13 needs NIH, not CheXpert; saves about 2 hours).
- [ ] **Seed check on the GPU:** run the new A13 evaluator twice on the same 32 images with the same seed; per-image probabilities must be identical. Measure the cost of `torch.backends.cudnn.deterministic = True` against the unseeded smoke time; if it is more than 1.5× slower, stop and ask the user.
- [ ] **Smoke:** `--limit 32` under a throwaway `--run-name` must be GREEN (finite values, all CSV columns). Try `--micro-batch` 1024 and 2048 (L4 VRAM 23 GB, peak was 1.6 GB) and keep the fastest. Run the seed check above at the kept `--micro-batch` and `--batch-size`: the draw order depends on both, and pass the kept value to the runner (`--micro-batch N`).
- [ ] **Preview, then run only A13:** `python -m scripts.run_stage2 --rerun eval_A13 --stop-after eval_A13 --dry-run` must list only `eval_A13`; then launch the same command without `--dry-run`. Then `--rerun ablation_json figures` (adds `provenance_gate`).
- [ ] **Compare before accepting:** the new A13 numbers next to ticket 13's (AUC 0.926, accuracy 0.868, sensitivity 0.850, specificity 0.872, ECE 0.037, escalation 43.9%, T_cal 1.6205, q̂ 0.8964, Table 7 row). If AUC moves by more than 0.005 or escalation by more than 1 point, stop and ask the user. A14, A14b and `benchmark_latency.json` must keep their SHA-256.
- [ ] **While the session is up:** back up the Drive copies of every file the run overwrites (as `backup_pre_ticket13/`); download the new A13 JSON, CSV and sidecar, `ablation.json`, the figures and the manifest; flush Drive (`os.sync()`, `drive.flush_and_unmount()`); `colab stop` and verify 0 active assignments.

## After the L4 (user decisions)

- [ ] **Adopt the seeded run as the A13 result?** It changes the A13 row a third time, now reproducibly. Ask the user; if yes, update Table 4, Table 7, every prose quote (guarded by `test_prose_quotes_the_a13_run_that_table_4_and_table_7_print`), the response letter, and the internal co-author note in ticket 12.
- [ ] **Tables 5, 6, 10 and Figure 3:** present the A13 versions beside the published single-pass ones; the user chooses replace, add as a consistency check, or leave.
- [ ] **Release:** update `v1.0-mdpi-rev1` (move the tag, replace `rerun_manifest.json`, `requirements-lock.txt`, `SHA256SUMS.txt`), then `python -m scripts.release_assets verify`. Ask the user first: it changes a public release.
- [ ] `make lint`, `make test`, `make paper` pass.

The night-run rules of ticket 13 apply unchanged (at most 2 relaunches of the full run, at most 25 compute units, L4 only, no manuscript edits, merges, tags or release changes without the user).

## Comments

- 2026-12-01: CPU half done (no GPU run yet). `scripts/evaluate_tiered.py` now runs A13 through `run_cascade()`. Tier 1 runs in fp32 on whole batches, so AMP cannot flip a borderline routing decision. `routing_decisions()` (shared with `evaluate_ablation.py`) replays the dynamic threshold. Escalated images go through micro-batched AMP MC × TTA (`predict_probs_uncertain_decomposed_at`), which gives raw and temperature-scaled Tier 2 probabilities from the same draws. The temperature load, conformal q̂ and `q_hat_ark_plus.pt` write are unchanged; a missing or diverged Validation-Split temperature now exits non-zero instead of falling back to T = 1.0. The runner passes `--batch-size/--micro-batch/--num-workers/--amp` to `eval_A13`. The per-image CSV columns are `image_id, y_true, tier1_prob, escalated, tier2_prob_raw, tier2_prob_cal, tiered_prob, conformal_set, mc_var, tta_var, deferred`. The old `tier` column is gone; use `escalated`. `scripts/recompute_a13_single_pass.py` writes the A13 versions of Table 5 (cascade block only; the EfficientNet-B4 vs Swin-B block needs Tier 2 on every image and does not depend on the cascade), Table 6, Figure 3 and Table 10 to `outputs/results/a13_single_pass/`, and refuses `outputs/results/`. Tests: `tests/unit/test_a13_batched_cascade.py` (routing, probabilities, deferral and conformal sets match `TieredSystem.route` on a fixed fixture, static and dynamic), `tests/unit/test_evaluate_tiered.py` (CSV columns on a smoke run), `tests/unit/test_recompute_a13_single_pass.py`. Not run end to end: no NIH images on the dev machine, so the first real run is the L4 `--limit 32` smoke. Note for the L4: draws depend on `--batch-size` and `--micro-batch` as well as `--seed`. The default runner micro-batch is 512; pass the kept value with `--micro-batch`.
