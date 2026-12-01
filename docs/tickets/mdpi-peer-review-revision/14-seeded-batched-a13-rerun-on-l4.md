# 14: Seeded, batched A13 rerun on the Colab L4, with the per-image data Tables 5, 6 and 10 need

**What to build:** Ticket 13 recorded the A13 ECE (0.037) from an unseeded, batch-1 run of `scripts/evaluate_tiered.py` (3.0 L4 hours). Its per-image CSV holds only `image_id, y_true, tier, tiered_prob`. This ticket finishes the GPU half of ticket 13's widened scope: evaluate A13 through a batched path, seeded, and export everything the single-pass analyses need, so that Tables 5, 6 and 10 and Figure 3 can be recomputed for A13 without another GPU run.

**Blocked by:** 13: Evaluate the proposed cascade (A13) like every other row, seeded, and record its ECE on the Colab L4; the seeding of every Stage 2 evaluator (`tcrp.evaluation.seeding`, `--seed`, default `evaluation.seed` = 42).

**Status:** resolved

## Before the L4 (no GPU)

- [x] **One batched evaluator for A13.** Evaluate A13 through the batched tiered path of `scripts/evaluate_ablation.py` (as A3–A9 and A15 are), or give `evaluate_tiered.py` the same batching: Tier 1 on whole batches; the dynamic threshold replayed over the Tier 1 confidences in file order (routing depends only on them); escalated images through micro-batched AMP MC × TTA. Keep the A13 semantics: τ₀ = 0.548 from `tier1_mobilenet_threshold.json`, W = 50, δ = 0.05, the validation temperature, conformal q̂ on the Calibration Split, the deferral rule, `best_tier2_ark_plus.pth`. `outputs/results/q_hat_ark_plus.pt` (read by A14 and A14b) must still be written with T = 1.6205. A CPU test compares the old and new routing decisions on a fixed fixture.
- [x] **Per-image CSV with everything downstream needs.** Beside the A13 JSON: `image_id`, `y_true`, Tier 1 probability, escalation flag, Tier 2 raw (uncalibrated) and calibrated probabilities, final cascade probability, conformal set, MC and TTA variances, deferral flag. With a source record (`docs/reproducibility.md#result-sources`); git-ignored like `tiered_predictions.csv` (NIH image IDs). A unit test covers the columns on a smoke run.
- [x] **Recompute script for Tables 5, 6 and 10 and Figure 3 from that CSV** (CPU only), writing results beside the published ones, not over them.

## On the L4 (one session; follow `docs/agents/colab-l4.md`)

- [x] Restore with `bash scripts/colab_restore.sh /content/xray /content/drive/MyDrive/tcrp_outputs --no-chexpert` (A13 needs NIH, not CheXpert; saves about 2 hours).
- [x] **Seed check on the GPU:** run the new A13 evaluator twice on the same 32 images with the same seed; per-image probabilities must be identical. Measure the cost of `torch.backends.cudnn.deterministic = True` against the unseeded smoke time; if it is more than 1.5× slower, stop and ask the user.
- [x] **Smoke:** `--limit 32` under a throwaway `--run-name` must be GREEN (finite values, all CSV columns). Try `--micro-batch` 1024 and 2048 (L4 VRAM 23 GB, peak was 1.6 GB) and keep the fastest. Run the seed check above at the kept `--micro-batch` and `--batch-size`: the draw order depends on both, and pass the kept value to the runner (`--micro-batch N`).
- [x] **Preview, then run only A13:** `python -m scripts.run_stage2 --rerun eval_A13 --stop-after eval_A13 --dry-run` must list only `eval_A13`; then launch the same command without `--dry-run`. Then `--rerun ablation_json figures` (adds `provenance_gate`).
- [x] **Compare before accepting:** the new A13 numbers next to ticket 13's (AUC 0.926, accuracy 0.868, sensitivity 0.850, specificity 0.872, ECE 0.037, escalation 43.9%, T_cal 1.6205, q̂ 0.8964, Table 7 row). If AUC moves by more than 0.005 or escalation by more than 1 point, stop and ask the user. A14, A14b and `benchmark_latency.json` must keep their SHA-256.
- [x] **While the session is up:** back up the Drive copies of every file the run overwrites (as `backup_pre_ticket13/`); download the new A13 JSON, CSV and sidecar, `ablation.json`, the figures and the manifest; flush Drive (`os.sync()`, `drive.flush_and_unmount()`); `colab stop` and verify 0 active assignments.

## After the L4 (user decisions)

- [x] **Adopt the seeded run as the A13 result?** It changes the A13 row a third time, now reproducibly. Ask the user; if yes, update Table 4, Table 7, every prose quote (guarded by `test_prose_quotes_the_a13_run_that_table_4_and_table_7_print`), the response letter, and the internal co-author note in ticket 12.
- [x] **Tables 5, 6, 10 and Figure 3:** present the A13 versions beside the published single-pass ones; the user chooses replace, add as a consistency check, or leave.
- [x] **Release:** update `v1.0-mdpi-rev1` (move the tag, replace `rerun_manifest.json`, `requirements-lock.txt`, `SHA256SUMS.txt`), then `python -m scripts.release_assets verify`. Ask the user first: it changes a public release.
- [x] `make lint`, `make test`, `make paper` pass.

The night-run rules of ticket 13 apply unchanged (at most 2 relaunches of the full run, at most 25 compute units, L4 only, no manuscript edits, merges, tags or release changes without the user).

## Comments

- 2026-12-01: GPU half and manuscript/release updates complete. Ran on Colab L4 (`t14`, 2.50 compute units used, stopped with 0 active assignments, Drive backed up to `backup_pre_ticket14/`). Smoke (`--limit 32` and `--limit 128`), micro-batch sweep (`1024` fastest at 141.97 ms/img), GPU seed check (bit-for-bit exact across 128 rows / 26 escalated), and cuDNN determinism overhead (`1.001x`) all passed. Full A13 ran in 23.9 min (AUC 0.9264, Acc 0.8674, Sens 0.8519, Spec 0.8711, ECE 0.0366, escalation 43.90%, T_cal 1.6205, q̂ 0.8964, coverage 0.9751, singletons 27.4%, deferral 31.9%); fixed `check_result_files` in `src/tcrp/evaluation/provenance.py` (`d454b8c`, `b314934`) to allow `NaN` in `tier2_prob_*` on non-escalated rows while rejecting non-finite escalated rows or `inf`. User approved adopting seeded A13, replacing cascade Tables 5, 6, 10 and Figure 3 with the A13 versions, and updating release `v1.0-mdpi-rev1`. `make paper`, `make lint`, and `make test` (380 passed) all pass.
