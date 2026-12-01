# Reproducibility

The pipeline has two stages, each a resumable list of subprocess steps (`scripts/pipeline.py`):
a relaunch skips finished steps whose outputs still exist, a started step deletes its outputs
first, and `--rerun <step>` refreshes one step plus everything built from it.

| Stage | Command | Produces |
|---|---|---|
| Splits | `make splits` (`scripts/preprocess.py --metadata-only`) | `data/processed/{train,val,calibration,test}.csv`, byte-identical to the manifest |
| Stage 1 | `make stage1` (`scripts/run_stage1.py`) | synthetic batches, the eight checkpoints of `config.yaml` `runs:`, the Tier 1 routing threshold, `stage1_training_summary.json` |
| Weights instead of Stage 1 | `make weights` (`scripts/release_assets.py fetch`) | the released checkpoints and synthetic records, verified against `rerun_manifest.json` |
| Stage 2 | `make stage2` (`scripts/run_stage2.py`) | calibration, A1-A15, CheXpert, predictions, statistics, figures, latency, and a fresh `rerun_manifest.json` |

`notebooks/reproduce_on_colab.ipynb` runs the same commands on one Colab GPU and mirrors every
finished step to Google Drive. Stage 2 first checks every checkpoint it reads against the digests
in `stage1_training_summary.json`, so it never evaluates a model it cannot trace.
`python -m scripts.run_stage2 --smoke 32` rehearses calibration and every evaluation on 32 images
and prints the extrapolated full-run hours before you commit a GPU to it.

## Continuous integration

`.github/workflows/ci.yml` runs two jobs on every push and pull request:

- **research-ci**: ruff, mypy, `import-linter`, the English-only comment check, the test suite
  with a 72% coverage floor, and a print-leak guard on `src/tcrp/`.
- **manuscript-build**: installs `paper/texlive-packages.txt` on TinyTeX and builds the manuscript
  with a citation and cross-reference check (`tests/unit/test_bibliography.py`).

`make lint` and `make test` run the same checks locally. CI pins `ruff==0.4.5` through
`requirements.txt`, so a local ruff of the same version agrees with CI.

## Seeded Stage 2 inference

MC Dropout masks and TTA views are random draws. Until December 2026 the Stage 2 evaluators drew
them unseeded, so rerunning A13 moved its sensitivity by 0.005 and the Table 7 conformal
statistics in their last decimal while escalation, T_cal and q̂ stayed identical. Every result in
`outputs/` and `paper/` comes from those unseeded runs and stays pinned as is.

From this point on, `scripts/evaluate_tiered.py` (A13), `scripts/evaluate_chexpert.py` (A14,
A14b) and `scripts/evaluate_ablation.py` (A1–A12, A15) are seeded by
`tcrp.evaluation.seeding.seed_everything`, which seeds python `random`, numpy and torch (CPU and
CUDA) and pins cuDNN to deterministic kernels:

- The seed is `evaluation.seed` in `config.yaml` (42); `--seed N` overrides it for one run.
- `evaluate_tiered.py` and `evaluate_chexpert.py` seed once at startup. Tier 1 is deterministic
  and images keep their CSV order (`evaluate_tiered.py` batches them, `evaluate_chexpert.py` goes
  one at a time), so the sequence of Tier 2 draws, and with it every probability, repeats run to
  run on the same batch and micro-batch sizes (both change the order of the MC Dropout and TTA
  draws, so the seed check must use the sizes of the run it vouches for).
- `evaluate_ablation.py` reseeds at the start of every row, so a row's result does not depend on
  which rows ran or were skipped before it under `--all`.
- Each result's `source` record carries `"seed"`. A rerun repeats bit for bit on the same GPU and
  software stack; another GPU type or library version may still differ in the last digits.

## Result sources

Scripts write a `source` record with every result: a `"source"` key inside JSON results, or a `<name>.source.json` sidecar beside CSV tables and figures. The record names the script, its inputs (with each input's own source record), the routing, the passes, and whether probabilities are raw or temperature-scaled. The Stage 2 artifacts in `outputs/results/` predate these records and are SHA-256-pinned by `outputs/provenance/rerun_manifest.json`, so their sources are recorded here instead of being written into the files:

| Result | Produced from | Routing | Passes | Probabilities |
|---|---|---|---|---|
| `A1`–`A12`, `A15` JSON (`scripts/evaluate_ablation.py`) | `data/processed/test.csv`, row checkpoint | A3: static; A4–A9, A15: dynamic; τ₀ = 0.548 (Tier-1 validation Youden, `outputs/models/tier1_mobilenet_threshold.json`), W = 50, δ = 0.05 | per row: MC 20 and/or TTA 10 on escalated cases | Tier 1 raw; Tier 2 temperature-scaled only when the row uses conformal prediction (A7, A15) |
| `A13` JSON (`scripts/evaluate_tiered.py`) | test split; Ark+ checkpoint | dynamic, as above | MC 20 × TTA 10 | Tier 2 temperature-scaled, T = 1.621 |
| `A13_Tiered_ArkPlus_predictions.csv` (`scripts/evaluate_tiered.py`; Drive and SHA-256 manifest only, not in git: it carries NIH image IDs) | as `A13` JSON | as `A13` JSON | MC 20 × TTA 10 | `tiered_prob`: Tier 1 raw on kept cases, Tier 2 temperature-scaled on escalated ones; the A13 JSON (rerun for ticket 13) carries its own `source` and `metrics.ece` |
| `A13_Tiered_ArkPlus_predictions.csv` after ticket 14 (batched `scripts/evaluate_tiered.py`: Tier 1 fp32 on whole batches, the dynamic threshold replayed over the Tier 1 confidences in file order, escalated images through micro-batched AMP MC × TTA) | as `A13` JSON | as `A13` JSON | MC 20 × TTA 10 | per image: `tier1_prob` (raw), `escalated`, `tier2_prob_raw` (T = 1) and `tier2_prob_cal` (T = 1.621) from the same MC × TTA draws, `tiered_prob`, `conformal_set` (class names joined by a pipe), `mc_var` and `tta_var` (Law-of-Total-Variance split), `deferred` (variance > 0.1 or a two-class set); Tier 2 columns are empty on kept cases |
| `a13_single_pass/` (`scripts/recompute_a13_single_pass.py`, CPU; `A13_analysis_inputs.csv` stays out of git: it carries NIH image IDs) | `A13_Tiered_ArkPlus_predictions.csv` | as `A13` JSON | MC 20 × TTA 10 | A13 versions of Table 5 (cascade block: Tier 1 vs A13), Table 6 and Figure 3 (before: Tier 2 raw on escalated cases; after: `tiered_prob`; Tier 1 raw in both), Table 10 (thresholds on `tiered_prob`); the published versions above stay as they are |
| `A14`, `A14b` JSON (`scripts/evaluate_chexpert.py`) | CheXpert cohorts; Ark+ checkpoint, q̂ from `q_hat_ark_plus.pt` | dynamic, as above | MC 20 × TTA 10 | Tier 2 temperature-scaled, T = 1.621 (the A13 temperature, read from `q_hat_ark_plus.pt`); rerun at `4ec755c` |
| `tiered_predictions*.csv`, `val_predictions*.csv` (`scripts/export_predictions.py`) | test / val split | static τ = 0.75 (15.7% escalation on test) | Tier 2 single pass | `tiered_prob`, `prob_uncal` raw; `prob_cal` temperature-scaled, T = 1.800 (Ark+) |
| `statistical_comparison.csv` | Tier-2 block: `tiered_predictions.csv` + `tiered_predictions_efficientnet.csv`; Cascade block (Tier 1 vs A13): `A13_Tiered_ArkPlus_predictions.csv` via `scripts/recompute_a13_single_pass.py` | Tier-2 block: all images; Cascade block: A13 dynamic (43.9%) | Tier-2 block: single pass; Cascade block: MC 20 × TTA 10 | Tier-2 block: raw `tier2_prob`; Cascade block: `tier1_prob` vs A13 `tiered_prob` |
| `calibration_summary.json`, `reliability_diagram_15bin.png` | `A13_Tiered_ArkPlus_predictions.csv` via `scripts/recompute_a13_single_pass.py` | A13 dynamic (43.9%) | MC 20 × TTA 10 | before: Tier 1 raw + Tier 2 `tier2_prob_raw`; after: A13 `tiered_prob` (Tier 2 scaled at T = 1.621) |
| `clinical_threshold_sweep.csv` | `A13_Tiered_ArkPlus_predictions.csv` via `scripts/recompute_a13_single_pass.py` | A13 dynamic (43.9%) | MC 20 × TTA 10 | thresholds apply to A13 `tiered_prob` |
| `routing_grid_val.csv` | `val_predictions.csv` (Ark+) | simulated per grid cell | single pass | raw |
| `order_sensitivity.json` | `tiered_predictions.csv` | simulated dynamic, τ₀ = 0.75 | single pass | raw; `expected_single_pass_ms` uses pre-rerun latencies (5.4 / 17.2 ms), not the L4 benchmark |
| `conformal_calibration_summary.json` | `val.csv` → `calibration.csv`; EfficientNet-B4 | n/a | MC 20 × TTA 10 | T = 1.576 fitted on val, q̂ on calibration |
| Expected per-image cost, Section 5.7 (derived, checked by `tests/unit/test_manuscript.py`) | `benchmark_latency.json` × A13 `percent_tier2` (43.897%) | Tier 1 on every image + escalation rate × Tier 2 | single pass, or MC 20 × TTA 10 (200 passes) | n/a |
| `selective_comparison.json` (`scripts/selective_comparison.py`), Section 5.2 "Where escalation helps" | `tiered_predictions.csv` | static τ = 0.75 (15.7% escalation on test) | Tier 2 single pass | raw (`tier1_prob`, `tier2_prob`, `tiered_prob`); decisions at 0.50 |
