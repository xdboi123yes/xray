# 10: Finalize public reproducibility README, merge to default branch, and publish v1.0-mdpi-rev1 GitHub Release

**What to build:** Rewrite the public repository overview into a paper-first reproducibility guide (system summary, dataset preparation instructions, exact table/figure reproduction commands, L4 hardware/timing summary, weight download/verification instructions, and citation BibTeX), verify SHA-256 and git-commit parity between the provenance manifest and release assets, merge the peer-review branch into the default branch, create the v1.0-mdpi-rev1 GitHub Release attaching trained Track B model weights, frozen library versions, and SHA-256 checksums, and confirm public download links match the manuscript's Data Availability Statement.

**Blocked by:** 07: Execute Track B calibration, full ablation/revision analyses, CheXpert, and L4 latency benchmarks; 09: Update MDPI Track B manuscript (clean & highlighted), figures, and point-by-point response letter; 11: Re-run A14/A14b with the validation temperature and refresh the Track B manuscript

**Status:** claimed

- [ ] Repository overview is rewritten cleanly for MDPI reviewers and researchers with zero stale web-app, Docker, or legacy runner instructions.
- [ ] Peer-review branch merges cleanly into the default branch with green CI checks (tests, lint, type checks).
- [ ] GitHub Release v1.0-mdpi-rev1 is tagged on the merged default branch commit and hosts trained Track B model checkpoints, frozen dependency lockfile, provenance manifest, and SHA-256 checksums.
- [ ] Public repository URL, release tag, and asset download instructions match the manuscript's Data Availability Statement exactly and verify cleanly.

## Comments

- 2026-11-30: README rewritten as the paper-first reproducibility guide (system, splits, dataset preparation, per-table/figure commands, L4 timing, weight download and verification, BibTeX); `tests/unit/test_public_readme.py` ties its URL and tag to the Track B `\dataavailability` statement and its asset list to the manifest. `scripts/release_assets.py` stages the 12 pinned assets plus `rerun_manifest.json` and `SHA256SUMS.txt`, and `verify` checks every digest against the manifest and that manifest commit `4ec755c` is an ancestor of the release commit. Remaining: copy the eight checkpoints from Drive `xray_outputs_track_b/outputs/models/`, stage and verify, merge PR #8, tag and publish `v1.0-mdpi-rev1`.
- 2026-11-30: Repository consolidated before the release. Track A removed, and the rerun manuscript moved to `paper/`. One `requirements.txt` and one `config.yaml` (with `runs:`). Stage 1 is now `scripts/run_stage1.py`, and `notebooks/reproduce_on_colab.ipynb` replaces the old notebook. The Transformer Tier 2 is reported as Swin-B (ImageNet), per ADR 0003. The release set now also carries `data/synthetic/{fid_log.csv,synthetic_metadata.csv,generation_complete.json}`, which Stage 2 needs. Copy them from Drive `xray_outputs_track_b/data/synthetic/` before staging. Weights are verified locally in `outputs/models/`.
