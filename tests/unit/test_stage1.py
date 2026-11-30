"""Stage 1 runner: splits, synthetic batches, the eight checkpoints, routing threshold, summary."""

from __future__ import annotations

import json
from pathlib import Path

from tcrp.config import get_settings

from scripts.run_stage1 import SUMMARY_PATH, build_stage1_plan, write_stage1_summary
from scripts.run_stage2 import STAGE1_CHECKPOINTS, verify_stage1_inputs

SYNTHETIC = "data/synthetic/synthetic_metadata.csv"


def _by_name(plan):
    return {s.name: s for s in plan}


def test_plan_trains_every_configured_run_once() -> None:
    names = [s.name for s in build_stage1_plan(python="python")]
    assert sorted(n for n in names if n.startswith("train_")) == sorted(f"train_{r}" for r in get_settings().runs)


def test_plan_orders_splits_synthetics_training_threshold_and_summary() -> None:
    names = [s.name for s in build_stage1_plan(python="python")]
    assert names[0] == "splits" and names[1] == "synthetic_generation"
    assert names.index("train_tier1") < names.index("routing_threshold")
    assert names[-1] == "stage1_summary"


def test_only_runs_configured_with_synthetics_wait_for_them() -> None:
    plan = _by_name(build_stage1_plan(python="python"))
    for run, spec in get_settings().runs.items():
        assert (SYNTHETIC in plan[f"train_{run}"].inputs) is spec.use_synthetic, run


def test_written_summary_passes_the_stage2_checkpoint_check(tmp_path: Path) -> None:
    settings = get_settings()
    for run, spec in settings.runs.items():
        run_dir = tmp_path / settings.paths.models / spec.run_name
        run_dir.mkdir(parents=True)
        (run_dir / "best_model.pth").write_bytes(run.encode())
        (run_dir / "training_history.json").write_text(json.dumps({"run_name": spec.run_name, "wall_clock_seconds": 10.0}))
        if spec.checkpoint:
            (tmp_path / spec.checkpoint).write_bytes(run.encode())
    threshold = tmp_path / "outputs/models/tier1_mobilenet_threshold.json"
    threshold.write_text(json.dumps({"optimal_threshold": 0.5}))

    write_stage1_summary(tmp_path, settings)

    summary = json.loads((tmp_path / SUMMARY_PATH).read_text())
    assert summary["routing_threshold"] == {"optimal_threshold": 0.5}
    assert summary["total_training_wall_clock_seconds"] == 10.0 * len(settings.runs)
    assert set(STAGE1_CHECKPOINTS) <= set(summary["checkpoint_sha256"])
    assert verify_stage1_inputs(tmp_path, tmp_path / SUMMARY_PATH) == []
