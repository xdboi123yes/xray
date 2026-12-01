"""Tests for the Stage 2 runner: step plan, resume, and Stage 1 input verification."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts.pipeline import Step, build_rerun_plan, forget_completions, pending_steps
from scripts.run_stage2 import (
    STAGE1_CHECKPOINTS,
    STAGE1_INPUTS,
    build_stage2_plan,
    verify_stage1_inputs,
)


def _names(plan):
    return [s.name for s in plan]


def test_plan_calibrates_temperature_before_conformal_before_any_evaluation():
    names = _names(build_stage2_plan(python="python"))
    t, c = names.index("calibrate_temperature"), names.index("calibrate_conformal")
    evals = [i for i, n in enumerate(names) if n.startswith("eval_")]
    assert t < c < min(evals)


def test_plan_covers_every_ticket_07_deliverable():
    names = set(_names(build_stage2_plan(python="python")))
    expected_evals = {
        f"eval_{a}"
        for a in ("A1", "A2", "A3", "A4", "A5", "A5b", "A6", "A7", "A8", "A9", "A10",
                  "A11", "A12", "A13", "A14", "A14b", "A15")
    }
    assert expected_evals <= names
    assert {
        "prepare_chexpert",
        "predictions_arkplus",
        "predictions_efficientnet",
        "ablation_json",
        "statistical_tests",
        "compare_models",
        "revision_experiments",
        "figures",
        "benchmark_latency",
        "provenance_gate",
    } <= names
    assert _names(build_stage2_plan(python="python"))[-1] == "provenance_gate"


def test_every_step_input_is_a_stage1_input_or_an_earlier_step_output():
    produced: set[str] = set(STAGE1_INPUTS)
    for step in build_stage2_plan(python="python"):
        missing = [p for p in step.inputs if p not in produced]
        assert not missing, f"{step.name} consumes {missing} before any step produces them"
        produced.update(step.outputs)


def test_bootstrap_and_mc_tta_knobs_reach_the_commands():
    plan = {s.name: s for s in build_stage2_plan(python="py", n_boot=2000, mc_passes=20, tta_passes=10)}
    stats = plan["statistical_tests"].argv
    assert stats[stats.index("--n-iterations") + 1] == "2000"
    a6 = plan["eval_A6"].argv
    assert a6[a6.index("--mc-passes") + 1] == "20"
    assert a6[a6.index("--tta-passes") + 1] == "10"
    assert plan["revision_experiments"].argv[-2:] == ("--n-permutations", "10")


def test_pending_steps_resumes_after_completed_steps(tmp_path: Path):
    plan = build_stage2_plan(python="python")
    first = plan[0]
    for out in first.outputs:
        (tmp_path / out).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / out).write_text("x")
    state = {"completed": {first.name: {"seconds": 1.0}}}
    remaining = pending_steps(plan, root=tmp_path, state=state)
    assert remaining[0].name == plan[1].name
    assert first.name not in _names(remaining)


def test_pending_steps_reruns_a_completed_step_whose_outputs_vanished(tmp_path: Path):
    plan = build_stage2_plan(python="python")
    state = {"completed": {plan[0].name: {"seconds": 1.0}}}
    assert pending_steps(plan, root=tmp_path, state=state)[0].name == plan[0].name


def test_pending_steps_never_trusts_outputs_without_a_completion_record(tmp_path: Path):
    plan = build_stage2_plan(python="python")
    for out in plan[0].outputs:
        (tmp_path / out).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / out).write_text("stale")
    assert pending_steps(plan, root=tmp_path, state={})[0].name == plan[0].name


def _write(root: Path, rel: str, data: bytes) -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _stage1_summary(root: Path, extra: dict[str, str] | None = None) -> Path:
    """Write every checkpoint Stage 2 reads and a summary pinning their digests."""
    digests = {rel: _write(root, rel, rel.encode()) for rel in STAGE1_CHECKPOINTS}
    summary = root / "stage1.json"
    summary.write_text(json.dumps({"protocol": "patient-disjoint-v1", "checkpoint_sha256": {**digests, **(extra or {})}}))
    return summary


def test_verify_stage1_inputs_accepts_matching_hashes(tmp_path: Path):
    assert verify_stage1_inputs(tmp_path, _stage1_summary(tmp_path)) == []


def test_verify_stage1_inputs_ignores_run_folder_copies_stage2_never_reads(tmp_path: Path):
    # The release ships best_tier1_mobilenet.pth, not its Tier1_MobileNetV2_Colab/best_model.pth twin.
    summary = _stage1_summary(tmp_path, {"outputs/models/Tier1_MobileNetV2_Colab/best_model.pth": "0" * 64})
    assert verify_stage1_inputs(tmp_path, summary) == []


def test_verify_stage1_inputs_reports_tampered_missing_and_unpinned_checkpoints(tmp_path: Path):
    tampered, missing, unpinned = STAGE1_CHECKPOINTS[:3]
    summary = _stage1_summary(tmp_path)
    (tmp_path / tampered).write_bytes(b"retrained")
    (tmp_path / missing).unlink()
    payload = json.loads(summary.read_text())
    del payload["checkpoint_sha256"][unpinned]
    summary.write_text(json.dumps(payload))

    errors = verify_stage1_inputs(tmp_path, summary)

    assert any(tampered in e and "mismatch" in e for e in errors)
    assert any(missing in e and "missing" in e for e in errors)
    assert any(unpinned in e and "no digest" in e for e in errors)


def test_verify_stage1_inputs_rejects_wrong_protocol(tmp_path: Path):
    summary = tmp_path / "stage1.json"
    summary.write_text(json.dumps({"protocol": "image-level-v0", "checkpoint_sha256": {}}))
    errors = verify_stage1_inputs(tmp_path, summary)
    assert errors and "protocol" in errors[0].lower()


@pytest.mark.parametrize("missing", ["data/processed/calibration.csv", "outputs/provenance/split_manifest.json"])
def test_stage1_inputs_include_splits_and_manifest(missing: str):
    assert missing in STAGE1_INPUTS


def test_benchmark_uses_the_measured_a13_escalation_rate():
    plan = build_stage2_plan(python="python")
    names = _names(plan)
    bench = plan[names.index("benchmark_latency")]
    a13_json = "outputs/results/A13_Tiered_ArkPlus.json"
    assert a13_json in bench.inputs
    assert bench.argv[bench.argv.index("--escalation-from") + 1] == a13_json
    assert names.index("eval_A13") < names.index("benchmark_latency")


def test_benchmark_reads_escalation_rate_from_result_json(tmp_path):
    from scripts.benchmark_latency import escalation_rate_from

    result = tmp_path / "A13.json"
    result.write_text(json.dumps({"percent_tier2": 43.9}))
    assert escalation_rate_from(result) == pytest.approx(0.439)


def test_smoke_plan_limits_every_evaluation_and_skips_derived_steps():
    from scripts.run_stage2 import build_smoke_plan

    smoke = {s.name: s for s in build_smoke_plan(build_stage2_plan(python="python"), n_images=32)}
    for name in ("eval_A1", "eval_A9", "eval_A13", "eval_A14b", "predictions_arkplus"):
        assert smoke[name].argv[-2:] == ("--limit", "32"), name
    for full in ("calibrate_temperature", "eval_A14"):
        assert "--limit" not in smoke[full].argv, full
    assert "prepare_chexpert" in smoke
    for derived in ("ablation_json", "statistical_tests", "benchmark_latency", "provenance_gate"):
        assert derived not in smoke


def _py_step(name: str, out: str, payload: str, full_n: int | None = 100):

    code = f"import pathlib; p=pathlib.Path({out!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text({payload!r})"
    return Step(name, (sys.executable, "-c", code), outputs=(out,), smoke="scale", full_n=full_n)


def test_smoke_run_estimates_full_runtime_flags_nan_and_removes_smoke_outputs(tmp_path: Path):
    from scripts.run_stage2 import run_smoke

    plan = [
        _py_step("eval_ok", "outputs/results/ok.json", '{"auc": 0.9}'),
        _py_step("eval_nan", "outputs/results/nan.json", '{"auc": NaN}'),
    ]
    report = run_smoke(plan, root=tmp_path, n_images=10)
    by_name = {r["step"]: r for r in report["steps"]}
    assert by_name["eval_ok"]["status"] == "ok"
    assert by_name["eval_ok"]["estimated_full_seconds"] == pytest.approx(by_name["eval_ok"]["seconds"] * 10, rel=1e-6)
    assert by_name["eval_nan"]["status"] == "failed"
    assert "non-finite" in by_name["eval_nan"]["detail"]
    assert report["green"] is False
    assert not (tmp_path / "outputs/results/ok.json").exists()


def test_smoke_refuses_to_run_over_a_real_stage2_run(tmp_path: Path):
    from scripts.run_stage2 import STATE_PATH, run_smoke

    (tmp_path / STATE_PATH).parent.mkdir(parents=True)
    (tmp_path / STATE_PATH).write_text(json.dumps({"completed": {"calibrate_temperature": {}}}))
    with pytest.raises(SystemExit, match="real Stage 2"):
        run_smoke([], root=tmp_path, n_images=10)


def _complete_everything(plan, root: Path) -> dict:
    for step in plan:
        for out in step.outputs:
            (root / out).parent.mkdir(parents=True, exist_ok=True)
            (root / out).write_text("x")
    return {"completed": {step.name: {"seconds": 1.0} for step in plan}}


def test_chexpert_rerun_plan_reruns_a14_a14b_and_everything_built_from_them():
    plan = build_stage2_plan(python="python")

    rerun = build_rerun_plan(plan, ["eval_A14", "eval_A14b"])

    assert _names(rerun) == [
        "eval_A14",
        "eval_A14b",
        "ablation_json",
        "figures",
        "provenance_gate",
    ]


def test_rerun_plan_rejects_an_unknown_step():
    with pytest.raises(ValueError, match="eval_A99"):
        build_rerun_plan(build_stage2_plan(python="python"), ["eval_A99"])


def test_forgetting_rerun_steps_keeps_every_other_completed_step(tmp_path: Path):
    plan = build_stage2_plan(python="python")
    state = _complete_everything(plan, tmp_path)
    rerun = build_rerun_plan(plan, ["eval_A14", "eval_A14b"])

    forget_completions(state, rerun)

    assert pending_steps(rerun, root=tmp_path, state=state) == rerun
    assert pending_steps(plan, root=tmp_path, state=state)[0].name == "eval_A14"
    assert "eval_A13" in state["completed"] and "benchmark_latency" in state["completed"]


def test_stop_after_ends_a_rerun_at_the_named_step_so_its_dependents_stay_pinned():
    from scripts.pipeline import select_steps

    plan = build_stage2_plan(python="python")

    assert "eval_A14" in _names(select_steps(plan, rerun=["eval_A13"], stop_after=None))
    assert _names(select_steps(plan, rerun=["eval_A13"], stop_after="eval_A13")) == ["eval_A13"]


def test_stop_after_rejects_a_step_outside_the_selection():
    from scripts.pipeline import select_steps

    plan = build_stage2_plan(python="python")
    with pytest.raises(ValueError, match="eval_A1"):
        select_steps(plan, rerun=["eval_A13"], stop_after="eval_A1")


def test_rerunning_figures_also_reruns_the_provenance_gate():
    from scripts.pipeline import select_steps

    plan = build_stage2_plan(python="python")
    assert _names(select_steps(plan, rerun=["figures"], stop_after=None)) == ["figures", "provenance_gate"]


def test_dry_run_lists_the_rerun_and_leaves_the_state_untouched(tmp_path, monkeypatch, capsys):
    from scripts import run_stage2

    state = tmp_path / run_stage2.STATE_PATH
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"protocol": "x", "completed": {"eval_A14": {"seconds": 1.0}}}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_stage2", "--dry-run", "--rerun", "eval_A13"])

    with pytest.raises(SystemExit) as exit_info:
        run_stage2.main()

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "eval_A13" in out and "eval_A14" in out and "provenance_gate" in out
    assert json.loads(state.read_text())["completed"] == {"eval_A14": {"seconds": 1.0}}


def test_smoke_refuses_a_step_selection(tmp_path, monkeypatch):
    from scripts import run_stage2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_stage2", "--smoke", "8", "--stop-after", "eval_A13"])

    with pytest.raises(SystemExit, match="--smoke rehearses the whole plan"):
        run_stage2.main()


def test_a13_step_declares_its_per_image_probabilities_and_their_source():
    plan = build_stage2_plan(python="python")
    a13 = plan[_names(plan).index("eval_A13")]
    assert "outputs/results/A13_Tiered_ArkPlus_predictions.csv" in a13.outputs
    assert "outputs/results/A13_Tiered_ArkPlus_predictions.csv.source.json" in a13.outputs


def test_a13_step_runs_the_batched_evaluator_with_the_plan_knobs():
    plan = build_stage2_plan(python="python", micro_batch=2048, batch_size=32, num_workers=4)
    argv = plan[_names(plan).index("eval_A13")].argv
    assert argv[argv.index("--micro-batch") + 1] == "2048"
    assert argv[argv.index("--batch-size") + 1] == "32"
    assert argv[argv.index("--num-workers") + 1] == "4"
    assert "--amp" in argv
