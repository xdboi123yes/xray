"""Resumable step runner shared by the Stage 1 (data, training) and Stage 2 (evaluation) pipelines.

Each step is a subprocess with declared inputs and outputs and its own log file. A state file
records finished steps, so a relaunch resumes at the first step that is unfinished or whose outputs
are gone, and reruns everything after it. A started step deletes its outputs first, so a stale
file can never pass for a fresh one.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tcrp.data.splits import PROTOCOL_VERSION
from tcrp.evaluation.provenance import check_result_files


@dataclass(frozen=True)
class Step:
    """One subprocess with the files it consumes and must produce."""

    name: str
    argv: tuple[str, ...]
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = field(default_factory=tuple)
    # Stage 2 smoke behaviour: "run" as-is, "scale" with --limit N (outputs discarded), "skip".
    smoke: str = "skip"
    full_n: int | None = None  # images a full run processes, for runtime extrapolation


@dataclass(frozen=True)
class Stage:
    """Where a pipeline keeps its state and logs, and what it mirrors to Drive at the end."""

    label: str
    state_path: str
    log_dir: str
    sync_dirs: tuple[str, ...] = ()


def build_rerun_plan(plan: list[Step], names: list[str]) -> list[Step]:
    """The named steps plus every later step that consumes their outputs, in plan order."""
    known = {s.name for s in plan}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown steps: {unknown}")
    selected: list[Step] = []
    dirty: set[str] = set()
    for step in plan:
        if step.name in names or dirty.intersection(step.inputs):
            selected.append(step)
            dirty.update(step.outputs)
    return selected


def select_steps(plan: list[Step], rerun: list[str] | None, stop_after: str | None) -> list[Step]:
    """The steps a launch covers: ``rerun`` and its dependents (or the whole plan), cut after ``stop_after``."""
    steps = build_rerun_plan(plan, rerun) if rerun else plan
    if stop_after is None:
        return steps
    names = [s.name for s in steps]
    if stop_after not in names:
        raise ValueError(f"stop-after step {stop_after!r} is not among the selected steps {names}")
    return steps[: names.index(stop_after) + 1]


def forget_completions(state: dict[str, Any], steps: list[Step]) -> None:
    """Drop the completion records of ``steps`` so the runner executes them again."""
    for step in steps:
        state.get("completed", {}).pop(step.name, None)


def pending_steps(plan: list[Step], root: Path, state: dict[str, Any]) -> list[Step]:
    """Steps still to run: from the first without a completion record or outputs, to the end."""
    completed = state.get("completed", {})
    for i, step in enumerate(plan):
        if step.name not in completed or not all((root / p).is_file() for p in step.outputs):
            return plan[i:]
    return []


def load_state(root: Path, state_path: str) -> dict[str, Any]:
    path = root / state_path
    if path.is_file():
        state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return state
    return {"protocol": PROTOCOL_VERSION, "completed": {}}


def save_state(root: Path, state_path: str, state: dict[str, Any]) -> None:
    path = root / state_path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sync_to_drive(root: Path, drive_dir: Path, rel_paths: Iterable[str]) -> None:
    """Copy files (or every file under folders) to the same relative paths under ``drive_dir``."""
    for rel in rel_paths:
        src = root / rel
        files = [p for p in src.rglob("*") if p.is_file()] if src.is_dir() else [src] if src.is_file() else []
        for path in files:
            dst = drive_dir / path.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)


def run(plan: list[Step], root: Path, stage: Stage, drive_dir: Path | None = None) -> int:
    """Execute pending steps in order and stop at the first failure (exit code 1, or 2 if blocked)."""
    tag = f"[{stage.label}]"
    state = load_state(root, stage.state_path)
    state.setdefault("completed", {})
    (root / stage.log_dir).mkdir(parents=True, exist_ok=True)
    for step in pending_steps(plan, root, state):
        missing = [p for p in step.inputs if not (root / p).is_file()]
        if missing:
            print(f"{tag} BLOCKED {step.name}: missing inputs {missing}", flush=True)
            return 2
        state["completed"].pop(step.name, None)
        for out in step.outputs:
            (root / out).unlink(missing_ok=True)
        log_path = root / stage.log_dir / f"{step.name}.log"
        print(f"{tag} START {step.name}: {' '.join(step.argv)}", flush=True)
        t0 = time.time()
        with log_path.open("w") as log:
            rc = subprocess.call(list(step.argv), cwd=root, stdout=log, stderr=subprocess.STDOUT)
        seconds = round(time.time() - t0, 2)
        missing_out = [p for p in step.outputs if not (root / p).is_file()]
        problems = ([f"rc={rc}"] if rc else []) + ([f"missing outputs {missing_out}"] if missing_out else [])
        problems += check_result_files(root / p for p in step.outputs if (root / p).is_file())
        if problems:
            print(f"{tag} FAILED {step.name} ({seconds}s): {'; '.join(problems)}; see {log_path}", flush=True)
            return 1
        state["completed"][step.name] = {"seconds": seconds, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        save_state(root, stage.state_path, state)
        print(f"{tag} DONE {step.name} ({seconds}s)", flush=True)
        if drive_dir is not None:
            sync_to_drive(root, drive_dir, [*step.outputs, stage.state_path, str(log_path.relative_to(root))])
    if drive_dir is not None:
        sync_to_drive(root, drive_dir, stage.sync_dirs)
    print(f"{tag} ALL STEPS COMPLETE", flush=True)
    return 0
