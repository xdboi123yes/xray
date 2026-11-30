"""Release assets for v1.0-mdpi-rev1 (ticket 10).

The GitHub Release must carry exactly the files the provenance manifest pins, byte for byte, and
the manifest must come from the history the release tag points at.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.release_assets import (
    SUMS_NAME,
    install_release,
    released_assets,
    stage_release,
    verify_release,
)

# Pinned files and their SHA-256 digests, taken from `printf '%s' <bytes> | shasum -a 256`.
PINNED = {
    "outputs/models/best_tier1_mobilenet.pth": (b"tier1", "bc8b0da63de43cc0a6c5fa9da70af56386cfc102d5e87b5ac077fb14250828de"),
    "outputs/models/best_tier2_ark_plus.pth": (b"ark", "004b372cb547494db2f62d4b28602329781f2b358e5dbb14a62ad7e5767b3b4a"),
    "outputs/models/A8_NoSynthetic/best_model.pth": (b"ablation", "d5288a34c4e8444fe5c5d30bdf39ef4d15ba149330ae74aff196a8cb6353d9be"),
    "outputs/provenance/requirements-lock.txt": (b"lock", "0c030586945fe504b604ecc2e875c38ede400cd5cd73da9730302162e6b02c6f"),
    "outputs/provenance/split_manifest.json": (b"splits", "6e83555522ef6908d810dcc89278eb84df36e2c4fae58b0c8357720f2be83848"),
    "outputs/results/ablation.json": (b"{}", "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _commit(cwd: Path, message: str) -> str:
    _git(cwd, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", message)
    return _git(cwd, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    """A git checkout holding the pinned release files and a manifest recording its first commit."""
    root = tmp_path / "repo"
    for rel, (data, _) in PINNED.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    _git(root, "init", "-q")
    manifest = {
        "protocol": "patient-disjoint-v1",
        "git_commit": _commit(root, "rerun"),
        "artifacts_sha256": {rel: digest for rel, (_, digest) in PINNED.items()},
    }
    manifest_path = root / "outputs/provenance/rerun_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest_path


def test_staged_release_holds_weights_lockfile_and_manifests_and_verifies(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"

    stage_release(manifest, root, out)

    assert sorted(p.name for p in out.iterdir()) == [
        "A8_NoSynthetic__best_model.pth",
        "SHA256SUMS.txt",
        "best_tier1_mobilenet.pth",
        "best_tier2_ark_plus.pth",
        "requirements-lock.txt",
        "rerun_manifest.json",
        "split_manifest.json",
    ]
    sums = (out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert f"{PINNED['outputs/models/best_tier2_ark_plus.pth'][1]}  best_tier2_ark_plus.pth" in sums
    assert verify_release(manifest, out, release_commit="HEAD", repo=root) == []


def test_an_asset_that_differs_from_the_manifest_is_reported(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)

    (out / "best_tier2_ark_plus.pth").write_bytes(b"retrained")

    errors = verify_release(manifest, out, release_commit="HEAD", repo=root)

    assert any("best_tier2_ark_plus.pth" in e and "outputs/models/best_tier2_ark_plus.pth" in e for e in errors)


def test_a_missing_asset_is_reported(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)

    (out / "A8_NoSynthetic__best_model.pth").unlink()

    assert any("A8_NoSynthetic__best_model.pth" in e for e in verify_release(manifest, out, "HEAD", root))


def test_release_commit_must_descend_from_the_manifest_commit(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)
    _git(root, "checkout", "-q", "--orphan", "unrelated")
    unrelated = _commit(root, "other history")

    errors = verify_release(manifest, out, release_commit=unrelated, repo=root)

    assert any("not an ancestor" in e for e in errors)


def test_release_commit_after_the_rerun_is_accepted(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)
    later = _commit(root, "manuscript edits")

    assert verify_release(manifest, out, release_commit=later, repo=root) == []


def test_published_manifest_and_checksums_must_match_the_checked_ones(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)
    (out / "rerun_manifest.json").write_text("{}", encoding="utf-8")
    sums = out / "SHA256SUMS.txt"
    sums.write_text(sums.read_text(encoding="utf-8").replace("  best_tier1", "  stale_tier1"), encoding="utf-8")

    errors = verify_release(manifest, out, "HEAD", root)

    assert any("rerun_manifest.json" in e for e in errors)
    assert any(SUMS_NAME in e and "best_tier1_mobilenet.pth" in e for e in errors)


def test_staging_refuses_a_folder_that_already_holds_files(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    out.mkdir()
    (out / "old_checkpoint.pth").write_bytes(b"stale")

    with pytest.raises(FileExistsError, match="old_checkpoint.pth"):
        stage_release(manifest, root, out)


def test_install_puts_each_verified_asset_back_at_its_repository_path(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)
    target = tmp_path / "fresh_checkout"

    install_release(manifest, out, target)

    for rel, (data, _) in PINNED.items():
        if rel.startswith(("outputs/models/", "outputs/provenance/")):
            assert (target / rel).read_bytes() == data, rel


def test_install_refuses_a_tampered_asset_and_copies_nothing(tmp_path: Path) -> None:
    root, manifest = _repo(tmp_path)
    out = tmp_path / "release"
    stage_release(manifest, root, out)
    (out / "best_tier2_ark_plus.pth").write_bytes(b"retrained")
    target = tmp_path / "fresh_checkout"

    with pytest.raises(ValueError, match="best_tier2_ark_plus.pth"):
        install_release(manifest, out, target)
    assert not (target / "outputs").exists()


def test_synthetic_generation_records_are_released() -> None:
    manifest = {"artifacts_sha256": {"data/synthetic/fid_log.csv": "0", "data/processed/test.csv": "0"}}
    assert released_assets(manifest) == {"fid_log.csv": "data/synthetic/fid_log.csv"}
