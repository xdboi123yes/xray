"""Stage and verify the GitHub Release assets for the MDPI revision (tag ``v1.0-mdpi-rev1``).

The release carries the trained Track B weights, the frozen library versions and the provenance
manifests, each byte-identical to the digest ``outputs/provenance/rerun_manifest.json`` pins, plus a
``SHA256SUMS.txt`` that ``shasum -a 256 -c`` checks. Assets are flat: a checkpoint at
``outputs/models/<run>/best_model.pth`` is published as ``<run>__best_model.pth``.

    python -m scripts.release_assets stage --out dist/release
    python -m scripts.release_assets verify --assets dist/release --commit main
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from tcrp.evaluation.provenance import compute_file_sha256

MANIFEST = Path("outputs/provenance/rerun_manifest.json")
SUMS_NAME = "SHA256SUMS.txt"
_RELEASED_PREFIXES = ("outputs/models/", "outputs/provenance/")


def released_assets(manifest: dict[str, Any]) -> dict[str, str]:
    """Map each released asset name to the repository path the manifest pins."""
    assets: dict[str, str] = {}
    for rel in sorted(manifest["artifacts_sha256"]):
        prefix = next((p for p in _RELEASED_PREFIXES if rel.startswith(p)), None)
        if prefix is not None:
            assets[rel[len(prefix):].replace("/", "__")] = rel
    return assets


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def stage_release(manifest_path: Path, root: Path, out_dir: Path) -> None:
    """Copy every pinned checkpoint and provenance file from ``root`` into a new or empty ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    leftovers = sorted(p.name for p in out_dir.iterdir())
    if leftovers:
        raise FileExistsError(f"{out_dir} already holds {leftovers}; stage into an empty folder")
    names = released_assets(load_manifest(manifest_path))
    for name, rel in names.items():
        shutil.copyfile(root / rel, out_dir / name)
    shutil.copyfile(manifest_path, out_dir / manifest_path.name)
    lines = [f"{compute_file_sha256(out_dir / n)}  {n}" for n in sorted([*names, manifest_path.name])]
    (out_dir / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_release(manifest_path: Path, asset_dir: Path, release_commit: str, repo: Path) -> list[str]:
    """Return every mismatch between the staged assets, the manifest and the release commit."""
    manifest = load_manifest(manifest_path)
    pinned = manifest["artifacts_sha256"]
    errors: list[str] = []
    for name, rel in released_assets(manifest).items():
        asset = asset_dir / name
        if not asset.is_file():
            errors.append(f"{name} is missing (pinned as {rel})")
        elif (digest := compute_file_sha256(asset)) != pinned[rel]:
            errors.append(f"{name} has SHA-256 {digest}; the manifest pins {rel} as {pinned[rel]}")
    published = asset_dir / manifest_path.name
    if not published.is_file() or published.read_bytes() != manifest_path.read_bytes():
        errors.append(f"{published.name} in the release differs from {manifest_path}")
    errors += _checksum_errors(asset_dir)
    errors += _ancestry_errors(manifest["git_commit"], release_commit, repo)
    return errors


def _checksum_errors(asset_dir: Path) -> list[str]:
    sums = asset_dir / SUMS_NAME
    listed = set(sums.read_text(encoding="utf-8").splitlines()) if sums.is_file() else set()
    actual = {f"{compute_file_sha256(p)}  {p.name}" for p in asset_dir.iterdir() if p.name != SUMS_NAME}
    return [f"{SUMS_NAME} lacks the line '{line}'" for line in sorted(actual - listed)] + [
        f"{SUMS_NAME} lists '{line}', which no asset matches" for line in sorted(listed - actual)
    ]


def _ancestry_errors(run_commit: str, release_commit: str, repo: Path) -> list[str]:
    check = subprocess.run(
        ["git", "merge-base", "--is-ancestor", run_commit, release_commit], cwd=repo, capture_output=True, text=True
    )
    if check.returncode == 0:
        return []
    if check.returncode == 1:
        return [f"manifest commit {run_commit} is not an ancestor of release commit {release_commit}"]
    return [f"cannot compare manifest commit {run_commit} with {release_commit}: {check.stderr.strip()}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage", help="copy pinned assets into a flat release folder")
    stage.add_argument("--out", type=Path, required=True)
    verify = sub.add_parser("verify", help="check staged assets against the manifest and commit")
    verify.add_argument("--assets", type=Path, required=True)
    verify.add_argument("--commit", default="HEAD", help="commit the release tag points at")
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "stage":
        stage_release(root / MANIFEST, root, args.out)
        print(f"[release] staged {len(list(args.out.iterdir()))} files in {args.out}")
        return
    errors = verify_release(root / MANIFEST, args.assets, args.commit, root)
    if errors:
        sys.exit("[release] VERIFICATION FAILED:\n  " + "\n  ".join(errors))
    print(f"[release] {args.assets} matches {MANIFEST} and descends from its commit")


if __name__ == "__main__":
    main()
