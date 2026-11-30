"""The public README is the reproducibility guide the manuscript points to (ticket 10).

It must name the repository and release tag exactly as the Track B Data Availability Statement
does, list every release asset the provenance manifest pins, and carry no instructions for the
retired web app, Docker stack, or Track A runners.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.release_assets import MANIFEST, SUMS_NAME, load_manifest, released_assets

REPO_ROOT = Path(__file__).resolve().parents[2]
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
MANUSCRIPT = REPO_ROOT / "paper" / "mdpi" / "track_b_rerun" / "manuscript_clean.tex"


def _data_availability() -> str:
    tex = MANUSCRIPT.read_text(encoding="utf-8")
    match = re.search(r"\\dataavailability\{(.*?)\}\n", tex, re.S)
    assert match, "Track B manuscript has no \\dataavailability statement"
    return match.group(1)


def test_repository_url_and_release_tag_match_the_data_availability_statement() -> None:
    statement = _data_availability()
    url = re.search(r"\\url\{([^}]+)\}", statement)
    tag = re.search(r"release tag \\texttt\{([^}]+)\}", statement)
    assert url and tag

    assert url.group(1) in README
    assert f"{url.group(1)}/releases/tag/{tag.group(1)}" in README


def test_every_pinned_release_asset_is_listed() -> None:
    names = [*released_assets(load_manifest(REPO_ROOT / MANIFEST)), MANIFEST.name, SUMS_NAME]

    missing = [name for name in names if f"`{name}`" not in README]

    assert missing == []


@pytest.mark.parametrize(
    "stale",
    ["docker", "fastapi", "react", "serve-api", "make serve", "web/", "produce_all", "application.", "mlflow ui"],
)
def test_no_retired_web_docker_or_track_a_instructions(stale: str) -> None:
    assert stale not in README.lower()


def test_readme_gives_a_citation() -> None:
    assert re.search(r"```bibtex\n@article\{", README)
