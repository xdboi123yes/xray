"""Reference-integrity checks for the MDPI manuscript bibliography (ticket 08)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
# Track A is the submittable fallback package; Track B carries the patient-disjoint rerun.
PAPER_DIRS = [
    REPO_ROOT / "paper" / "mdpi" / "track_a_no_rerun",
    REPO_ROOT / "paper" / "mdpi" / "track_b_rerun",
]
BIB_PATHS = [paper_dir / "ref.bib" for paper_dir in PAPER_DIRS]
MANUSCRIPTS = [
    paper_dir / name
    for paper_dir in PAPER_DIRS
    for name in ("manuscript_clean.tex", "manuscript_highlighted.tex")
]


def _package_id(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


# Placeholder entries with no scholarly record: five from the co-author reference audit, plus
# graham2023uncertainty, whose DOI resolves to an unrelated article (scripts/verify_references.py).
FLAGGED_PLACEHOLDER_KEYS = {
    "sharma2025mobilenetv2",
    "chen2026efficientnet",
    "patel2025vision",
    "gupta2026calibrated",
    "jmir2026luana",
    "graham2023uncertainty",
}

_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.S)
_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
_TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$", re.M)


def _field(body: str, name: str) -> str | None:
    match = re.search(rf"^\s*{name}\s*=\s*(?:[{{\"](.*?)[}}\"]|(\w+))\s*,?\s*$", body, re.I | re.M)
    if not match:
        return None
    return (match.group(1) if match.group(1) is not None else match.group(2)).strip()


def _bib_entries(bib_path: Path) -> dict[str, dict[str, str | None]]:
    entries = {}
    for match in _ENTRY_RE.finditer(bib_path.read_text(encoding="utf-8")):
        body = match.group(3)
        entries[match.group(2)] = {"year": _field(body, "year"), "doi": _field(body, "doi")}
    return entries


def _cited_keys(tex_path: Path) -> set[str]:
    keys: set[str] = set()
    source = _TEX_COMMENT_RE.sub("", tex_path.read_text(encoding="utf-8"))
    for group in _CITE_RE.findall(source):
        keys |= {key.strip() for key in group.split(",") if key.strip()}
    return keys


@pytest.mark.parametrize("bib_path", BIB_PATHS, ids=_package_id)
def test_flagged_placeholder_entries_are_removed_from_bibliography(bib_path: Path) -> None:
    raw_bib = bib_path.read_text(encoding="utf-8")
    assert FLAGGED_PLACEHOLDER_KEYS.isdisjoint(_bib_entries(bib_path))
    for key in FLAGGED_PLACEHOLDER_KEYS:
        assert re.search(rf"@\w+\s*\{{\s*{re.escape(key)}\s*,", raw_bib) is None, key


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_manuscript_cites_no_flagged_placeholder(manuscript: Path) -> None:
    assert FLAGGED_PLACEHOLDER_KEYS.isdisjoint(_cited_keys(manuscript))


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_every_citation_resolves_to_a_bibliography_entry(manuscript: Path) -> None:
    assert _cited_keys(manuscript) - set(_bib_entries(manuscript.parent / "ref.bib")) == set()


# Replacements for the flagged placeholders, with the DOI and year recorded by Crossref at audit time.
AUDITED_REPLACEMENTS = {
    "aladhaileh2025dlaad": ("10.3389/fmed.2024.1511389", "2025"),
    "ucan2025efficientnet": ("10.7717/peerj-cs.2968", "2025"),
    "yao2025evax": ("10.1038/s41746-025-02032-z", "2025"),
    "awasthi2025collaborative": ("10.1148/ryai.240277", "2025"),
    "lambert2024trustworthy": ("10.1016/j.artmed.2024.102830", "2024"),
    "hunter2025realworld": ("10.1016/j.acra.2024.10.012", "2025"),
}


@pytest.mark.parametrize("bib_path", BIB_PATHS, ids=_package_id)
@pytest.mark.parametrize("key", sorted(AUDITED_REPLACEMENTS))
def test_audited_replacement_carries_its_verified_doi_and_year(key: str, bib_path: Path) -> None:
    entry = _bib_entries(bib_path)[key]
    assert (entry["doi"], entry["year"]) == AUDITED_REPLACEMENTS[key]


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_every_audited_replacement_is_cited(manuscript: Path) -> None:
    assert set(AUDITED_REPLACEMENTS) <= _cited_keys(manuscript)


SUBMISSION_YEAR = 2026
RECENT_WINDOW_YEARS = 5
MIN_RECENT_SHARE = 0.40


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_more_than_forty_percent_of_cited_references_are_from_the_last_five_years(
    manuscript: Path,
) -> None:
    entries = _bib_entries(manuscript.parent / "ref.bib")
    cited = _cited_keys(manuscript)
    first_recent_year = SUBMISSION_YEAR - RECENT_WINDOW_YEARS + 1
    years = {key: entries[key]["year"] for key in cited}
    assert all(year and year.isdigit() for year in years.values()), years
    recent = {key for key, year in years.items() if int(year or 0) >= first_recent_year}
    assert len(recent) / len(cited) > MIN_RECENT_SHARE


# gs converts the MDPI class's .eps logos to PDF during the build.
_LATEX_TOOLS = ("latexmk", "pdflatex", "bibtex", "gs")
# CI sets this so a missing toolchain fails the build job instead of skipping silently.
_REQUIRE_BUILD_ENV = "TCRP_REQUIRE_PAPER_BUILD"
# Outputs of `make paper`; copying them would let latexmk reuse a stale build.
_BUILD_ARTEFACTS = shutil.ignore_patterns(
    "*.aux", "*.bbl", "*.blg", "*.fdb_latexmk", "*.fls", "*.log", "*.out", "manuscript_*.pdf"
)


def _skip_unless_required(reason: str) -> None:
    if os.environ.get(_REQUIRE_BUILD_ENV):
        pytest.fail(f"{_REQUIRE_BUILD_ENV} is set but {reason}")
    pytest.skip(reason)


def _copy_paper(paper_dir: Path, destination: Path) -> None:
    shutil.copytree(paper_dir, destination, ignore=_BUILD_ARTEFACTS, dirs_exist_ok=True)


_MDPI_CLASS = PAPER_DIRS[0] / "Definitions" / "mdpi.cls"
_PACKAGE_RE = re.compile(r"\\(?:RequirePackage|usepackage)(?:\[[^\]]*\])?\{([^}]*)\}")


def _missing_latex_packages() -> list[str]:
    """Packages the MDPI class and manuscript load that the local TeX tree cannot find."""
    sources = [_MDPI_CLASS, *MANUSCRIPTS]
    names = {
        name.strip()
        for path in sources
        for group in _PACKAGE_RE.findall(path.read_text(encoding="utf-8"))
        for name in group.split(",")
        if name.strip() and "/" not in name
    }
    found = subprocess.run(
        ["kpsewhich", *(f"{name}.sty" for name in sorted(names))],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return sorted(name for name in names if f"/{name}.sty" not in found)


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_bibtex_resolves_every_citation_with_the_mdpi_style(
    manuscript: Path, tmp_path: Path
) -> None:
    if shutil.which("bibtex") is None:
        _skip_unless_required("bibtex is not installed")
    _copy_paper(manuscript.parent, tmp_path)
    citations = "".join(f"\\citation{{{key}}}\n" for key in sorted(_cited_keys(manuscript)))
    (tmp_path / "probe.aux").write_text(
        citations + "\\bibstyle{Definitions/mdpi}\n\\bibdata{ref}\n", encoding="utf-8"
    )
    result = subprocess.run(
        ["bibtex", "probe"], cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stdout
    assert "Warning--" not in result.stdout


@pytest.mark.parametrize("manuscript", MANUSCRIPTS, ids=_package_id)
def test_manuscript_compiles_with_no_undefined_citations_or_references(
    manuscript: Path, tmp_path: Path
) -> None:
    missing_tools = [tool for tool in _LATEX_TOOLS if shutil.which(tool) is None]
    if missing_tools:
        _skip_unless_required(f"build tools are missing: {' '.join(missing_tools)}")
    missing = _missing_latex_packages()
    if missing:
        _skip_unless_required(f"TeX packages missing for the MDPI class: {' '.join(missing)}")
    _copy_paper(manuscript.parent, tmp_path)
    result = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", manuscript.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:]
    log = (tmp_path / manuscript.with_suffix(".log").name).read_text(
        encoding="utf-8", errors="replace"
    )
    assert re.findall(r"(?:Citation|Reference) `[^']+' .*undefined", log) == []
    assert "There were undefined" not in log
