"""Tests for the bibliography reference verifier, run offline against a fake HTTP layer."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.verify_references import HttpResponse, audit_bib, get_with_retry, main

BIB = r"""
@article{real2025,
  title={A Real {Chest} X-ray Study},
  author={Doe, Jane},
  year={2025},
  doi={10.1000/real}
}

@article{dead2025,
  title={Placeholder Paper},
  author={Nobody, A.},
  year={2025},
  doi={10.1000/dead}
}

@article{renamed2025,
  title={Completely Different Title},
  author={Roe, Rick},
  year={2025},
  doi={10.1000/renamed}
}

@article{subtitled2023,
  title={National Guideline for Pleural Disease: Spontaneous Pneumothorax},
  author={Moe, Max},
  year={2023},
  doi={10.1000/subtitled}
}

@article{preprint2025,
  title={An arXiv Preprint},
  author={Poe, Pat},
  journal={arXiv preprint arXiv:2501.00001},
  year={2025}
}
"""


def _crossref(title: str) -> HttpResponse:
    body = json.dumps({"message": {"title": [title], "DOI": "x"}}).encode()
    return HttpResponse(status=200, body=body, location=None)


def _fake_get(routes: dict[str, HttpResponse]) -> Callable[[str], HttpResponse]:
    def get(url: str) -> HttpResponse:
        for fragment, response in routes.items():
            if fragment in url:
                return response
        return HttpResponse(status=404, body=b"", location=None)

    return get


ROUTES = {
    "api.crossref.org/works/10.1000/real": _crossref("A real chest X-ray study"),
    "doi.org/10.1000/real": HttpResponse(status=302, body=b"", location="https://pub/real"),
    "api.crossref.org/works/10.1000/renamed": _crossref("An unrelated article on plants"),
    "doi.org/10.1000/renamed": HttpResponse(status=302, body=b"", location="https://pub/x"),
    "api.crossref.org/works/10.1000/subtitled": _crossref("National guideline for pleural disease"),
    "doi.org/10.1000/subtitled": HttpResponse(status=302, body=b"", location="https://pub/s"),
}


def test_audit_bib_classifies_each_entry() -> None:
    statuses = {audit.key: audit.status for audit in audit_bib(BIB, _fake_get(ROUTES))}
    assert statuses == {
        "real2025": "ok",
        "dead2025": "unresolved",
        "renamed2025": "title_mismatch",
        "subtitled2023": "ok",
        "preprint2025": "no_doi",
    }


def test_get_with_retry_backs_off_on_rate_limit_then_succeeds() -> None:
    responses = [
        HttpResponse(status=429, body=b"", location=None),
        HttpResponse(status=200, body=b"ok", location=None),
    ]
    sleeps: list[float] = []
    response = get_with_retry(lambda url: responses.pop(0), "https://x", sleep=sleeps.append)
    assert response.status == 200
    assert sleeps == [2.0]


def test_get_with_retry_gives_up_after_the_last_attempt() -> None:
    limited = HttpResponse(status=429, body=b"", location=None)
    with pytest.raises(RuntimeError, match="429"):
        get_with_retry(lambda url: limited, "https://x", attempts=3, sleep=lambda s: None)


def test_bib_command_exits_non_zero_when_a_doi_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bib_path = tmp_path / "ref.bib"
    bib_path.write_text(BIB, encoding="utf-8")
    exit_code = main(["bib", str(bib_path)], get=_fake_get(ROUTES))
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "dead2025" in out and "renamed2025" in out


def test_bib_command_exits_zero_when_every_doi_checks_out(tmp_path: Path) -> None:
    bib_path = tmp_path / "ref.bib"
    bib_path.write_text(BIB.split("@article{dead2025")[0], encoding="utf-8")
    assert main(["bib", str(bib_path)], get=_fake_get(ROUTES)) == 0
