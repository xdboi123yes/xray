"""Verify bibliography references against Crossref, doi.org, and Europe PMC.

Subcommands:
  doi DOI...           Print the Crossref record, doi.org resolution, and Europe PMC abstract.
  search QUERY         List Crossref journal-article candidates for a title or topic query.
  bib PATH [--keys K]  Check every DOI in a .bib file resolves and matches its entry's title.

`bib` and `doi` exit 1 when a DOI fails to resolve or its Crossref title does not match, so a
broken reference stops the run. Crossref rate-limits bursts (HTTP 429); requests back off and retry.

Usage: python -m scripts.verify_references bib paper/mdpi/track_a_no_rerun/ref.bib
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

USER_AGENT = "tcrp-reference-verifier/1.0"
RETRY_STATUSES = {429, 503}
TITLE_MATCH_THRESHOLD = 0.85
NETWORK_PAUSE_SECONDS = 1.0


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    location: str | None


HttpGet = Callable[[str], HttpResponse]


@dataclass(frozen=True)
class EntryAudit:
    key: str
    doi: str | None
    status: str  # ok | no_doi | unresolved | title_mismatch
    detail: str = ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_get(url: str) -> HttpResponse:
    """GET without following redirects, so doi.org reports where a DOI points."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with _OPENER.open(request, timeout=60) as response:
            return HttpResponse(response.status, response.read(), response.headers.get("Location"))
    except urllib.error.HTTPError as error:
        return HttpResponse(error.code, error.read() or b"", error.headers.get("Location"))


def get_with_retry(
    get: HttpGet,
    url: str,
    attempts: int = 4,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> HttpResponse:
    for attempt in range(attempts):
        response = get(url)
        if response.status not in RETRY_STATUSES:
            return response
        if attempt < attempts - 1:
            sleep(base_delay * 2**attempt)
    raise RuntimeError(f"HTTP {response.status} after {attempts} attempts: {url}")


def crossref_work(doi: str, get: HttpGet) -> dict[str, object] | None:
    response = get_with_retry(get, "https://api.crossref.org/works/" + urllib.parse.quote(doi))
    if response.status != 200:
        return None
    message: dict[str, object] = json.loads(response.body)["message"]
    return message


def doi_resolves(doi: str, get: HttpGet) -> bool:
    response = get_with_retry(get, "https://doi.org/" + urllib.parse.quote(doi))
    return response.status in {200, 301, 302, 303, 307, 308}


def europepmc_abstract(doi: str, get: HttpGet) -> str | None:
    query = urllib.parse.urlencode(
        {"query": f'DOI:"{doi}"', "resultType": "core", "format": "json"}
    )
    response = get_with_retry(
        get, "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + query
    )
    if response.status != 200:
        return None
    results = json.loads(response.body).get("resultList", {}).get("result", [])
    if not results:
        return None
    return re.sub(r"<[^>]+>", "", results[0].get("abstractText", "")) or None


def search_crossref(
    query: str, get: HttpGet, rows: int = 8, from_year: int | None = None
) -> list[dict[str, object]]:
    filters = ["type:journal-article"]
    if from_year is not None:
        filters.append(f"from-pub-date:{from_year}-01-01")
    params = urllib.parse.urlencode(
        {"query.bibliographic": query, "rows": rows, "filter": ",".join(filters)}
    )
    response = get_with_retry(get, "https://api.crossref.org/works?" + params)
    if response.status != 200:
        raise RuntimeError(f"Crossref search failed with HTTP {response.status}")
    items: list[dict[str, object]] = json.loads(response.body)["message"]["items"]
    return items


_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.S)


def _bib_field(body: str, name: str) -> str | None:
    match = re.search(rf"^\s*{name}\s*=\s*(?:[{{\"](.*?)[}}\"]|(\w+))\s*,?\s*$", body, re.I | re.M)
    if not match:
        return None
    return (match.group(1) if match.group(1) is not None else match.group(2)).strip()


def _normalise_title(title: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.replace("{", "").lower()).split())


def _first(value: object) -> str:
    if isinstance(value, list) and value:
        return str(value[0])
    return str(value or "")


def titles_match(bib_title: str, record_title: str, record_subtitle: str = "") -> bool:
    """Fuzzy title match that tolerates a subtitle present on only one side."""
    ours = _normalise_title(bib_title)
    candidates = {_normalise_title(record_title)}
    if record_subtitle:
        candidates.add(_normalise_title(f"{record_title} {record_subtitle}"))
    for theirs in candidates:
        if SequenceMatcher(None, ours, theirs).ratio() >= TITLE_MATCH_THRESHOLD:
            return True
        shorter, longer = sorted((ours, theirs), key=len)
        if len(shorter.split()) >= 4 and longer.startswith(shorter):
            return True
    return False


def audit_entry(key: str, title: str, doi: str | None, get: HttpGet) -> EntryAudit:
    if not doi:
        return EntryAudit(key, None, "no_doi")
    work = crossref_work(doi, get)
    if work is None or not doi_resolves(doi, get):
        return EntryAudit(key, doi, "unresolved", "no Crossref record or doi.org does not resolve")
    record_title = _first(work.get("title"))
    if not titles_match(title, record_title, _first(work.get("subtitle"))):
        return EntryAudit(key, doi, "title_mismatch", f"Crossref title: {record_title}")
    return EntryAudit(key, doi, "ok")


def audit_bib(
    bib_text: str,
    get: HttpGet,
    keys: Sequence[str] | None = None,
    pause: Callable[[], None] = lambda: None,
) -> list[EntryAudit]:
    audits = []
    for match in _ENTRY_RE.finditer(bib_text):
        key, body = match.group(2), match.group(3)
        if keys and key not in keys:
            continue
        title = _bib_field(body, "title") or ""
        audits.append(audit_entry(key, title, _bib_field(body, "doi"), get))
        pause()
    return audits


def _describe_work(work: dict[str, object]) -> str:
    authors = work.get("author")
    names = (
        "; ".join(f"{a.get('family', '')}, {a.get('given', '')}" for a in authors)
        if isinstance(authors, list)
        else ""
    )
    published = work.get("published")
    date = published.get("date-parts") if isinstance(published, dict) else None
    return (
        f"  title:   {_first(work.get('title'))}\n"
        f"  authors: {names}\n"
        f"  venue:   {_first(work.get('container-title'))}  vol={work.get('volume')}"
        f" issue={work.get('issue')} pages={work.get('page')} article={work.get('article-number')}\n"
        f"  date:    {date}  type={work.get('type')}"
    )


def _cmd_doi(dois: Sequence[str], get: HttpGet) -> int:
    failed = False
    for doi in dois:
        work = crossref_work(doi, get)
        resolves = doi_resolves(doi, get)
        print(f"== {doi}  doi.org resolves: {resolves}")
        if work is None:
            print("  NO CROSSREF RECORD")
        else:
            print(_describe_work(work))
        abstract = europepmc_abstract(doi, get)
        print(f"  abstract: {(abstract or 'not in Europe PMC')[:1200]}\n")
        failed = failed or work is None or not resolves
    return 1 if failed else 0


def _cmd_search(query: str, rows: int, from_year: int | None, get: HttpGet) -> int:
    for item in search_crossref(query, get, rows=rows, from_year=from_year):
        authors = item.get("author")
        lead = authors[0].get("family", "") if isinstance(authors, list) and authors else ""
        published = item.get("published")
        date = published.get("date-parts") if isinstance(published, dict) else None
        print(
            f"- {item.get('DOI')} | cites={item.get('is-referenced-by-count')} | "
            f"{_first(item.get('title'))[:110]} | {lead} | "
            f"{_first(item.get('container-title'))[:45]} | {date}"
        )
    return 0


def _cmd_bib(path: Path, keys: Sequence[str] | None, get: HttpGet, network: bool) -> int:
    pause = (lambda: time.sleep(NETWORK_PAUSE_SECONDS)) if network else (lambda: None)
    audits = audit_bib(path.read_text(encoding="utf-8"), get, keys=keys, pause=pause)
    for audit in audits:
        print(f"{audit.status:<15} {audit.key:<32} {audit.doi or '-'}  {audit.detail}".rstrip())
    failures = [a for a in audits if a.status in {"unresolved", "title_mismatch"}]
    no_doi = [a.key for a in audits if a.status == "no_doi"]
    print(f"\n{len(audits)} entries: {len(failures)} failing, {len(no_doi)} without a DOI")
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None, get: HttpGet | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    doi_parser = sub.add_parser("doi", help="show the Crossref record and abstract for DOIs")
    doi_parser.add_argument("dois", nargs="+")
    search_parser = sub.add_parser("search", help="search Crossref for candidate articles")
    search_parser.add_argument("query")
    search_parser.add_argument("--rows", type=int, default=8)
    search_parser.add_argument("--from-year", type=int)
    bib_parser = sub.add_parser("bib", help="audit every DOI in a .bib file")
    bib_parser.add_argument("path", type=Path)
    bib_parser.add_argument("--keys", nargs="+", help="only audit these entry keys")
    args = parser.parse_args(argv)

    network = get is None
    http = get or urllib_get
    if args.command == "doi":
        return _cmd_doi(args.dois, http)
    if args.command == "search":
        return _cmd_search(args.query, args.rows, args.from_year, http)
    return _cmd_bib(args.path, args.keys, http, network)


if __name__ == "__main__":
    sys.exit(main())
