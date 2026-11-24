"""Distractor papers from Europe PMC: search, fetch, JATS to markdown, selection."""

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from alloy_rag.data.compositions import find_composition_keys
from alloy_rag.data.gold import EXCLUDED_DOIS, GOLD_DOIS, normalize_doi
from alloy_rag.data.text_format import normalize_markdown

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
QUERY = (
    '("high entropy alloy" OR "high-entropy alloy") AND ("hardness" OR "yield strength" OR "tensile") '
    "AND OPEN_ACCESS:y AND HAS_FT:y"
)
USER_AGENT = "alloy-rag/0.1 (research script)"
REQUEST_DELAY_S = 0.2
MAX_RESULTS_CAP = 600
_CORRECTION_PREFIXES = (
    "correction",
    "erratum",
    "corrigendum",
    "publisher correction",
    "author correction",
    "retraction",
)


@dataclass
class Candidate:
    pmcid: str
    doi: str
    title: str
    year: int
    journal: str
    license: str


@dataclass
class DistractorRecord(Candidate):
    status: str = "not_needed"
    n_words: int = 0
    markdown: str = field(default="", repr=False)  # only filled for kept papers


# A 100-record core search page can take longer than 30 s, so the timeout is generous.
def make_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True)


def search_candidates(client: httpx.Client, max_results: int) -> list[Candidate]:
    """Page through the search results with cursorMark until max_results are collected."""
    max_results = min(max_results, MAX_RESULTS_CAP)
    out: list[Candidate] = []
    cursor = "*"
    while len(out) < max_results:
        params = {"query": QUERY, "format": "json", "resultType": "core", "pageSize": "100", "cursorMark": cursor}
        resp = client.get(f"{BASE_URL}/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        for r in data.get("resultList", {}).get("result", []):
            if not r.get("pmcid"):
                continue
            journal = r.get("journalInfo", {}).get("journal", {}).get("title", "")
            out.append(
                Candidate(
                    pmcid=r["pmcid"],
                    doi=r.get("doi", ""),
                    title=r.get("title", ""),
                    year=int(r.get("pubYear") or 0),
                    journal=journal,
                    license=r.get("license", ""),
                )
            )
        next_cursor = data.get("nextCursorMark")
        if not data.get("resultList", {}).get("result") or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(REQUEST_DELAY_S)
    return out[:max_results]


def fetch_fulltext_xml(client: httpx.Client, pmcid: str) -> str | None:
    """Return the JATS XML, None on 404, and raise on any other error."""
    time.sleep(REQUEST_DELAY_S)
    resp = client.get(f"{BASE_URL}/{pmcid}/fullTextXML")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.text


def _local(el: ET.Element) -> str:
    """Tag name without its namespace, so mml:math and plain tags are handled alike."""
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _inline(el: ET.Element) -> str:
    """Flatten an element to text: sub/sup/MathML join in place, bibliography xrefs are dropped."""
    parts = [el.text or ""]
    for child in el:
        if _local(child) == "alternatives":
            # Keep one rendering only: MathML if present, else the first non-TeX child.
            kids = [k for k in child if _local(k) != "tex-math"]
            kid = next((k for k in kids if _local(k) == "math"), kids[0] if kids else None)
            parts.append(_inline(kid) if kid is not None else "")
        elif _local(child) in ("tex-math", "xref") and (_local(child) == "tex-math" or child.get("ref-type") == "bibr"):
            pass
        else:
            parts.append(_inline(child))
        parts.append(child.tail or "")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _caption(el: ET.Element) -> str:
    label = next((_inline(c) for c in el if _local(c) == "label"), "")
    cap = next((_inline(c) for c in el if _local(c) == "caption"), "")
    label = label.rstrip(". ")
    if not label:
        return cap
    return f"{label}. {cap}" if cap else f"{label}."


def _pipe_table(table: ET.Element) -> list[str]:
    rows = [
        [_inline(c).replace("|", "/") for c in tr if _local(c) in ("th", "td")]
        for tr in table.iter()
        if _local(tr) == "tr"
    ]
    rows = [r for r in rows if r]
    if not rows:
        return []
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    lines.insert(1, "| " + " | ".join("---" for _ in rows[0]) + " |")
    return lines


def _blocks(el: ET.Element, out: list[str]) -> None:
    tag = _local(el)
    if tag in ("ref-list", "back", "xref"):
        return
    if tag == "article-title":
        out.append("# " + _inline(el))
    elif tag == "title":
        out.append("## " + _inline(el))
    elif tag == "p":
        out.append(_inline(el))
    elif tag in ("table-wrap", "fig"):
        out.append(_caption(el))
        table = next((t for t in el.iter() if _local(t) == "table"), None)
        if table is not None:
            out.append("\n".join(_pipe_table(table)))
    else:
        for child in el:
            _blocks(child, out)


def jats_to_markdown(xml: str) -> str:
    """Convert JATS to the shared markdown format (body when present, else the whole article)."""
    root = ET.fromstring(xml)
    start = next((e for e in root.iter() if _local(e) == "body"), root)
    out: list[str] = []
    if start is not root:
        _blocks(next((e for e in root.iter() if _local(e) == "article-title"), ET.Element("x")), out)
    _blocks(start, out)
    if not out or not any(out):
        out = [_inline(root)]
    return normalize_markdown("\n\n".join(b for b in out if b.strip(". ")))


def _is_gold(doi: str) -> bool:
    gold = {normalize_doi(d) for d in GOLD_DOIS.values()} | {normalize_doi(d) for d in EXCLUDED_DOIS}
    return normalize_doi(doi) in gold


def select_distractors(
    candidates: list[Candidate],
    fetch: Callable[[str], str | None],
    gold_keys: set[str],
    target_n: int = 150,
) -> list[DistractorRecord]:
    """Walk candidates in order, fetching only until target_n are kept. One failure never stops the loop."""
    records: list[DistractorRecord] = []
    kept = 0
    seen: set[str] = set()
    for c in candidates:
        rec = DistractorRecord(**vars(c))
        records.append(rec)
        keys = {c.pmcid} | ({normalize_doi(c.doi)} if c.doi.strip() else set())
        duplicate = bool(keys & seen)
        seen |= keys
        if duplicate:
            rec.status = "dropped_duplicate"
        elif kept >= target_n:
            rec.status = "not_needed"
        elif _is_gold(c.doi):
            rec.status = "dropped_gold_doi"
        elif c.title.strip().lower().startswith(_CORRECTION_PREFIXES):
            rec.status = "dropped_correction"
        else:
            try:
                xml = fetch(c.pmcid)
                md = jats_to_markdown(xml) if xml is not None else None
            except Exception:  # noqa: BLE001 - any fetch or parse failure is recorded, never fatal
                rec.status = "dropped_fetch_error"
                continue
            if md is None:
                rec.status = "dropped_no_fulltext"
                continue
            rec.n_words = len(md.split())
            if find_composition_keys(md) & gold_keys:
                rec.status = "dropped_collision"
            else:
                rec.status, rec.markdown = "kept", md
                kept += 1
    return records
