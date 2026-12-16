"""Distractor papers from Europe PMC: search, fetch, JATS to markdown, selection."""

import html
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from alloy_rag.data.aliases import gold_alloy_mentions
from alloy_rag.data.gold import EXCLUDED_DOIS, GOLD_DOIS, normalize_doi
from alloy_rag.data.text_format import is_back_matter_title, normalize_markdown

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
QUERY = (
    '("high entropy alloy" OR "high-entropy alloy") AND ("hardness" OR "yield strength" OR "tensile") '
    "AND OPEN_ACCESS:y AND HAS_FT:y"
)
USER_AGENT = "alloy-rag/0.1 (research script)"
REQUEST_DELAY_S = 0.2
MAX_RESULTS_CAP = 600
MAX_HEADING_DEPTH = 2  # section nesting levels that still render as '## ' headings
MIN_WORDS = 1500  # a converted paper shorter than this is a letter or an abstract, not a full paper
SEARCH_PAGE_SIZE = 25  # 100-record core pages time out or return 502
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_BACKOFF_S = (2.0, 4.0, 8.0)  # waits between the 4 attempts
_CORRECTION_PREFIXES = (
    "correction",
    "erratum",
    "corrigendum",
    "publisher correction",
    "author correction",
    "retraction",
)
# Tables and figures. Inside a paragraph they are moved out into their own block.
_FLOATS = ("table-wrap", "fig")
# An HTML-like tag such as <sub> or </i>. A "<" followed by a digit, as in "<10 μm", is not a tag.
_MARKUP_TAG = re.compile(r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?/?>")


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
    gold_mentions_max: int = 0  # most mentions of any single gold composition in the paper
    error: str = ""  # exception class and short message for dropped_fetch_error
    markdown: str = field(default="", repr=False)  # only filled for kept papers


# Generous timeout: Europe PMC core search pages can be slow.
def make_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same folder and os.replace, so a crash never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _get(client: httpx.Client, url: str, params: dict[str, str] | None = None) -> httpx.Response:
    """GET with up to 4 attempts on transient failures (429/5xx, timeouts, transport errors).

    Other responses, such as 404 or 400, are returned at once for the caller to handle.
    """
    for wait in (*RETRY_BACKOFF_S, None):
        try:
            resp = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError):
            if wait is None:
                raise
        else:
            if resp.status_code not in RETRY_STATUSES:
                return resp
            if wait is None:
                resp.raise_for_status()
        time.sleep(wait)
    raise AssertionError("unreachable")


def clean_title(title: str) -> str:
    """Plain text of a search-result title: entities unescaped, tags such as <sub> removed, spaces collapsed."""
    return " ".join(_MARKUP_TAG.sub("", html.unescape(title)).split())


def search_candidates(
    client: httpx.Client,
    max_results: int,
    query: str = QUERY,
    cap: int = MAX_RESULTS_CAP,
    result_type: str = "core",
    page_size: int = SEARCH_PAGE_SIZE,
) -> list[Candidate]:
    """Page through the search results with cursorMark until max_results (at most cap) are collected.

    A "lite" record has no licence, but its pages can hold 1,000 papers, where "core" pages fail above about 25.
    The result is not cached: build-data saves the candidate list in distractors.csv and rebuilds from it.
    """
    max_results = min(max_results, cap)
    out: list[Candidate] = []
    cursor = "*"
    while len(out) < max_results:
        params = {
            "query": query,
            "format": "json",
            "resultType": result_type,
            "pageSize": str(page_size),
            "cursorMark": cursor,
        }
        resp = _get(client, f"{BASE_URL}/search", params)
        resp.raise_for_status()
        data = resp.json()
        for r in data.get("resultList", {}).get("result", []):
            if not r.get("pmcid"):
                continue
            journal = r.get("journalInfo", {}).get("journal", {}).get("title", "") or r.get("journalTitle", "")
            out.append(
                Candidate(
                    pmcid=r["pmcid"],
                    doi=r.get("doi", ""),
                    title=clean_title(r.get("title", "")),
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


def fetch_fulltext_xml(client: httpx.Client, pmcid: str, cache_dir: Path | None = None) -> str | None:
    """Return the JATS XML, None on 404, and raise on any other error.

    With cache_dir, the XML is stored as <pmcid>.xml and a 404 as an empty <pmcid>.none marker,
    so a rerun never fetches the same paper twice.
    """
    if cache_dir is not None:
        if (cache_dir / f"{pmcid}.xml").exists():
            return (cache_dir / f"{pmcid}.xml").read_text(encoding="utf-8")
        if (cache_dir / f"{pmcid}.none").exists():
            return None
    time.sleep(REQUEST_DELAY_S)
    resp = _get(client, f"{BASE_URL}/{pmcid}/fullTextXML")
    if resp.status_code == 404:
        if cache_dir is not None:
            _atomic_write_text(cache_dir / f"{pmcid}.none", "")
        return None
    resp.raise_for_status()
    if cache_dir is not None:
        _atomic_write_text(cache_dir / f"{pmcid}.xml", resp.text)
    return resp.text


def _local(el: ET.Element) -> str:
    """Tag name without its namespace, so mml:math and plain tags are handled alike."""
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _inline(el: ET.Element) -> str:
    """Flatten an element to text: sub/sup/MathML join in place, citation numbers stay, TeX copies are dropped.

    Tables and figures are left out here. _blocks writes them as their own blocks after the paragraph.
    """
    parts = [el.text or ""]
    for child in el:
        tag = _local(child)
        if tag == "alternatives":
            # Keep one rendering only: MathML if present, else the first non-TeX child.
            kids = [k for k in child if _local(k) != "tex-math"]
            kid = next((k for k in kids if _local(k) == "math"), kids[0] if kids else None)
            parts.append(_inline(kid) if kid is not None else "")
        elif tag != "tex-math" and tag not in _FLOATS:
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


def _floats_inside(el: ET.Element) -> list[ET.Element]:
    """The tables and figures inside an element, not counting those nested in another table or figure."""
    found = []
    for child in el:
        if _local(child) in _FLOATS:
            found.append(child)
        else:
            found.extend(_floats_inside(child))
    return found


def _is_dropped_section(sec: ET.Element) -> bool:
    """True for a 'Footnotes' section (publisher notes) or a back-matter section such as 'Funding'.

    Gold papers never have a Footnotes section, and they write back matter as inline lines that the shared
    markdown normalizer drops, so keeping these sections would leak the source.
    """
    title = next((c for c in sec if _local(c) == "title"), None)
    if title is None:
        return False
    text = _inline(title)
    return text.strip().lower() == "footnotes" or is_back_matter_title(text)


def _cited_ids(el: ET.Element) -> list[str]:
    """The ids that the xrefs inside an element point to, in document order (an rid can hold several ids)."""
    return [i for x in el.iter() if _local(x) == "xref" for i in x.get("rid", "").split()]


def _blocks(el: ET.Element, out: list[str], depth: int = 0, pending: dict[str, ET.Element] | None = None) -> None:
    """Append the markdown blocks of an element.

    pending holds the floats of the floats-group by id. A paragraph that cites one of them is followed by that
    float, which is then removed from pending, so each float is written once, after the paragraph that first cites it.
    """
    tag = _local(el)
    if tag in ("ref-list", "back") or (tag == "sec" and _is_dropped_section(el)):
        return
    if tag == "article-title":
        out.append("# " + _inline(el))
    elif tag == "title":
        title = _inline(el)
        # Only the top two section levels are headings. Deeper titles become a plain sentence-like line,
        # because OCR gold papers have few headings and many nested ones would leak the source format.
        out.append("## " + title if depth <= MAX_HEADING_DEPTH else (title if title.endswith(".") else title + "."))
    elif tag == "p":
        out.append(_inline(el))
        # A table or figure inside a paragraph becomes its own block right after it, not run-on text.
        for float_el in _floats_inside(el):
            _blocks(float_el, out, depth)
        for float_id in _cited_ids(el) if pending else []:
            if float_id in pending:
                _blocks(pending.pop(float_id), out, depth)
    elif tag in _FLOATS:
        out.append(_caption(el))
        table = next((t for t in el.iter() if _local(t) == "table"), None)
        if table is not None:
            out.append("\n".join(_pipe_table(table)))
    else:
        for child in el:
            _blocks(child, out, depth + (tag == "sec"), pending)


def _first(root: ET.Element, tag: str) -> ET.Element | None:
    """The first element with this tag in document order, or None."""
    return next((e for e in root.iter() if _local(e) == tag), None)


def _main_abstract(root: ET.Element) -> ET.Element | None:
    """The paper's own abstract. Abstracts with another type are graphical abstracts, highlights or teasers.

    One paper marks its only abstract "unstructured", so that type counts as the main abstract too.
    """
    meta = _first(root, "article-meta")
    if meta is None:
        return None
    abstracts = [a for a in meta if _local(a) == "abstract"]
    return next((a for a in abstracts if a.get("abstract-type") in (None, "unstructured")), None)


def _abstract_paragraph(abstract: ET.Element) -> str:
    """The abstract as one paragraph that starts with "Abstract: ", like the gold papers that write it inline."""
    text = " ".join(t for p in abstract.iter() if _local(p) == "p" and (t := _inline(p)))
    return f"Abstract: {text}" if text else ""


def jats_to_markdown(xml: str) -> str:
    """Convert JATS to the shared markdown format: the title, the main abstract, the body, then the floats-group.

    Many papers keep their tables and figures in a <floats-group> after the body. Each of its floats is written
    right after the first body paragraph that cites it, so that tables are not all at the end of the paper.
    A float that no paragraph cites comes at the end. A paper without a body is converted whole.
    """
    root = ET.fromstring(xml)
    out: list[str] = []
    body = _first(root, "body")
    if body is None:
        _blocks(root, out)
    else:
        group = _first(root, "floats-group")
        floats = _floats_inside(group) if group is not None else []
        pending = {f.get("id", ""): f for f in floats if f.get("id")}
        title, abstract = _first(root, "article-title"), _main_abstract(root)
        if title is not None:
            _blocks(title, out)
        if abstract is not None:
            out.append(_abstract_paragraph(abstract))
        _blocks(body, out, pending=pending)
        for float_el in floats:  # the floats that no paragraph cited
            if not float_el.get("id") or float_el.get("id") in pending:
                _blocks(float_el, out)
    if not any(out):
        out = [_inline(root)]
    return normalize_markdown("\n\n".join(b for b in out if b.strip(". ")))


def _identity_keys(rec: Candidate) -> set[str]:
    return {rec.pmcid} | ({normalize_doi(rec.doi)} if rec.doi.strip() else set())


def _is_correction(title: str) -> bool:
    return title.strip().lower().startswith(_CORRECTION_PREFIXES)


def _is_gold(doi: str) -> bool:
    gold = {normalize_doi(d) for d in GOLD_DOIS.values()} | {normalize_doi(d) for d in EXCLUDED_DOIS}
    return normalize_doi(doi) in gold


def max_gold_mentions(markdown: str, gold_keys: set[str]) -> int:
    """How often the most frequent gold alloy occurs, by formula or by name (see gold_alloy_mentions)."""
    return max(gold_alloy_mentions(markdown, gold_keys).values(), default=0)


def _fetch_outcome(fetch: Callable[[str], str | None], pmcid: str) -> tuple[str | None, str]:
    """Fetch and convert one paper. Returns (markdown or None, error text, empty on success)."""
    try:
        xml = fetch(pmcid)
        return (jats_to_markdown(xml) if xml is not None else None), ""
    except Exception as exc:  # noqa: BLE001 - any fetch or parse failure is recorded, never fatal
        return None, " ".join(f"{type(exc).__name__}: {exc}".split())[:120]


def select_distractors(
    candidates: list[Candidate],
    fetch: Callable[[str], str | None],
    gold_keys: set[str],
    target_n: int = 150,
    collision_min_mentions: int = 5,
    workers: int = 4,
    min_words: int = MIN_WORDS,
) -> list[DistractorRecord]:
    """Walk candidates in order and keep target_n of them.

    A paper is dropped as too short when its converted text has fewer than min_words words.
    It is dropped as a collision when one gold composition occurs at least
    collision_min_mentions times, so it studies that alloy and does not just cite it.
    Papers are fetched by a thread pool in batches, then decided one by one in candidate
    order, so the result does not depend on thread timing. One failure never stops the loop.
    """
    records = [DistractorRecord(**vars(c)) for c in candidates]
    outcomes: dict[str, tuple[str | None, str]] = {}
    kept = 0
    seen: set[str] = set()
    batch_size = workers * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            if kept < target_n:
                wanted, preview_seen = [], set(seen)
                for r in batch:
                    keys = _identity_keys(r)
                    if not (keys & preview_seen) and not _is_gold(r.doi) and not _is_correction(r.title):
                        wanted.append(r.pmcid)
                    preview_seen |= keys
                outcomes.update(zip(wanted, pool.map(lambda p: _fetch_outcome(fetch, p), wanted), strict=True))
            for rec in batch:
                keys = _identity_keys(rec)
                duplicate = bool(keys & seen)
                seen |= keys
                if duplicate:
                    rec.status = "dropped_duplicate"
                elif kept >= target_n:
                    rec.status = "not_needed"
                elif _is_gold(rec.doi):
                    rec.status = "dropped_gold_doi"
                elif _is_correction(rec.title):
                    rec.status = "dropped_correction"
                else:
                    md, error = outcomes[rec.pmcid]
                    if error:
                        rec.status, rec.error = "dropped_fetch_error", error
                    elif md is None:
                        rec.status = "dropped_no_fulltext"
                    else:
                        rec.n_words = len(md.split())
                        rec.gold_mentions_max = max_gold_mentions(md, gold_keys)
                        if rec.n_words < min_words:
                            rec.status = "dropped_too_short"
                        elif rec.gold_mentions_max >= collision_min_mentions:
                            rec.status = "dropped_collision"
                        else:
                            rec.status, rec.markdown = "kept", md
                            kept += 1
    return records
