"""Step 0 of the silver pipeline: the candidate pool.

The pool holds the papers that build-data did not need (the `not_needed` rows of distractors.csv). Each one is
fetched from Europe PMC, converted to markdown and written to silver/candidates/<pmcid>.md. One line per paper
goes to silver/pool.jsonl, so a rerun only does the papers that are still open.
"""

import argparse
import csv
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from alloy_rag.data.distractors import (
    Candidate,
    _atomic_write_text,
    _identity_keys,
    _is_correction,
    _is_gold,
    clean_title,
    fetch_fulltext_xml,
    jats_to_markdown,
    make_client,
    search_candidates,
)
from alloy_rag.silver.ledger import append_jsonl, latest_by, read_jsonl, silver_path

POOL_FILE = "pool.jsonl"
CANDIDATE_DIR = "candidates"


def _read_rows(distractors_csv: Path) -> list[dict]:
    with distractors_csv.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _candidate_of(row: dict) -> Candidate:
    return Candidate(
        pmcid=row["pmcid"],
        doi=row["doi"],
        title=clean_title(row["title"]),
        year=int(row["year"] or 0),
        journal=row["journal"],
        license=row["license"],
    )


def pool_candidates(distractors_csv: Path) -> list[Candidate]:
    """The `not_needed` rows of distractors.csv, in file order."""
    return [_candidate_of(r) for r in _read_rows(distractors_csv) if r["status"] == "not_needed"]


def fetch_pool(
    candidates: list[Candidate],
    fetch: Callable[[str], str | None],
    data_dir: Path,
    origin: str = "distractors_not_needed",
) -> Counter:
    """Fetch every candidate that has no pool line yet and return the number of new lines by status.

    A line has the status fetched, no_fulltext (fetch gave None, for example a 404), fetch_error (fetch raised),
    duplicate, gold_doi or correction. Only fetch_error is tried again on a rerun. A duplicate is a paper whose
    pmcid or DOI belongs to another paper: one of the kept or dropped rows of distractors.csv, or an earlier
    pool paper. Gold papers and corrections are never fetched.
    """
    pool_path = silver_path(data_dir, POOL_FILE)
    done = latest_by(read_jsonl(pool_path), "pmcid")
    # Which paper owns each identity key. A paper is a duplicate only of another paper, never of itself,
    # so a fetch_error paper that is tried again does not collide with its own old line.
    owner: dict[str, str] = {}
    for row in _read_rows(data_dir / "distractors.csv"):
        if row["status"] != "not_needed":
            for key in _identity_keys(_candidate_of(row)):
                owner.setdefault(key, "distractors.csv")  # never equal to a pool pmcid
    for line in done.values():
        if line["status"] != "duplicate":
            for key in _identity_keys(Candidate(**{k: line[k] for k in Candidate.__dataclass_fields__})):
                owner.setdefault(key, line["pmcid"])

    counts: Counter = Counter()
    for cand in candidates:
        if cand.pmcid in done and done[cand.pmcid]["status"] != "fetch_error":
            continue
        keys = _identity_keys(cand)
        n_words, error = 0, ""
        if any(owner.get(key, cand.pmcid) != cand.pmcid for key in keys):
            status = "duplicate"
        elif _is_gold(cand.doi):
            status = "gold_doi"
        elif _is_correction(cand.title):
            status = "correction"
        else:
            try:
                xml = fetch(cand.pmcid)
                markdown = jats_to_markdown(xml) if xml is not None else None
            except Exception as exc:  # noqa: BLE001 - any fetch or parse failure is recorded, never fatal
                markdown, status = None, "fetch_error"
                error = " ".join(f"{type(exc).__name__}: {exc}".split())[:120]
            else:
                status = "fetched" if markdown is not None else "no_fulltext"
            if markdown is not None:
                n_words = len(markdown.split())  # the same word count as select_distractors
                _atomic_write_text(silver_path(data_dir, f"{CANDIDATE_DIR}/{cand.pmcid}.md"), markdown)
        if status != "duplicate":
            for key in keys:
                owner.setdefault(key, cand.pmcid)
        append_jsonl(
            pool_path,
            {**vars(cand), "origin": origin, "status": status, "n_words": n_words, "error": error},
        )
        counts[status] += 1
    return counts


def refresh_candidates(search: Callable[[int], list[Candidate]], data_dir: Path, max_results: int) -> list[Candidate]:
    """The search results that are in neither distractors.csv nor the pool, for a bigger pool later."""
    known: set[str] = set()
    for row in _read_rows(data_dir / "distractors.csv"):
        known |= _identity_keys(_candidate_of(row))
    for line in read_jsonl(silver_path(data_dir, POOL_FILE)):
        known |= {line["pmcid"]} | _identity_keys(Candidate(**{k: line[k] for k in Candidate.__dataclass_fields__}))
    new = []
    for cand in search(max_results):
        keys = _identity_keys(cand)
        if not keys & known:
            new.append(cand)
            known |= keys
    return new


def candidate_text(data_dir: Path, pmcid: str) -> str:
    return silver_path(data_dir, f"{CANDIDATE_DIR}/{pmcid}.md").read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Silver step 0: fetch the candidate pool from Europe PMC.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--refresh-search", action="store_true", help="also add new papers found by a fresh search")
    parser.add_argument("--max-results", type=int, default=600, help="search results to look at with --refresh-search")
    args = parser.parse_args(argv)

    with make_client() as client:

        def fetch(pmcid: str) -> str | None:
            return fetch_fulltext_xml(client, pmcid, cache_dir=args.data / "raw" / "europepmc")

        counts = fetch_pool(pool_candidates(args.data / "distractors.csv"), fetch, args.data)
        if args.refresh_search:
            fresh = refresh_candidates(lambda n: search_candidates(client, n), args.data, args.max_results)
            counts += fetch_pool(fresh, fetch, args.data, origin="europepmc_search")
    print("pool by status:")
    for status, n in sorted(counts.items()):
        print(f"  {status:<12}{n:>5}")


if __name__ == "__main__":
    main()
