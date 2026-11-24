"""Command line entry point: alloy-rag build-data."""

import argparse
import csv
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path

from alloy_rag.data.distractors import (
    Candidate,
    DistractorRecord,
    clean_title,
    fetch_fulltext_xml,
    make_client,
    search_candidates,
    select_distractors,
)
from alloy_rag.data.gold import export_gold_papers
from alloy_rag.data.ground_truth import build_ground_truth, write_ground_truth_csv
from alloy_rag.data.stats import format_stats, quote_located_rate

# Search a few times more candidates than needed, because many get dropped.
_CANDIDATE_FACTOR = 3


def _write_distractors_csv(records: list[DistractorRecord], path: Path) -> None:
    """Write every record except the paper text, which is never committed."""
    names = [f.name for f in fields(DistractorRecord) if f.name != "markdown"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for r in records:
            writer.writerow({n: getattr(r, n) for n in names})


def read_candidates_csv(path: Path) -> list[Candidate]:
    """Read the candidate list of an earlier build, in its order. Titles are cleaned, as older lists kept <sub>."""
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Candidate(
                pmcid=row["pmcid"],
                doi=row["doi"],
                title=clean_title(row["title"]),
                year=int(row["year"] or 0),
                journal=row["journal"],
                license=row["license"],
            )
            for row in csv.DictReader(f)
        ]


def _sync_kept_markdown(records: list[DistractorRecord], folder: Path) -> None:
    """Make the folder hold exactly the kept papers: write them and delete any other .md file."""
    kept = {r.pmcid: r.markdown for r in records if r.status == "kept"}
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.md"):
        if old.stem not in kept:
            old.unlink()
    for pmcid, markdown in kept.items():
        (folder / f"{pmcid}.md").write_text(markdown, encoding="utf-8")


def build_data(
    n_distractors: int,
    out: Path,
    max_results: int | None = None,
    collision_min_mentions: int = 5,
    refresh_search: bool = False,
) -> None:
    gold_dir = out / "papers" / "gold"
    distractor_dir = out / "papers" / "distractors"
    distractor_dir.mkdir(parents=True, exist_ok=True)

    paths = export_gold_papers(gold_dir)
    gold_texts = {p.stem: p.read_text(encoding="utf-8") for p in paths}
    rows = build_ground_truth()
    write_ground_truth_csv(rows, out / "ground_truth.csv")
    gold_keys = {r.composition_key for r in rows if r.composition_key}

    raw_dir = out / "raw" / "europepmc"
    client = make_client()

    def fetch(pmcid: str) -> str | None:
        print(f"fetching {pmcid}", file=sys.stderr, flush=True)
        return fetch_fulltext_xml(client, pmcid, cache_dir=raw_dir)

    # Rebuild from the candidate list of the last build when there is one, so every build gives the same corpus.
    # Search results drift as new papers appear (most kept papers are from 2025 and 2026), so a fresh clone that
    # searched again would get a different corpus. Only --refresh-search, or a missing list, runs a live search.
    list_path = out / "distractors.csv"
    from_list = list_path.exists() and not refresh_search
    if from_list:
        candidates = read_candidates_csv(list_path)
    else:
        candidates = search_candidates(client, max_results or n_distractors * _CANDIDATE_FACTOR)
    records = select_distractors(candidates, fetch, gold_keys, n_distractors, collision_min_mentions)
    _sync_kept_markdown(records, distractor_dir)
    for r in records:
        if r.error:
            print(f"fetch error {r.pmcid}: {r.error}", file=sys.stderr)
    _write_distractors_csv(records, list_path)
    n_kept = sum(r.status == "kept" for r in records)
    if n_kept < n_distractors:
        print(
            f"warning: only {n_kept} of {n_distractors} distractors kept. "
            "Run again with --refresh-search to search for more candidates.",
            file=sys.stderr,
        )

    print(f"gold papers: {len(paths)}")
    print(f"ground truth rows: {len(rows)}")
    for source_type, n in sorted(Counter(r.source_type for r in rows).items()):
        print(f"  {source_type}: {n}")
    print(f"quote located rate: {quote_located_rate(rows, gold_texts):.3f}")
    print(f"candidates: {len(candidates)}, from {f'the list in {list_path}' if from_list else 'a live search'}")
    print("distractors by status:")
    for status, n in sorted(Counter(r.status for r in records).items()):
        print(f"  {status}: {n}")
    fetched = [r for r in records if r.n_words > 0]
    print(f"collision rule: a gold alloy (by formula or name) mentioned at least {collision_min_mentions} times")
    print(f"fetched papers with text: {len(fetched)}; would be dropped as collisions at threshold:")
    for threshold in (1, 3, 5):
        print(f"  {threshold}: {sum(r.gold_mentions_max >= threshold for r in fetched)}")
    gold_stats = format_stats(list(gold_texts.values()))
    distractor_stats = format_stats([r.markdown for r in records if r.status == "kept"])
    print(f"{'format stat':<30}{'gold':>12}{'distractors':>14}")
    for name in gold_stats:
        print(f"{name:<30}{gold_stats[name]:>12.4f}{distractor_stats[name]:>14.4f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="alloy-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-data", help="export gold papers, ground truth and distractors")
    build.add_argument("--distractors", type=int, default=150)
    build.add_argument("--out", type=Path, default=Path("data"))
    build.add_argument(
        "--max-results", type=int, default=None, help="candidates to search for (default 3x distractors)"
    )
    build.add_argument("--collision-min-mentions", type=int, default=5)
    build.add_argument(
        "--refresh-search",
        action="store_true",
        help="search Europe PMC again instead of rebuilding from the candidates in <out>/distractors.csv",
    )
    args = parser.parse_args(argv)
    build_data(
        args.distractors,
        args.out,
        max_results=args.max_results,
        collision_min_mentions=args.collision_min_mentions,
        refresh_search=args.refresh_search,
    )


if __name__ == "__main__":
    main()
