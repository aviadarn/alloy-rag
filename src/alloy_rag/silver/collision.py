"""Which alloys a paper studies, and which distractors a new gold paper would knock out of the corpus.

A paper "studies" an alloy when it writes the alloy at least MIN_MENTIONS times. This is the same rule that
build-data uses to drop a distractor that collides with a gold paper, so a silver paper and a distractor are judged
the same way. Mentions are counted per token, like gold_alloy_mentions counts them.
"""

import json
from collections import Counter
from pathlib import Path

from alloy_rag.data.aliases import gold_alloy_mentions
from alloy_rag.data.compositions import find_composition_keys
from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.silver.ledger import silver_path

MIN_MENTIONS = 5
# A new gold paper may knock at most this many distractors out of the corpus, and all new papers together at most
# MAX_REMOVED_TOTAL. Tasks 8 and 12 read them as collision.MAX_REMOVED_..., so a test can change them in one place.
MAX_REMOVED_PER_PAPER = 5
MAX_REMOVED_TOTAL = 30
PROMOTED_FILE = "promoted.json"


def likely_alloys(markdown: str, min_mentions: int = MIN_MENTIONS) -> set[str]:
    """The composition keys that the paper writes at least min_mentions times.

    Every token adds 1 to each key it holds. "Al0.5CoCrFeNi " written 5 times gives that key a count of 5, so it is
    returned. Written 4 times it is not.
    """
    counts: Counter[str] = Counter()
    for token in markdown.split():
        counts.update(find_composition_keys(token))
    return {key for key, n in counts.items() if n >= min_mentions}


def studies_any(markdown: str, alloy_keys: set[str], min_mentions: int = MIN_MENTIONS) -> tuple[str, int] | None:
    """The most mentioned of the given alloys and its count, when the count reaches min_mentions, else None."""
    counts = gold_alloy_mentions(markdown, alloy_keys)
    if not counts:
        return None
    key, n = max(counts.items(), key=lambda item: (item[1], item[0]))
    return (key, n) if n >= min_mentions else None


def removed_distractors(
    alloy_keys: set[str], distractor_texts: dict[str, str], min_mentions: int = MIN_MENTIONS
) -> dict[str, int]:
    """For each distractor that studies one of the alloys, its pmcid and the mentions of its top alloy."""
    removed = {}
    for pmcid, text in distractor_texts.items():
        hit = studies_any(text, alloy_keys, min_mentions)
        if hit is not None:
            removed[pmcid] = hit[1]
    return removed


def gold_alloy_keys() -> set[str]:
    """The composition keys of all LitXBench rows."""
    return {row.composition_key for row in build_ground_truth() if row.composition_key}


def promoted_alloy_keys(data_dir: Path) -> set[str]:
    """The alloys of the silver papers promoted so far, read from silver/promoted.json (empty when it is missing)."""
    path = silver_path(data_dir, PROMOTED_FILE)
    if not path.exists():
        return set()
    promoted = json.loads(path.read_text(encoding="utf-8"))["promoted"]
    return {key for entry in promoted for key in entry["alloys"]}
