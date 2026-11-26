"""Which alloys a paper studies, and which distractors a new gold paper would knock out of the corpus.

A paper "studies" an alloy when it writes the alloy at least MIN_MENTIONS times. This is the rule that build-data
uses to drop a distractor that collides with a gold paper, with one change for the silver pipeline: an abbreviation
in capital letters is not an alloy (see alloy_mentions). Mentions are counted per token, like gold_alloy_mentions
counts them. likely_alloys, studies_any and removed_distractors all count through alloy_mentions, so they agree.
"""

import json
from collections import Counter
from pathlib import Path

from alloy_rag.data.aliases import ALIAS_PATTERNS
from alloy_rag.data.compositions import find_compositions
from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.silver.ledger import silver_path

MIN_MENTIONS = 5
# A new gold paper may knock at most this many distractors out of the corpus, and all new papers together at most
# MAX_REMOVED_TOTAL. Tasks 8 and 12 read them as collision.MAX_REMOVED_..., so a test can change them in one place.
MAX_REMOVED_PER_PAPER = 5
MAX_REMOVED_TOTAL = 30
PROMOTED_FILE = "promoted.json"


def is_abbreviation(formula_text: str) -> bool:
    """True when a formula, as the text writes it, has no digit and no lower-case letter (ruling R22).

    The formula scanner reads some common abbreviations as formulas: "HCP" as H, C and P, and "DSC" as D, S and C.
    A paper that writes HCP many times would then seem to study the alloy C0.333H0.333P0.333. A real alloy formula
    almost always has a lower-case letter (the "o" of Co) or an amount (the "0.5" of Al0.5). Worked examples: "HCP"
    and "DSC" are abbreviations; "CoCrFeNi" and "Al0.5CoCrFeNi" are not.
    """
    return not any(char.isdigit() or char.islower() for char in formula_text)


def alloy_mentions(text: str, alloy_keys: set[str] | None = None) -> Counter[str]:
    """How often the text mentions each alloy: the one count that every helper of this module uses.

    It counts like aliases.gold_alloy_mentions, the count of the old pipeline, which stays unchanged:
    - every whitespace token adds 1 to each composition key it holds;
    - a formula that is an abbreviation (is_abbreviation) does not count. The formula is judged as the scanner
      finds it inside the token, so "(HCP)" and "HCP-phase" do not count, and in "Al0.5CoCrFeNi/HCP" only the
      alloy counts;
    - with alloy_keys, only those keys are counted, and a named alloy of aliases.ALIAS_PATTERNS, such as
      "Inconel 718", also counts by its name. Without alloy_keys, every key is counted, and names are not looked
      for, because a name only means something for a known alloy.
    A key that never occurs is missing from the result.
    """
    counts: Counter[str] = Counter()
    for token in text.split():
        keys = {key for formula_text, key in find_compositions(token) if not is_abbreviation(formula_text)}
        counts.update(keys if alloy_keys is None else keys & alloy_keys)
    if alloy_keys is not None:
        for key, pattern in ALIAS_PATTERNS.items():
            if key in alloy_keys:
                counts[key] += len(pattern.findall(text))
    return +counts  # unary plus drops zero counts


def likely_alloys(markdown: str, min_mentions: int = MIN_MENTIONS) -> set[str]:
    """The composition keys that the paper writes at least min_mentions times (counted by alloy_mentions).

    "Al0.5CoCrFeNi " written 5 times gives that key a count of 5, so it is returned. Written 4 times it is not.
    "HCP " written 6 times gives nothing, because HCP is an abbreviation.
    """
    return {key for key, n in alloy_mentions(markdown).items() if n >= min_mentions}


def studies_any(markdown: str, alloy_keys: set[str], min_mentions: int = MIN_MENTIONS) -> tuple[str, int] | None:
    """The most mentioned of the given alloys and its count, when the count reaches min_mentions, else None."""
    counts = alloy_mentions(markdown, alloy_keys)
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
