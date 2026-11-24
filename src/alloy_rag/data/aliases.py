"""Names for the gold alloys that their papers write in words, so no formula in the text matches them."""

import re
from collections import Counter

from alloy_rag.data.compositions import find_composition_keys

# Three papers name their alloys in words. One entry per alloy:
# (paper_id, composition_key) -> the name below, copied word for word from the phrase named in the comment.
# The questions use these names, because search cannot match a formula that the paper never writes.
HAND_ALIASES: dict[tuple[str, str], str] = {
    # "a Q235 steel substrate": the bare steel the coatings are made on.
    ("doi_10_3390__coatings9010016", "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004"): "Q235 steel substrate",
    # Figure 3 caption "CoCrFeNi + 10 wt.% WC" (the 10 wt.% coating is 860 μm thick, the smaller W and C share).
    ("doi_10_3390__coatings9010016", "C0.027Co0.236Cr0.236Fe0.236Ni0.236W0.027"): "CoCrFeNi + 10 wt.% WC",
    # Figure 3 caption "CoCrFeNi + 30 wt.% WC" (the 30 wt.% coating is 900 μm thick).
    ("doi_10_3390__coatings9010016", "C0.074Co0.213Cr0.213Fe0.213Ni0.213W0.074"): "CoCrFeNi + 30 wt.% WC",
    # "an Inconel 718 (IN718) Ni-based superalloy": the only alloy of this paper.
    ("doi_10_3390__met10111466", "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012"): "Inconel 718 (IN718)",
    # "0.8, and 3wt.% Ti named as C1, C2, and C3" and later "the sample C3" (the 3 wt.% Ti alloy).
    ("doi_10_1155__2019__2157592", "Al0.226Fe0.319Mn0.252Ni0.130Si0.040Ti0.033"): "sample C3",
}

# Patterns that find a word-named gold alloy in any paper, keyed by composition key. A distractor that writes
# "Q235 steel" five times studies that steel, just like one that writes a gold formula five times, so the
# collision rule and the question field distractor_alloy_mentions count these matches as mentions of the alloy.
# Only names that mean one alloy everywhere are listed. "CoCrFeNi + 10 wt.% WC" is not: other papers write
# other CoCrFeNi and WC mixes. "sample C3" is not either: every paper has its own sample names.
ALIAS_PATTERNS: dict[str, re.Pattern[str]] = {
    # Q235, a common Chinese structural steel. Its quality grades Q235A to Q235D are the same steel.
    "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004": re.compile(r"\bQ235[A-D]?\b"),
    # Inconel 718, also written "IN718", "IN 718" or "alloy 718".
    "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012": re.compile(
        r"\b(?:Inconel|INCONEL)\s*718\b|\bIN\s?718\b|\b[Aa]lloy 718\b"
    ),
}


def gold_alloy_mentions(text: str, gold_keys: set[str]) -> Counter[str]:
    """How often each gold alloy occurs in the text, by formula or by name.

    Formulas have no spaces, so they are counted per token: every token adds 1 to each gold key it holds.
    A gold alloy that its paper names in words, such as "Q235 steel", is counted by its pattern in ALIAS_PATTERNS.
    Only keys in gold_keys are counted, and a key that never occurs is missing from the result.
    """
    counts: Counter[str] = Counter()
    for token in text.split():
        counts.update(find_composition_keys(token) & gold_keys)
    for key, pattern in ALIAS_PATTERNS.items():
        if key in gold_keys:
            counts[key] += len(pattern.findall(text))
    return +counts  # unary plus drops zero counts
