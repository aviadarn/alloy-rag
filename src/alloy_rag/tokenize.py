"""The one tokenizer for BM25, used on queries and chunks alike. It keeps alloy formulas and number-unit pairs.

A plain word tokenizer breaks the two things these questions hinge on. "CoCrFeNiMo0.2" becomes "cocrfenimo" and
"0", which match too many alloys, and "700 °C" becomes "700" and "c". So, on lowercased text:

- A formula found by find_compositions gives one whole token ("cocrfenimo0.2") plus one token per element
  ("co", "cr", "fe", "ni", "mo"). The whole token rewards the exact alloy; the elements give partial credit to a
  paper that writes it another way, such as "Co-Cr-Fe-Ni-Mo0.2".
- A number followed by a unit gives a joined token ("700°c", "72h") plus the bare number ("700", "72").
  A number with no unit, such as a table cell, gives the bare number only.
- Every other word comes from [a-z]+. Stop words and one-letter words are dropped. The element tokens of a formula
  are always kept, even "in" (indium) or "v" (vanadium).
"""

import re

from alloy_rag.data.compositions import find_compositions

# Characters the corpus writes in two ways. Subscript digits must become plain digits, so that a formula such as
# "Al₀.₅NbTiMoV" is found and removed as one piece.
_UNIFY = str.maketrans({"µ": "μ", "℃": "°C", **dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))})
_ELEMENT = re.compile(r"[A-Z][a-z]?")
# Longest unit first, so that "350 HV" is read as HV and not as h.
_UNITS = ["wt.%", "at.%", "°c", "mpa", "gpa", "min", "μm", "nm", "mm", "hv", "%", "h", "k", "s"]
# A number, then optionally a unit that is not the start of a longer word ("5 samples" has no unit).
_NUMBER_WITH_UNIT = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(" + "|".join(map(re.escape, _UNITS)) + r")(?![a-z]))?")
_WORD = re.compile(r"[a-z]+")
# About 30 very common English words. "after", "then" and "what" are in every question, so they carry no signal.
# Stop words are only removed from ordinary words, never from the element tokens of a formula.
# fmt: off
STOP_WORDS = frozenset({
    "after", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "have", "in", "is", "it",
    "its", "of", "on", "or", "that", "the", "then", "these", "this", "to", "was", "were", "what", "which", "with",
})
# fmt: on


def tokenize(text: str) -> list[str]:
    """Turn text into BM25 tokens: formula tokens first, then numbers, then words. Repeats are kept."""
    text = text.translate(_UNIFY)
    formulas = [surface for surface, _key in find_compositions(text)]
    # Remove each formula before reading numbers and words, so "Al0.5CoCrFeNi" adds no "0.5" or "cocrfeni".
    # The longest go first, so a short formula cannot cut a hole inside a longer one.
    rest = text
    for surface in sorted(set(formulas), key=len, reverse=True):
        rest = rest.replace(surface, " ")
    rest = rest.lower()
    return _formula_tokens(formulas) + _number_tokens(rest) + _word_tokens(_NUMBER_WITH_UNIT.sub(" ", rest))


def _formula_tokens(formulas: list[str]) -> list[str]:
    tokens = []
    for surface in formulas:
        tokens.append(surface.lower())
        tokens.extend(symbol.lower() for symbol in _ELEMENT.findall(surface))
    return tokens


def _number_tokens(text: str) -> list[str]:
    tokens = []
    for number, unit in _NUMBER_WITH_UNIT.findall(text):
        tokens.append(number)
        if unit:
            tokens.append(number + unit)
    return tokens


def _word_tokens(text: str) -> list[str]:
    return [word for word in _WORD.findall(text) if len(word) >= 2 and word not in STOP_WORDS]
