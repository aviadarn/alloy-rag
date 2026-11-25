"""Query expansion for BM25 (retrieval v2, switch S6): add the other spelling of a property or an alloy to the question.

BM25 only matches words that the question and the chunk share. A question that says "ultimate tensile strength" misses
a table that only writes "UTS", and the other way round. So when the question holds an abbreviation from the list
below, its full phrase is appended, and when it holds a full phrase, its abbreviation is appended. Dense search gets
the original question, because an embedding model already knows that the two spellings mean the same thing.

The abbreviation list (ABBREVIATIONS) is fixed from general materials-science usage. It was NOT built from the
questions or the papers of this evaluation, so it cannot leak what the gold answers look like. The alloy spellings
(ALIAS_SPELLINGS) are different: they come from the gold papers, through data/aliases.py, which lists the names that
three gold papers write in words instead of a formula. The questions use those names too, so this part of the
expansion knows the gold papers.

Matching works on whole tokens: "TS" is not found inside "UTS", and "HV" is not found inside "HV0.2". An abbreviation
written all in upper case, such as "UTS" or "RT", must match in upper case, because "rt" or "uts" in lower case is
usually something else. The other abbreviations ("El", "Ecorr", "Ms", ...) and every full phrase match in any case.
Inside a phrase, a space and a hyphen count as the same, so "high entropy alloy" matches "high-entropy alloy".

Example: "What is the UTS of CoCrFeNi at RT?" becomes
"What is the UTS of CoCrFeNi at RT? ultimate tensile strength room temperature".

Two abbreviations, "εf" and "σy", give no BM25 token at all: the tokenizer keeps only words of the letters a to z
with two letters or more, so "εf" is cut down to "f" and then dropped. Appending them does nothing, and the corpus
loses them in the same way. Their full phrases still work in both directions.
"""

import re

from alloy_rag.data.aliases import ALIAS_PATTERNS

# (abbreviation, full phrase), in a fixed order. The order decides the order of the appended terms.
ABBREVIATIONS: tuple[tuple[str, str], ...] = (
    ("UTS", "ultimate tensile strength"),
    ("YS", "yield strength"),
    ("TS", "tensile strength"),
    ("El", "elongation"),
    ("εf", "elongation to failure"),
    ("σy", "yield strength"),
    ("HV", "Vickers hardness"),
    ("HRC", "Rockwell hardness"),
    ("KIC", "fracture toughness"),
    ("Ecorr", "corrosion potential"),
    ("Icorr", "corrosion current density"),
    ("Epit", "pitting potential"),
    ("Rp", "polarization resistance"),
    ("OCP", "open circuit potential"),
    ("SCE", "saturated calomel electrode"),
    ("EIS", "electrochemical impedance spectroscopy"),
    ("CTE", "coefficient of thermal expansion"),
    ("SDAS", "secondary dendrite arm spacing"),
    ("PDAS", "primary dendrite arm spacing"),
    ("SFE", "stacking fault energy"),
    ("BCC", "body-centered cubic"),
    ("FCC", "face-centered cubic"),
    ("HCP", "hexagonal close-packed"),
    ("HEA", "high-entropy alloy"),
    ("MPEA", "multi-principal element alloy"),
    ("RT", "room temperature"),
    ("Ms", "martensite start temperature"),
    ("Tm", "melting temperature"),
)

# The other spellings of each gold alloy that its paper names in words, keyed like ALIAS_PATTERNS (data/aliases.py).
# Unlike ABBREVIATIONS, these come from the gold papers themselves (data/aliases.py copies the names from them).
# When a pattern finds the alloy in the question, its spellings are appended. Example: "IN718" in the question adds
# "Inconel 718 IN718 alloy 718", so a chunk that writes "alloy 718" also shares tokens with the question.
ALIAS_SPELLINGS: dict[str, str] = {
    # Q235 steel. A question may name a grade, such as "Q235B", and the papers mostly write plain "Q235".
    "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004": "Q235",
    # Inconel 718.
    "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012": "Inconel 718 IN718 alloy 718",
}


def _whole_token(text: str, ignore_case: bool) -> re.Pattern[str]:
    """A pattern that finds the text only as whole tokens: no letter, digit or "_" may touch either end.

    The words of the text may be split by spaces or hyphens in the question, in any mix.
    """
    words = re.split(r"[\s-]+", text)
    body = r"[\s-]+".join(re.escape(word) for word in words)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE if ignore_case else 0)


# (pattern that finds the abbreviation, its phrase, pattern that finds the phrase, the abbreviation), in list order.
_RULES = [
    (
        _whole_token(abbreviation, ignore_case=not abbreviation.isupper()),
        phrase,
        _whole_token(phrase, True),
        abbreviation,
    )
    for abbreviation, phrase in ABBREVIATIONS
]


def expansion_terms(question: str) -> list[str]:
    """The terms to append to the question, each once, in list order, then the alias spellings."""
    terms: list[str] = []
    for abbreviation_pattern, phrase, phrase_pattern, abbreviation in _RULES:
        if abbreviation_pattern.search(question):
            terms.append(phrase)
        if phrase_pattern.search(question):
            terms.append(abbreviation)
    for key, pattern in ALIAS_PATTERNS.items():
        if pattern.search(question):
            terms.append(ALIAS_SPELLINGS[key])
    return list(dict.fromkeys(terms))  # drops repeats and keeps the first place of each


def expand_query(question: str) -> str:
    """The question with its expansion terms appended after a space. With nothing to add, the question unchanged."""
    terms = expansion_terms(question)
    return " ".join([question, *terms]) if terms else question
