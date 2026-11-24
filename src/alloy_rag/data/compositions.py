"""Normalized composition keys, and a scanner that finds alloy formulas in text."""

import re
import warnings

from pymatgen.core import Composition, Element

# One unit is an element-like symbol with an optional number, such as "Mo0.2" or "Co".
_UNIT = r"[A-Z][a-z]?(?:\d+(?:\.\d+)?)?"
# Three or more units, optionally joined by hyphens, not glued to other letters or digits.
_CANDIDATE = re.compile(rf"(?<![A-Za-z0-9.])(?:{_UNIT}-?){{3,}}(?![A-Za-z])")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SYMBOL = re.compile(r"[A-Z][a-z]?")


def composition_key(formula: str | Composition) -> str:
    """Return a key that does not depend on element order or on hyphens.

    Elements are sorted alphabetically, and each atomic fraction is rounded to 3 decimals.
    """
    return "".join(f"{symbol}{frac:.3f}" for symbol, frac in sorted(atomic_fractions(formula).items()))


def atomic_fractions(formula: str | Composition) -> dict[str, float]:
    """Return each element's atomic fraction, for example {"Co": 0.238, ..., "Mo": 0.048} for CoCrFeNiMo0.2."""
    comp = formula if isinstance(formula, Composition) else _parse(formula)
    fractions = comp.fractional_composition
    return {el.symbol: fractions[el] for el in fractions.elements}


def display_formula(comp: Composition) -> str:
    """Return the formula with elements in their original order and counts of 1 dropped."""
    parts = []
    for el, amount in comp.items():
        count = f"{amount:g}" if amount != 1 else ""
        parts.append(f"{el.symbol}{count}")
    return "".join(parts)


def find_composition_keys(text: str) -> set[str]:
    """Find alloy formulas in text and return their keys."""
    return {key for _, key in find_compositions(text)}


def find_compositions(text: str) -> list[tuple[str, str]]:
    """Find alloy formulas in text and return (surface_form, key) for every match, repeats included.

    The surface form is the formula as the text writes it, for example "Co-Cr-Fe-Ni-Mo0.2".
    Expects text already normalized by alloy_rag.data.text_format, so LaTeX
    subscripts such as "$_{0.2}$" are not handled here. Space-separated element
    lists such as "Co Cr Fe Ni" are deliberately unsupported, because they
    would match ordinary English words.

    A candidate needs at least 3 different real elements. Text that cannot be
    parsed is skipped, so this function never raises on odd input.
    """
    text = text.translate(_SUBSCRIPTS)
    found: list[tuple[str, str]] = []
    for match in _CANDIDATE.finditer(text):
        token = match.group(0).strip("-")
        symbols = _SYMBOL.findall(token)
        if len(set(symbols)) < 3 or not all(Element.is_valid_symbol(s) for s in symbols):
            continue
        key = _safe_key(token)
        if key is not None:
            found.append((token, key))
    return found


def _parse(formula: str) -> Composition:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Composition(formula.replace("-", ""))


def _safe_key(token: str) -> str | None:
    try:
        return composition_key(token)
    except Exception:  # noqa: BLE001 - any pymatgen failure just means "not a formula"
        return None
