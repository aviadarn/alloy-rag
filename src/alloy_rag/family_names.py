"""Read alloy names that are written with an x, for BM25 (experiment, off by default).

Many papers name a whole family of alloys once, such as Ti10Cr20Fe40CoxNi30−x, and then use short labels. The normal tokenizer
cuts such a name into broken pieces, so a question about Ti10Cr20Fe40Co25Ni5 shares no name with the paper. Here a chunk gets
a family token for such a name, and a question gets the tokens of every family that its full formulas belong to.

A family token lists the elements in alphabetical order with their amounts, and "?" for an amount that changes:

    AlxCoCrFeNi             al?|co1|cr1|fe1|ni1
    Ti10Cr20Fe40CoxNi30−x   co?|cr20|fe40|ni?|ti10|=30     the two changing amounts add up to 30

A chunk also gets the alloys at the ends of the family (x = 0, and the other end when the sum is known), written the same way
without a "?". A question about Al0.3CoCrFeNi gets its own token without a "?", one token with each element in turn set to "?",
and for each pair of elements one token with their sum and one without it.

Read: x, y, z and a capital X as the amount, "30−x" and "(30−x)", five kinds of minus sign, and hyphens between the elements.
Not read, and left to the normal tokenizer: names with a bracketed group, such as (CoCrFeNi)100−xMox, names where three or more
amounts change, names in which an element occurs twice, and a capital X at the end of a name, which often stands for an
element ("CoCrFeNiX, where X is Al or Ti").
Amounts are compared as written: Co25Cr25Fe25Ni25 is not seen as CoCrFeNi.
"""

import re
from decimal import Decimal
from itertools import combinations

from pymatgen.core import Element

from alloy_rag.data.compositions import find_compositions
from alloy_rag.tokenize import _UNIFY, tokenize

_SYMBOLS = "|".join(sorted((element.symbol for element in Element), key=lambda symbol: (-len(symbol), symbol)))
_NUMBER = r"\d+(?:\.\d+)?"
_MINUS = r"[-‐‑–−]"
_LETTER = r"[xyzX](?!-?ray)"
_REST = rf"{_NUMBER}\s?{_MINUS}\s?(?:{_NUMBER})?{_LETTER}"  # "30−x"
_AMOUNT = rf"(?:\({_REST}\)|{_REST}|(?:{_NUMBER})?{_LETTER}|{_NUMBER})"
_UNIT = rf"(?:{_SYMBOLS})(?:{_AMOUNT})?"
# The name must end here. If it goes on in a way that is not read, the whole name is skipped, never cut short.
_GOES_ON = (
    rf"[A-Za-z0-9]|\.\d|\s?{_MINUS}\s?(?:{_NUMBER})?[xyz](?![a-z])"  # more letters or digits, or "−y"
    rf"|\(\d|\((?:{_UNIT}-?)+\)|\)[\dxyz(]"  # "(30−x−y)", "(FeNi)2", and a name that is itself inside "( )98"
)
_NAME = re.compile(rf"(?<![A-Za-z0-9.)\]]){_UNIT}(?:-?{_UNIT}){{2,}}(?!{_GOES_ON})")
_PARTS = re.compile(rf"({_SYMBOLS})({_AMOUNT})?")
_REST_PARTS = re.compile(rf"({_NUMBER})\s?{_MINUS}\s?({_NUMBER})?([xyzX])")


def family_tokens(text: str) -> tuple[list[str], str]:
    """The tokens of every name with an x in the text, and the text with those names taken out."""
    tokens: list[str] = []

    def read(match: re.Match[str]) -> str:
        found = _tokens_of_name(match.group(0))
        tokens.extend(found)
        return " " if found else match.group(0)

    return tokens, _NAME.sub(read, text.translate(_UNIFY))


def chunk_tokens(text: str) -> list[str]:
    """The BM25 tokens of a chunk: tokenize, with the names that hold an x read as families."""
    tokens, rest = family_tokens(text)
    return tokens + tokenize(rest)


def question_tokens(text: str) -> list[str]:
    """The BM25 tokens of a question: chunk_tokens, plus the families that its full formulas belong to."""
    families = {}  # a dict, because it keeps the order and drops repeats
    for surface, _key in find_compositions(text):
        families |= dict.fromkeys(_families_of(_amounts(surface)))
    return chunk_tokens(text) + list(families)


def _tokens_of_name(name: str) -> list[str]:
    """One family token, the ends of the family and the elements. Empty when the name is not a family we read."""
    parts = _PARTS.findall(name)
    symbols = [symbol for symbol, _amount in parts]
    fixed: dict[str, Decimal] = {}
    changing: dict[str, tuple[Decimal | None, str]] = {}  # the number before the minus, if any, and the letter
    for symbol, amount in parts:
        if rest := _REST_PARTS.search(amount):
            number, factor, letter = rest.groups()
            changing[symbol] = (Decimal(number), letter if factor is None else factor + letter)
        elif amount and amount[-1] in "xyzX":
            changing[symbol] = (None, amount)
        else:
            fixed[symbol] = Decimal(amount or 1)
    if not 1 <= len(changing) <= 2 or len(set(symbols)) < len(symbols) or name.endswith("X"):
        return []
    total = _total(list(changing.values()))
    tokens = [_token(fixed, tuple(changing), total)]
    if len(changing) == 1:
        (symbol, (start, _letter)) = next(iter(changing.items()))
        ends = [fixed] if start is None else [fixed, fixed | {symbol: start}]
    else:
        ends = [] if total is None else [fixed | {symbol: total} for symbol in changing]
    tokens += [_token(end) for end in ends if len(end) >= 3]
    return tokens + [symbol.lower() for symbol in symbols]


def _total(amounts: list[tuple[Decimal | None, str]]) -> Decimal | None:
    """The fixed sum of two changing amounts such as x and 30−x, or None when they have none."""
    if len(amounts) == 2 and amounts[0][1] == amounts[1][1]:
        starts = [start for start, _letter in amounts if start is not None]
        return starts[0] if len(starts) == 1 else None
    return None


def _families_of(amounts: dict[str, Decimal]) -> list[str]:
    tokens = [_token(amounts)]
    for symbol in amounts:
        tokens.append(_token(_without(amounts, symbol), (symbol,)))
    for pair in combinations(amounts, 2):
        fixed = _without(amounts, *pair)
        tokens += [_token(fixed, pair), _token(fixed, pair, amounts[pair[0]] + amounts[pair[1]])]
    return tokens


def _amounts(formula: str) -> dict[str, Decimal]:
    amounts: dict[str, Decimal] = {}
    for symbol, amount in re.findall(rf"([A-Z][a-z]?)({_NUMBER})?", formula):
        amounts[symbol] = amounts.get(symbol, Decimal(0)) + Decimal(amount or 1)
    return amounts


def _without(amounts: dict[str, Decimal], *symbols: str) -> dict[str, Decimal]:
    return {symbol: amount for symbol, amount in amounts.items() if symbol not in symbols}


def _token(fixed: dict[str, Decimal], changing: tuple[str, ...] = (), total: Decimal | None = None) -> str:
    written = {symbol: _plain(amount) for symbol, amount in fixed.items()} | dict.fromkeys(changing, "?")
    token = "|".join(f"{symbol.lower()}{amount}" for symbol, amount in sorted(written.items()))
    return token if total is None else f"{token}|={_plain(total)}"


def _plain(amount: Decimal) -> str:
    """0.30 as "0.3" and 30 as "30"."""
    return f"{amount.normalize():f}"
