"""The text check of the silver answer gate: the gold value of a question must be written in the paper's own text.

It is the first of the three checks of a question (text, blind, judge), and the only one that needs no model. A
value that the extractor read off a plot, or converted into a unit the paper does not use, is not written anywhere
in the text, so its question fails here. Worked example: the gold value 1250 MPa passes on "1,250 MPa" and on a table
cell "| 1250 |"; the gold value 0.4 GPa fails on a paper that only says "400 MPa".
"""

import re

# A number not glued to a letter, digit, point or comma before it, with an optional minus sign. Digits may be split
# by points and commas, so "1,250", "1.25" and "1,250.5" are read as one number each. A hyphen between two numbers,
# as in the range "1250-1300", is not a minus sign, because the digit before it blocks the match there.
_NUMBER = re.compile(r"(?<![\w.,])(-?)(\d+(?:[.,]\d+)*)")
# The unicode minus sign that papers use for negative values, such as "−23 °C".
_MINUS = "−"
_RELATIVE_TOLERANCE = 1e-9
PASS_REASON = "the gold value is in the paper text"
FAIL_REASON = "the gold value is not in the paper text"


def _readings(digits: str) -> set[float]:
    """Every number a string of digits, points and commas can mean.

    A comma can split thousands or be a decimal point, so both readings count; a number without a comma has only its
    plain reading. Worked example: "1,250" gives 1250 and 1.25, "1,250.5" gives 1250.5 (and 1.2505, the European
    reading), "0,25" gives 25 and 0.25, "4.5" gives only 4.5, and "1.2.3" gives nothing.
    """
    candidates = [digits]
    if "," in digits:
        candidates = [digits.replace(",", ""), digits.replace(".", "").replace(",", ".")]
    readings = set()
    for candidate in candidates:
        try:
            readings.add(float(candidate))
        except ValueError:
            continue
    return readings


def numbers_in(text: str) -> list[float]:
    """Every number written in the text, in order, with each reading of an ambiguous comma.

    Worked example: "tested at −23 °C, 1,250 MPa" gives -23, then 1250 and 1.25.
    """
    numbers: list[float] = []
    for sign, digits in _NUMBER.findall(text.replace(_MINUS, "-")):
        for value in sorted(_readings(digits), reverse=True):
            numbers.append(-value if sign else value)
    return numbers


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= _RELATIVE_TOLERANCE * max(1.0, abs(b))


def text_check(question: dict, paper_text: str) -> tuple[bool, str]:
    """Decide the text check of one question. Returns (passed, reason).

    An answerable question passes when some number written in the paper equals its gold value; "23" in the text
    equals a gold value of 23.0. An unanswerable question has no gold value, so it is not checked and passes here; the
    blind and judge checks decide it.
    """
    if not question["answerable"]:
        return True, "unanswerable: not checked"
    gold = question.get("gold_value")
    if gold is None:
        return False, "the question has no gold value"
    if any(_same(number, float(gold)) for number in numbers_in(paper_text)):
        return True, PASS_REASON
    return False, FAIL_REASON
