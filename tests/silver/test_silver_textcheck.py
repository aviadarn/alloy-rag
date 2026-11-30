"""Tests for the text check of the silver answer gate: the gold value must be written in the paper's own text."""

import pytest

from alloy_rag.silver.textcheck import numbers_in, text_check


def answerable(value):
    return {"answerable": True, "gold_value": value, "gold_unit": "megapascal"}


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1250, "The yield strength reached 1,250 MPa after annealing."),
        (1250, "| CoCrFeNi | 1250 | 45 |"),
        (-23, "tested at −23 °C"),
        (1.5, "a strength of ~1.5 GPa"),
        (1.5, "a strength of ≈1.5 GPa"),
        (0.25, "Al0.25CoCrFeNi has a density of 0,25 units"),
        (23.0, "at 23 °C"),
    ],
)
def test_a_gold_value_written_in_the_text_passes(value, text):
    assert text_check(answerable(value), text) == (True, "the gold value is in the paper text")


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.4, "The yield strength was 400 MPa."),
        (7.6, "an elongation of 7.65 %"),
        (1250, "no numbers that match: 125 and 12500"),
    ],
)
def test_a_gold_value_not_written_in_the_text_fails(value, text):
    passed, reason = text_check(answerable(value), text)
    assert passed is False and reason == "the gold value is not in the paper text"


def test_an_unanswerable_question_is_not_checked():
    assert text_check({"answerable": False, "gold_value": None}, "any text") == (True, "unanswerable: not checked")


def test_numbers_in_reads_both_meanings_of_a_comma():
    assert 1250.0 in numbers_in("1,250") and 1.25 in numbers_in("1,250")
    assert numbers_in("−4.5e") == [-4.5]
