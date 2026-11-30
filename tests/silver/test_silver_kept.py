"""Tests of kept.combined_checks: a question is kept only when the text, blind and judge checks all pass."""

import hashlib

from alloy_rag.silver.kept import combined_checks

TEXT = "| CoCrFeNi | 1250 |"


def question(qid="q0400", answerable=True, gold=1250.0, text="What is the yield strength of CoCrFeNi?"):
    return {
        "qid": qid,
        "paper_id": "PMC1",
        "question": text,
        "answerable": answerable,
        "gold_value": gold if answerable else None,
        "gold_unit": "megapascal" if answerable else None,
        "qualifier": "EXACT" if answerable else None,
    }


def line(q, passed=True, error=None, reason="r"):
    return {
        "qid": q["qid"],
        "paper_id": q["paper_id"],
        "question_sha256": hashlib.sha256(q["question"].encode("utf-8")).hexdigest(),
        "gold_value": q["gold_value"],
        "gold_unit": q["gold_unit"],
        "passed": None if error else passed,
        "reason": None if error else reason,
        "error": error,
    }


def combine(q, blind, judge, text=TEXT):
    return combined_checks({q["qid"]: q}, blind, judge, lambda paper_id: text)[q["qid"]]


def test_all_three_passing_keeps_the_question():
    q = question()
    result = combine(q, [line(q)], [line(q)])
    assert result["passed"] is True and result["error"] is None


def test_a_blind_pass_without_a_judge_line_is_pending():
    q = question()
    result = combine(q, [line(q)], [])
    assert result["error"] == "pending: judge check" and result["passed"] is None


def test_a_failed_text_check_decides_without_the_other_two():
    q = question(gold=999.0)
    result = combine(q, [], [])
    assert result["passed"] is False and result["error"] is None
    assert result["reason"] == "text check: the gold value is not in the paper text"


def test_a_failed_blind_check_decides_before_the_judge():
    q = question()
    result = combine(q, [line(q, passed=False, reason="GPT answered 900")], [])
    assert result["passed"] is False and result["reason"] == "blind check: GPT answered 900"


def test_a_failed_judge_check_drops_the_question():
    q = question()
    result = combine(q, [line(q)], [line(q, passed=False, reason="a reader could reach a sibling value")])
    assert result["passed"] is False and result["reason"] == "judge check: a reader could reach a sibling value"


def test_a_stale_judge_line_counts_as_missing():
    q = question()
    old = line(q)
    q = {**q, "question": "Which yield strength did CoCrFeNi reach?"}
    result = combine(q, [line(q)], [old])
    assert result["error"] == "pending: judge check"


def test_an_error_line_is_pending_and_a_later_finished_line_wins():
    q = question()
    assert combine(q, [line(q, error="CheckError: timed out")], [])["error"] == "pending: blind check"
    assert combine(q, [line(q, error="CheckError: timed out"), line(q)], [line(q)])["passed"] is True


def test_an_unanswerable_question_skips_the_text_check():
    q = question(answerable=False)
    assert combine(q, [line(q)], [line(q)], text="no numbers here")["passed"] is True
