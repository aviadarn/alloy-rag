"""Tests of the judge check of the silver answer gate. The runner is a fake function; no Codex call is made."""

import pytest

from alloy_rag.silver.check import CheckError
from alloy_rag.silver.judge import (
    JUDGE_FILE,
    JUDGE_SCHEMA,
    build_judge_prompt,
    judge_verdict,
    run_judge,
    validate_judgement,
)
from alloy_rag.silver.ledger import read_jsonl, silver_path


def question(qid="g0001", paper="GOLD1", gold=400.0, answerable=True, text=None, qualifier="EXACT"):
    return {
        "qid": qid,
        "paper_id": paper,
        "question": text or f"What is the yield strength of alloy {qid}?",
        "answerable": answerable,
        "gold_value": gold if answerable else None,
        "gold_unit": "megapascal" if answerable else None,
        "qualifier": qualifier if answerable else None,
    }


def five(paper="GOLD1", **kw):
    return [question(qid=f"g{i:04d}", paper=paper, **kw) for i in range(1, 6)]


def judgement(reported=True, sibling=False, wording=False):
    return {"reported_exactly": reported, "sibling_risk": sibling, "wording_changes_answer": wording, "note": "ok"}


def test_the_answerable_prompt_holds_the_gold_answer_and_the_three_questions():
    prompt = build_judge_prompt("PAPER BODY", question(gold=987.654, qualifier="APPROXIMATE"))
    assert "PAPER BODY" in prompt and "What is the yield strength of alloy g0001?" in prompt
    assert "987.654 megapascal" in prompt and "approximate" in prompt.lower()
    assert "reported_exactly" in prompt and "sibling_risk" in prompt and "wording_changes_answer" in prompt
    assert "Do not run commands, and do not read or search any files." in prompt


def test_the_unanswerable_prompt_asks_only_whether_the_value_is_reported():
    prompt = build_judge_prompt("PAPER BODY", question(answerable=False))
    assert "no answer" in prompt and "reported_exactly" in prompt
    assert "megapascal" not in prompt


@pytest.mark.parametrize(
    ("j", "passed"),
    [
        (judgement(), True),
        (judgement(reported=False), False),
        (judgement(sibling=True), False),
        (judgement(wording=True), False),
    ],
)
def test_answerable_verdicts(j, passed):
    assert judge_verdict(question(), j)[0] is passed


@pytest.mark.parametrize(("reported", "passed"), [(False, True), (True, False)])
def test_unanswerable_verdicts(reported, passed):
    assert judge_verdict(question(answerable=False), judgement(reported=reported, sibling=True))[0] is passed


def test_a_judgement_must_fit_the_schema():
    assert validate_judgement(judgement()) == judgement()
    with pytest.raises(CheckError):
        validate_judgement(
            {"reported_exactly": "yes", "sibling_risk": False, "wording_changes_answer": False, "note": ""}
        )
    with pytest.raises(CheckError):
        validate_judgement({**judgement(), "extra": 1})
    assert set(JUDGE_SCHEMA["required"]) == {"reported_exactly", "sibling_risk", "wording_changes_answer", "note"}


def test_a_run_writes_one_line_per_question_and_a_rerun_asks_nothing(data_v2):
    calls = []
    qs = five()

    def runner(prompt, schema):
        calls.append(prompt)
        return judgement()

    first = run_judge(data_v2, runner, workers=2, questions=qs, text_of=lambda p: "TEXT")
    second = run_judge(data_v2, runner, workers=2, questions=qs, text_of=lambda p: "TEXT")

    assert first["passed"] == 5 and second["asked"] == 0 and len(calls) == 5
    lines = read_jsonl(silver_path(data_v2, JUDGE_FILE))
    assert len(lines) == 5 and all(line["question_sha256"] and line["gold_value"] == 400.0 for line in lines)


def test_a_reworded_question_is_judged_again(data_v2):
    qs = five()
    run_judge(data_v2, lambda p, s: judgement(), workers=1, questions=qs, text_of=lambda p: "TEXT")
    qs[0]["question"] = "Which yield strength did alloy g0001 reach?"

    again = run_judge(data_v2, lambda p, s: judgement(), workers=1, questions=qs, text_of=lambda p: "TEXT")

    assert again["asked"] == 1


def test_a_runner_exception_is_an_error_line_never_a_failed_question(data_v2, tmp_path):
    def broken(prompt, schema):
        raise RuntimeError("limit reached")

    out = tmp_path / "judge.jsonl"
    result = run_judge(data_v2, broken, workers=1, questions=five(), judge_path=out, text_of=lambda p: "TEXT")

    assert result["errors"] == 5 and result["failed"] == 0
    assert all(line["passed"] is None and "RuntimeError" in line["error"] for line in read_jsonl(out))


def test_only_judges_the_named_questions(data_v2):
    result = run_judge(
        data_v2, lambda p, s: judgement(), workers=1, questions=five(), text_of=lambda p: "TEXT", only={"g0003"}
    )
    assert result["asked"] == 1
