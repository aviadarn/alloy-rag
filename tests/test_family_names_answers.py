"""The rules and the call list of the answer test, on made-up chunks and answers."""

import json
from types import SimpleNamespace

import pytest

from alloy_rag import family_names_answers
from alloy_rag.answer import Answer
from alloy_rag.chunking import chunk_paper
from alloy_rag.family_names_answers import (
    ask,
    check_contexts,
    first_calls,
    outcome,
    read_answers,
    report,
    rules,
    scored,
    second_calls,
    smoke_groups,
)


def found(qid: str, group: str, plain: str, switch: str) -> dict[str, dict]:
    """The search rows of one question. "ab" stands for the chunks a and b, and the top 20 adds one chunk."""
    base = {"qid": qid, "paper_id": qid.split("-")[0], "group": group, "can_act": True, "figure_only": False}
    base |= {"gold_chunk_ids": ["a"], "answerable": group != "no answer", "value_ctx": True}
    return {
        f"{name}@{k}": base | {"passed": [*ids, *(["z"] if k == 20 else [])], "hit_ctx": "a" in ids}
        for name, ids in (("plain", plain), ("switch", switch))
        for k in (10, 20)
    }


def together(*questions: dict[str, dict]) -> dict[str, list[dict]]:
    return {key: [question[key] for question in questions] for key in questions[0]}


def line(qid: str, ids: str, value: float | None, **extra) -> dict:
    answer = {"value": value, "unit": None if value is None else "HV", "not_found": value is None}
    answer |= {"cited_chunk_ids": [], "stop_reason": "end_turn", "error": None, "input_tokens": 1, "output_tokens": 1}
    return {"qid": qid, "retrieved_chunk_ids": list(ids)} | answer | extra


def answers(*lines: dict) -> dict:
    return {(row["qid"], tuple(row["retrieved_chunk_ids"])): row for row in lines}


def test_the_same_list_is_asked_once_and_another_order_twice():
    rows = together(found("p1-1", "known", "ab", "ab"), found("p1-2", "known", "ab", "ba"))
    assert first_calls(rows) == [("p1-1", ("a", "b")), ("p1-2", ("a", "b")), ("p1-2", ("b", "a"))]


def test_other_papers_are_asked_only_when_they_get_other_chunks():
    rows = together(found("p1-1", "plain", "ab", "ba"), found("p2-1", "common", "ab", "ac"))
    assert first_calls(rows) == [("p2-1", ("a", "b")), ("p2-1", ("a", "c"))]


def test_the_second_try_is_for_family_questions_after_not_found():
    rows = together(
        found("p1-1", "known", "bc", "ab"), found("p1-2", "new", "ab", "ab"), found("p1-3", "no answer", "ab", "ac")
    )
    given = answers(
        line("p1-1", "bc", None),
        line("p1-1", "ab", 5.0),
        line("p1-2", "ab", None, not_found=None, error="overloaded"),
        line("p1-3", "ab", None),
        line("p1-3", "ac", None),
    )
    assert second_calls(rows, given) == [("p1-1", ("b", "c", "z"))]


QUESTION = {"split": "test", "source_type": "table", "figure_only": False, "qualifier": "EXACT", "gold_unit": "HV"}
QUESTION |= {"sibling_values": [], "source": "Table 1"}


def question(qid: str, gold: float | None) -> dict:
    return QUESTION | {
        "qid": qid,
        "paper_id": qid.split("-")[0],
        "question": qid,
        "gold_value": gold,
        "answerable": gold is not None,
    }


def judged(*cases: tuple[str, str, float | None, float | None]) -> tuple[list[dict], list[dict]]:
    """Scored rows from (qid, group, the value without the switch, the value with it). The right value is 100."""
    rows = together(*(found(qid, group, "ab", "ac") for qid, group, _, _ in cases))
    asked = {qid: question(qid, None if group == "no answer" else 100.0) for qid, group, _, _ in cases}
    return tuple(
        scored(rows[f"{name}@10"], [line(case[0], ids, case[2 + n]) for case in cases], asked, {})
        for n, (name, ids) in enumerate((("plain", "ab"), ("switch", "ac")))
    )


GAIN = [(f"p{n}-{i}", "known", None, 100.0) for n in range(12) for i in range(5)]


def test_a_right_answer_for_every_question_is_a_clear_gain_without_harm():
    result = rules(*judged(*GAIN))
    assert result["gain"]["clear"] and result["gain"]["diff"] == 1
    assert result["brought"] == {"values": 60, "right": 60}
    assert result["harm_passes"]


def test_no_new_value_at_all_is_no_harm():
    result = rules(*judged(*[(qid, group, 100.0, 100.0) for qid, group, _, _ in GAIN]))
    assert result["brought"] == {"values": 0, "right": 0}
    assert result["harm_passes"] and not result["gain"]["clear"]


def test_four_of_five_new_values_must_be_right_and_a_made_up_one_counts_as_wrong():
    right = [(f"p{n}-1", "known", None, 100.0) for n in range(8)]
    made_up = [(f"p{n}-9", "no answer", None, 7.0) for n in range(2)]
    passes = rules(*judged(*right, *made_up))
    assert passes["brought"] == {"values": 10, "right": 8} and passes["harm_passes"]
    fails = rules(*judged(*right[:7], *made_up))
    assert fails["harm"]["right values"] is False and not fails["harm_passes"]


def test_three_made_up_values_more_are_harm():
    made_up = [(f"p{n}-9", "no answer", None, 7.0) for n in range(3)]
    result = rules(*judged(*GAIN, *made_up))
    assert result["harm"] == {"right values": True, "made-up values": False, "wrong values": True, "other papers": True}
    the_same_in_both = [(qid, group, 7.0, 8.0) for qid, group, _, _ in made_up]
    assert rules(*judged(*GAIN, *the_same_in_both))["harm_passes"]


def test_wrong_values_and_lost_answers_of_other_papers_are_harm_above_three():
    wrong = [(f"q{n}-1", "known", 100.0, 7.0) for n in range(4)]
    assert rules(*judged(*GAIN, *wrong[:3]))["harm_passes"]
    assert rules(*judged(*GAIN, *wrong))["harm"]["wrong values"] is False
    lost = [(f"q{n}-1", "plain", 100.0, None) for n in range(4)]
    assert rules(*judged(*GAIN, *lost[:3]))["harm_passes"]
    assert rules(*judged(*GAIN, *lost))["harm"]["other papers"] is False


def test_a_failed_call_is_neither_a_value_nor_not_found():
    rows = together(found("p1-1", "known", "ab", "ab"))
    failed = line("p1-1", "ab", None, not_found=None, error="overloaded")
    row = scored(rows["plain@10"], [failed], {"p1-1": question("p1-1", 100.0)}, {})[0]
    assert not row["correct"] and not row["wrong"] and not row["gave"] and row["error"]


def test_the_switch_is_suggested_in_one_case_only():
    cases = {
        (clear, diff, harm): outcome(clear, diff, harm)
        for clear in (True, False)
        for diff in (0.1, -0.1)
        for harm in (True, False)
    }
    assert [case for case, text in cases.items() if "suggested" in text] == [(True, 0.1, True)]
    assert "suggested" not in outcome(True, 0.005, True)


def test_every_chunk_of_a_test_paper_needs_a_context():
    chunks = chunk_paper("p1", "## Results\n\nThe hardness is 180 HV.\n")
    with pytest.raises(SystemExit, match="no context"):
        check_contexts(chunks, {"p1"})
    check_contexts(chunks, {"p2"})


class FakeModel:
    """Gives 180 HV when the passage is in the prompt, and "not found" otherwise."""

    def __init__(self, gold_id: str):
        self.prompts, self.gold_id, self.messages = [], gold_id, SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        hit = f'<excerpt id="{self.gold_id}">' in prompt
        answer = Answer(value=180.0 if hit else None, unit="HV" if hit else None, cited_chunk_ids=[], not_found=not hit)
        usage = SimpleNamespace(
            input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        return SimpleNamespace(model="m", stop_reason="end_turn", parsed_output=answer, usage=usage)


def test_answers_are_saved_one_by_one_and_not_asked_again(tmp_path):
    by_id = {name: SimpleNamespace(chunk_id=name, index_text=f"text {name}", paper_id="p1") for name in "abc"}
    questions, model = {"p1-1": question("p1-1", 180.0)}, FakeModel("a")
    path, calls = tmp_path / "answers.jsonl", [("p1-1", ("b", "c")), ("p1-1", ("a", "c"))]
    ask(model, calls[:1], questions, by_id, path)
    given = ask(model, calls, questions, by_id, path)
    assert len(model.prompts) == 2 and given == read_answers(path)
    assert [given[call]["value"] for call in calls] == [None, 180.0]
    assert "text b" in model.prompts[0] and "180" not in model.prompts[0]


def test_a_row_cut_short_is_not_compared(tmp_path):
    rows = together(found("p1-1", "known", "ab", "ac"), found("p2-1", "known", "ab", "ac"))
    questions = {qid: question(qid, 100.0) for qid in ("p1-1", "p2-1")}
    part = answers(line("p1-1", "ab", None), line("p1-1", "ac", 100.0), line("p2-1", "ab", None))
    text, result = report(rows, part, questions, {})
    assert "3 of 4" in text and result is None
    whole = part | answers(line("p2-1", "ac", 100.0))
    text, result = report(rows, whole, questions, {})
    assert result is None and "second try is incomplete" in text and "GAIN" in text
    text, result = report(rows, whole | answers(line("p1-1", "abz", 100.0), line("p2-1", "abz", None)), questions, {})
    assert result["second try"]["a"] == 0.5 and result["second try"]["b"] == 1.0
    assert result["gain"]["won"] == 2
    json.dumps(result)  # it is saved as test.json


def test_an_answer_that_both_rows_use_is_paid_once():
    rows = together(found("p1-1", "known", "ab", "ab"), found("p2-1", "known", "ab", "ab"))
    given = answers(*(line(qid, "ab", 100.0, input_tokens=250_000, output_tokens=0) for qid in ("p1-1", "p2-1")))
    text, _ = report(rows, given, {qid: question(qid, 100.0) for qid in ("p1-1", "p2-1")}, {})
    assert "All answers cost $2.00." in text and text.count("| $2.00 |") == 4


def test_the_smoke_groups_use_practice_questions_of_several_papers():
    dev = [question(f"d{n}-{i}", 100.0 if i < 3 else None) for n in range(6) for i in range(4)]
    groups = smoke_groups(dev)
    assert {name: len(questions) for name, questions in groups.items()} == {
        "known": 2,
        "new": 1,
        "no answer": 2,
        "plain": 2,
    }
    assert len({q["paper_id"] for name in ("known", "new", "plain") for q in groups[name]}) == 5


@pytest.fixture
def no_model(monkeypatch):
    """No test may reach the API, whatever the guards do."""

    def refuse(*args, **kwargs):
        raise AssertionError("a client was made")

    monkeypatch.setattr(family_names_answers.anthropic, "Anthropic", refuse)


def test_the_run_is_refused_without_a_committed_plan(monkeypatch, no_model):
    monkeypatch.setattr(family_names_answers, "blocked", lambda prereg, out: "git does not track the plan")
    with pytest.raises(SystemExit, match="run refused: git does not track"):
        family_names_answers.main(["run", "--prereg", "plan.md"])


@pytest.mark.parametrize("step", [["smoke"], ["run", "--prereg", "plan.md"], ["report"]])
def test_every_step_is_refused_with_other_files_than_the_frozen_ones(step, monkeypatch, no_model, tmp_path):
    (tmp_path / "questions.jsonl").write_text("changed")
    monkeypatch.setattr(family_names_answers, "blocked", lambda prereg, out: None)
    monkeypatch.setattr(family_names_answers, "FROZEN", {tmp_path / "questions.jsonl": "0" * 64})
    with pytest.raises(SystemExit, match="not the files of the plan"):
        family_names_answers.main(step)
