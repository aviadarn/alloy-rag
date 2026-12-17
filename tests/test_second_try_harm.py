"""The rules and the call list of the harm test of the second try, on made-up chunks and answers."""

import json
from types import SimpleNamespace

import pytest

from alloy_rag import second_try_harm
from alloy_rag.answer import Answer
from alloy_rag.corpus_scale_answers import BudgetClient
from alloy_rag.family_names_answers import read_answers
from alloy_rag.second_try_harm import asked_again, judge, report, run


def row(qid: str, group: str, ids: str) -> dict:
    """One search row. "ab" stands for the chunks a and b."""
    base = {"qid": qid, "paper_id": qid.split("-")[0], "group": group, "can_act": True, "figure_only": False}
    base |= {"gold_chunk_ids": [] if group == "no answer" else ["a"], "answerable": group != "no answer"}
    return base | {"passed": list(ids), "hit_ctx": "a" in ids, "value_ctx": "a" in ids}


def line(qid: str, ids: str, value: float | None, **extra) -> dict:
    answer = {"value": value, "unit": None if value is None else "HV", "not_found": value is None}
    answer |= {"cited_chunk_ids": [], "stop_reason": "end_turn", "error": None, "input_tokens": 1, "output_tokens": 1}
    return {"qid": qid, "retrieved_chunk_ids": list(ids)} | answer | extra


def answers(*lines: dict) -> dict:
    return {(one["qid"], tuple(one["retrieved_chunk_ids"])): one for one in lines}


def question(qid: str, group: str) -> dict:
    """The right value is 100, or there is none."""
    fixed = {"split": "test", "source_type": "table", "figure_only": False, "qualifier": "EXACT", "gold_unit": "HV"}
    gold = None if group == "no answer" else 100.0
    fixed |= {"sibling_values": [], "source": "Table 1", "question": qid, "gold_value": gold}
    return fixed | {"qid": qid, "paper_id": qid.split("-")[0], "answerable": gold is not None}


def searched(*cases: tuple[str, str]) -> dict[str, list[dict]]:
    """Both searches of (qid, group): the chunks b and c first, and a, b and c when asked again."""
    return {"switch@10": [row(*case, "bc") for case in cases], "switch@20": [row(*case, "abc") for case in cases]}


FAILED = {"not_found": None, "error": "overloaded", "stop_reason": None}


def test_only_not_found_without_a_gain_vote_is_asked_again_and_traps_come_first():
    cases = [("p1-1", "plain"), ("p2-1", "no answer"), ("p3-1", "known"), ("p4-1", "common"), ("p5-1", "plain")]
    cases += [("p6-1", "no answer"), ("p7-1", "plain")]
    first = answers(
        line("p1-1", "bc", None),
        line("p2-1", "bc", None),
        line("p3-1", "bc", None),  # a family question: it had its second try
        line("p4-1", "bc", 100.0),
        line("p5-1", "bc", None, **FAILED),
        line("p6-1", "bc", 7.0),
    )  # p7-1 was never asked, because both searches gave the same chunks
    again = asked_again(searched(*cases), first)
    assert [(one["qid"], "".join(one["passed"])) for one in again] == [("p2-1", "abc"), ("p1-1", "abc")]


def judged(traps: list, others: list) -> dict:
    """The verdict on the values given to questions without an answer and to those of other papers. A dict is a line."""
    cases = [(f"t{n}-1", "no answer", v) for n, v in enumerate(traps)]
    cases += [(f"o{n}-1", "plain", v) for n, v in enumerate(others)]
    again = [row(qid, group, "abc") for qid, group, _ in cases]
    given = [line(q, "abc", None, **v) if isinstance(v, dict) else line(q, "abc", v) for q, _, v in cases]
    return judge(again, answers(*given), {qid: question(qid, group) for qid, group, _ in cases}, {})


def test_not_found_everywhere_is_no_harm():
    result = judged([None] * 44, [None] * 29)
    assert result["passes"] and result["others"] == {"values": 0, "right": 0}


def test_two_made_up_values_pass_and_three_fail():
    assert judged([7.0] * 2 + [None] * 42, [])["passes"]
    result = judged([7.0] * 3 + [None] * 41, [])
    assert result["rules"] == {"made-up values": False, "wrong values": True, "right values": True}
    assert not result["passes"]


def test_a_failed_call_counts_as_a_bad_value_and_a_refusal_does_not():
    result = judged([7.0, 7.0, FAILED], [])
    assert result["bad"] == {"made-up values": 3, "wrong values": 3} and not result["passes"]
    refused = {"not_found": None, "stop_reason": "refusal"}
    assert judged([7.0, 7.0, refused], [refused])["bad"] == {"made-up values": 2, "wrong values": 2}


def test_three_wrong_values_in_all_pass_and_four_fail():
    right = [100.0] * 8
    assert judged([7.0, 7.0], [*right, 5.0])["passes"]
    result = judged([7.0, 7.0], [*right, 5.0, 5.0])
    assert result["rules"] == {"made-up values": True, "wrong values": False, "right values": True}


def test_four_of_five_values_on_other_papers_must_be_right():
    assert judged([], [100.0] * 4 + [5.0])["passes"]
    result = judged([], [100.0] * 3 + [5.0])
    assert result["rules"] == {"made-up values": True, "wrong values": True, "right values": False}


def test_the_sentence_never_clears_one_option_alone():
    assert "not found at this size" in judged([None], [100.0])["outcome"]
    failed = judged([7.0] * 3, [])["outcome"]
    assert "not suggested" in failed and "untested" in failed


class FakeModel:
    """Gives 100 HV to a question of another paper, and "not found" to every other."""

    def __init__(self):
        self.asked, self.messages = [], SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        qid = prompt.split("\nQuestion: ")[-1].split("\n")[0]
        self.asked.append(qid)
        hit = qid.startswith("o")
        answer = Answer(value=100.0 if hit else None, unit="HV" if hit else None, cited_chunk_ids=[], not_found=not hit)
        usage = SimpleNamespace(
            input_tokens=10_000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        return SimpleNamespace(model="m", stop_reason="end_turn", parsed_output=answer, usage=usage)


CASES = [("o1-1", "plain"), ("t1-1", "no answer"), ("t2-1", "no answer"), ("o2-1", "common")]
BY_ID = {name: SimpleNamespace(chunk_id=name, index_text=f"text {name}", body=name, paper_id="p1") for name in "abc"}


def small_run(out, client) -> str:
    again = asked_again(searched(*CASES), answers(*(line(qid, "bc", None) for qid, _ in CASES)))
    return run(again, {qid: question(qid, group) for qid, group in CASES}, BY_ID, out, client)


def test_a_budget_stop_keeps_the_answers_and_a_restart_asks_only_the_rest(tmp_path):
    model = FakeModel()
    with pytest.raises(SystemExit, match="budget"):
        small_run(tmp_path, BudgetClient(model, 0.35))
    assert model.asked == ["t1-1", "t2-1"] and not (tmp_path / "test.json").exists()
    text = small_run(tmp_path, BudgetClient(model, 6.0))
    assert model.asked == ["t1-1", "t2-1", "o1-1", "o2-1"]
    result = json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))
    assert result["passes"] and result["others"] == {"values": 2, "right": 2}
    assert result["outcome"] in text and (tmp_path / "report.md").read_text(encoding="utf-8") == text + "\n"


def test_the_restart_counts_what_was_paid(tmp_path):
    small_run(tmp_path, FakeModel())
    tokens = {"input_tokens": 40_000, "output_tokens": 400}
    paid = second_try_harm.cost_summary([tokens])["est_usd"]
    assert second_try_harm.paid_so_far(tmp_path) == pytest.approx(paid)
    assert second_try_harm.paid_so_far(tmp_path / "new") == 0


def test_an_incomplete_run_is_not_judged():
    again = [row("t1-1", "no answer", "abc"), row("o1-1", "plain", "abc")]
    questions = {"t1-1": question("t1-1", "no answer"), "o1-1": question("o1-1", "plain")}
    text, result = report(again, answers(line("t1-1", "abc", None)), questions, {})
    assert result is None and "1 of 2" in text and "Nothing is judged" in text


def test_the_saved_answers_are_read_by_their_chunks(tmp_path):
    small_run(tmp_path, FakeModel())
    assert ("o1-1", ("a", "b", "c")) in read_answers(tmp_path / "answers.jsonl")


@pytest.fixture
def no_model(monkeypatch):
    """No test may reach the API, whatever the guards do."""

    def refuse(*args, **kwargs):
        raise AssertionError("a client was made")

    monkeypatch.setattr(second_try_harm.anthropic, "Anthropic", refuse)


def test_the_run_is_refused_without_a_committed_plan(monkeypatch, no_model, capsys):
    with pytest.raises(SystemExit):
        second_try_harm.main(["run"])
    assert "needs --prereg" in capsys.readouterr().err
    monkeypatch.setattr(second_try_harm, "blocked", lambda prereg, out: "git does not track the plan")
    with pytest.raises(SystemExit, match="run refused: git does not track"):
        second_try_harm.main(["run", "--prereg", "plan.md"])


def test_a_second_run_is_refused(monkeypatch, no_model, tmp_path):
    (tmp_path / "test.json").write_text("{}")
    monkeypatch.setattr(second_try_harm, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="one run"):
        second_try_harm.main(["run", "--prereg", "plan.md"])


@pytest.mark.parametrize("step", [["run", "--prereg", "plan.md"], ["report"]])
def test_every_step_is_refused_with_other_files_than_the_frozen_ones(step, monkeypatch, no_model, tmp_path):
    (tmp_path / "rows.json").write_text("changed")
    monkeypatch.setattr(second_try_harm, "blocked", lambda prereg, out: None)
    monkeypatch.setattr(second_try_harm, "FROZEN", {tmp_path / "rows.json": "0" * 64})
    with pytest.raises(SystemExit, match="not the files of the plan"):
        second_try_harm.main(step)
