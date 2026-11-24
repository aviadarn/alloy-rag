import json
import re
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.questions import build_question_records, template_question
from alloy_rag.wording import MODEL, Wording, check_wording, cost_summary, word_question, word_questions

PROCESS = (
    "vacuum furnace melting, then gas atomization, then hot extrusion, "
    "then annealing at 800 °C for 72 h, then water quenching"
)
RECORD = {
    "composition": "CoCrFeNiMo0.2",
    "property": "fracture_strain_tension",
    "gold_value": 30.0,
    "gold_unit": "percent",
    "process_text": PROCESS,
    "conditions": "",
}
GOOD = (
    "What tensile fracture strain does CoCrFeNiMo0.2 reach after vacuum furnace melting, gas atomization, "
    "hot extrusion, annealing at 800 °C for 72 h and water quenching?"
)
BAD = GOOD.replace("CoCrFeNiMo0.2", "the Mo-containing alloy")


class FakeMessages:
    """Stands in for client.messages: returns the given replies in order and records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeMessages(replies)


def reply(question, stop_reason="end_turn"):
    parsed = Wording(question=question) if question is not None else None
    usage = SimpleNamespace(input_tokens=100, output_tokens=20)
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed, usage=usage)


# --- check_wording ---


def test_check_wording_accepts_a_good_question():
    assert check_wording(GOOD, RECORD) == []


def test_check_wording_catches_a_missing_composition():
    failures = check_wording(GOOD.replace("CoCrFeNiMo0.2", "CoCrFeNiMo"), RECORD)
    assert any("composition" in f for f in failures)


def test_check_wording_catches_a_missing_process_number():
    failures = check_wording(GOOD.replace(" for 72 h", ""), RECORD)
    assert any("72" in f for f in failures)


def test_check_wording_catches_a_leaked_gold_value():
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about 30%?"), RECORD))
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about ~30.0 %?"), RECORD))
    # One-decimal and whole-number forms of 55.6 count too.
    record = {**RECORD, "gold_value": 55.6}
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", near 56%?"), record))


def test_check_wording_allows_a_gold_value_that_the_process_needs():
    # The answer is 72, but "for 72 h" must be in the question anyway, so it is not a leak.
    assert check_wording(GOOD, {**RECORD, "gold_value": 72.0}) == []


def test_check_wording_skips_the_leak_check_for_unanswerable_questions():
    assert check_wording(GOOD, {**RECORD, "gold_value": None}) == []


def test_check_wording_catches_a_missing_question_mark():
    assert any('"?"' in f for f in check_wording(GOOD.rstrip("?") + ".", RECORD))


def test_check_wording_catches_a_question_that_is_too_long():
    long_question = GOOD.rstrip("?") + ", " + "and then more words" * 30 + "?"
    assert any("400" in f for f in check_wording(long_question, RECORD))


def test_every_template_question_passes_the_checks():
    records, _ = build_question_records(build_ground_truth(), seed=0)
    assert all(check_wording(r["question"], r) == [] for r in records)


# --- word_question with a fake client ---


def test_bad_then_good_gives_llm_wording_after_two_calls():
    client = FakeClient([reply(BAD), reply(GOOD)])
    question, wording, usage, note = word_question(client, RECORD)
    assert (question, wording) == (GOOD, "llm")
    assert len(client.messages.calls) == 2
    assert usage == {"calls": 2, "failed_calls": 0, "input_tokens": 200, "output_tokens": 40}
    assert "composition" in note
    feedback = client.messages.calls[1]["messages"][-1]
    assert feedback["role"] == "user" and "composition" in feedback["content"]


def test_bad_twice_falls_back_to_the_template():
    client = FakeClient([reply(BAD), reply(BAD)])
    question, wording, usage, note = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert usage["calls"] == 2
    assert note.startswith("failed checks")


def test_refusal_falls_back_to_the_template():
    client = FakeClient([reply(None, stop_reason="refusal")])
    question, wording, _, note = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert len(client.messages.calls) == 1
    assert note == "the model refused"


def test_call_settings_and_prompt_without_the_gold_value():
    client = FakeClient([reply(GOOD)])
    word_question(client, RECORD)
    call = client.messages.calls[0]
    assert call["model"] == MODEL == "claude-opus-5-5"
    assert call["max_tokens"] == 2000
    assert call["output_config"] == {"effort": "low"}
    assert call["output_format"] is Wording
    assert not {"temperature", "thinking", "budget_tokens"} & set(call)
    prompt = call["messages"][0]["content"]
    assert "CoCrFeNiMo0.2" in prompt
    assert PROCESS in prompt
    assert "tensile fracture strain" in prompt and "percent" in prompt
    assert not re.search(r"(?<![\d.])30(\.0)?(?![\d.])", prompt)


def test_word_questions_rewords_every_record_and_sums_the_cost():
    records = [dict(RECORD, qid=f"q{n}", question="", wording="template") for n in (1, 2)]
    client = FakeClient([reply(GOOD), reply(BAD), reply(BAD)])
    cost = word_questions(client, records)
    assert [r["wording"] for r in records] == ["llm", "template_fallback"]
    assert records[0]["question"] == GOOD
    assert records[1]["question"] == template_question(RECORD)
    assert cost["calls"] == 3
    assert (cost["input_tokens"], cost["output_tokens"]) == (300, 60)


def test_cost_summary_prices_opus_at_4_and_20_dollars_per_million_tokens():
    usages = [
        {"calls": 2, "input_tokens": 1_000_000, "output_tokens": 0},
        {"calls": 1, "input_tokens": 0, "output_tokens": 1_000_000},
    ]
    cost = cost_summary(usages)
    assert cost["calls"] == 3
    assert (cost["input_tokens"], cost["output_tokens"]) == (1_000_000, 1_000_000)
    assert cost["est_usd"] == 24.0


# --- step names ---


def test_check_wording_catches_a_dropped_step():
    # "gas atomization" is a step with no number, so only its name can protect the label.
    failures = check_wording(GOOD.replace("gas atomization, ", ""), RECORD)
    assert any("gas atomization" in f for f in failures)


def test_check_wording_catches_a_renamed_step():
    failures = check_wording(GOOD.replace("hot extrusion", "hot forging"), RECORD)
    assert any("hot extrusion" in f for f in failures)
    # Case does not matter.
    assert check_wording(GOOD.replace("hot extrusion", "Hot Extrusion"), RECORD) == []


# --- leak guard ---


def test_a_gold_value_the_process_needs_once_is_flagged_when_it_appears_twice():
    # The process has "for 72 h" once. A second 72 is the answer in the question.
    assert any(
        "answer" in f for f in check_wording(GOOD.replace("?", ", at 72 percent?"), {**RECORD, "gold_value": 72.0})
    )


def test_number_forms_are_parsed():
    record = {**RECORD, "gold_value": 1200.0}
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about 1,200 MPa?"), record))
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about 1.2e3 MPa?"), record))
    record = {**RECORD, "gold_value": 0.3}
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about .3?"), record))
    record = {**RECORD, "gold_value": 400.0}
    assert any("answer" in f for f in check_wording(GOOD.replace("?", ", about 4e2?"), record))


def test_a_small_gold_value_does_not_flag_its_rounded_neighbour():
    record = {**RECORD, "gold_value": 1.5}
    assert check_wording(GOOD.replace("?", " in 2 trials?"), record) == []
    assert any("answer" in f for f in check_wording(GOOD.replace("?", " near 1.5?"), record))


# --- failures that raise ---


def validation_error():
    # What messages.parse raises when a refusal or a max_tokens cut leaves text that is not valid JSON.
    with pytest.raises(Exception) as caught:
        Wording.model_validate_json("I cannot help with")
    return caught.value


def api_error():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


def test_a_validation_error_is_a_failed_attempt_that_is_retried():
    client = FakeClient([validation_error(), reply(GOOD)])
    question, wording, usage, note = word_question(client, RECORD)
    assert (question, wording) == (GOOD, "llm")
    assert usage["calls"] == 2
    assert note.startswith("ValidationError")


def test_validation_errors_twice_fall_back_to_the_template_and_say_why():
    client = FakeClient([validation_error(), validation_error()])
    question, wording, _, note = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert note.startswith("ValidationError")


def test_an_api_error_falls_back_to_the_template_and_says_why():
    client = FakeClient([api_error(), api_error()])
    question, wording, _, note = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert note.startswith("APIConnectionError")


def test_word_questions_stores_the_note_in_the_record():
    records = [dict(RECORD, qid="q1", question="", wording="template")]
    word_questions(FakeClient([api_error(), api_error()]), records)
    assert records[0]["wording"] == "template_fallback"
    assert records[0]["wording_note"].startswith("APIConnectionError")


def test_a_crash_in_the_middle_keeps_the_finished_questions_and_the_rerun_resumes(tmp_path):
    progress = tmp_path / "progress.jsonl"

    def fresh():
        return [dict(RECORD, qid=f"q{n}", question=f"template {n}", wording="template") for n in (1, 2, 3)]

    # The third call crashes with an error the wording code does not catch.
    first = FakeClient([reply(GOOD), reply(GOOD), RuntimeError("power cut")])
    with pytest.raises(RuntimeError):
        word_questions(first, fresh(), progress)
    saved = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    assert [item["qid"] for item in saved] == ["q1", "q2"]

    # The rerun asks the model about q3 only, and the cost still counts all three questions.
    second = FakeClient([reply(GOOD)])
    records = fresh()
    cost = word_questions(second, records, progress)
    assert len(second.messages.calls) == 1
    assert [r["wording"] for r in records] == ["llm", "llm", "llm"]
    assert cost["calls"] == 3
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 3


def test_progress_is_ignored_for_a_question_whose_template_changed(tmp_path):
    progress = tmp_path / "progress.jsonl"
    word_questions(FakeClient([reply(GOOD)]), [dict(RECORD, qid="q1", question="old", wording="template")], progress)
    client = FakeClient([reply(GOOD)])
    word_questions(client, [dict(RECORD, qid="q1", question="new", wording="template")], progress)
    assert len(client.messages.calls) == 1


# --- paid-run safety ---


def status_error(cls, code):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(message=f"error {code}", response=httpx.Response(code, request=request), body=None)


@pytest.mark.parametrize(
    ("cls", "code"),
    [
        (anthropic.AuthenticationError, 401),  # no or wrong API key
        (anthropic.PermissionDeniedError, 403),
        (anthropic.BadRequestError, 400),  # for example a spending cap or a credit balance that is too low
    ],
)
def test_errors_that_a_retry_cannot_fix_stop_the_run(cls, code):
    client = FakeClient([status_error(cls, code), reply(GOOD)])
    with pytest.raises(cls):
        word_question(client, RECORD)
    assert len(client.messages.calls) == 1


def test_a_question_whose_every_call_raised_is_not_saved_so_the_rerun_asks_again(tmp_path):
    progress = tmp_path / "progress.jsonl"
    records = [dict(RECORD, qid="q1", question="template 1", wording="template")]
    word_questions(FakeClient([api_error(), api_error()]), records, progress)
    assert records[0]["wording"] == "template_fallback"  # this run still writes the template question
    assert not progress.exists() or progress.read_text(encoding="utf-8") == ""

    client = FakeClient([reply(GOOD)])
    records = [dict(RECORD, qid="q1", question="template 1", wording="template")]
    word_questions(client, records, progress)
    assert len(client.messages.calls) == 1
    assert records[0]["wording"] == "llm"


def test_a_question_with_one_answered_call_is_saved(tmp_path):
    progress = tmp_path / "progress.jsonl"
    records = [dict(RECORD, qid="q1", question="template 1", wording="template")]
    word_questions(FakeClient([api_error(), reply(BAD)]), records, progress)
    saved = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    assert [item["wording"] for item in saved] == ["template_fallback"]


def test_a_cut_off_last_line_is_skipped_with_a_warning_and_removed(tmp_path):
    progress = tmp_path / "progress.jsonl"
    first = FakeClient([reply(GOOD)])
    word_questions(first, [dict(RECORD, qid="q1", question="template 1", wording="template")], progress)
    with progress.open("a", encoding="utf-8") as f:
        f.write('{"qid": "q2", "templ')  # a crash in the middle of writing

    client = FakeClient([reply(GOOD)])
    records = [dict(RECORD, qid=f"q{n}", question=f"template {n}", wording="template") for n in (1, 2)]
    with pytest.warns(UserWarning, match="last line"):
        word_questions(client, records, progress)
    assert len(client.messages.calls) == 1  # q1 comes from the file, q2 is asked again
    saved = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    assert [item["qid"] for item in saved] == ["q1", "q2"]
