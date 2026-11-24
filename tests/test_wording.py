import re
from types import SimpleNamespace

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
        return self.replies.pop(0)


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
    question, wording, usage = word_question(client, RECORD)
    assert (question, wording) == (GOOD, "llm")
    assert len(client.messages.calls) == 2
    assert usage == {"calls": 2, "input_tokens": 200, "output_tokens": 40}
    feedback = client.messages.calls[1]["messages"][-1]
    assert feedback["role"] == "user" and "composition" in feedback["content"]


def test_bad_twice_falls_back_to_the_template():
    client = FakeClient([reply(BAD), reply(BAD)])
    question, wording, usage = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert usage["calls"] == 2


def test_refusal_falls_back_to_the_template():
    client = FakeClient([reply(None, stop_reason="refusal")])
    question, wording, _ = word_question(client, RECORD)
    assert (question, wording) == (template_question(RECORD), "template_fallback")
    assert len(client.messages.calls) == 1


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
    records = [dict(RECORD, question="", wording="template"), dict(RECORD, question="", wording="template")]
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
