from types import SimpleNamespace

import anthropic
import httpx
import pytest

from alloy_rag.answer import (
    MODEL,
    Answer,
    answer_fields,
    answer_question,
    build_prompt,
    describe_error,
    is_retryable,
    null_record,
)
from alloy_rag.chunking import Chunk

QUESTION = "What is the ultimate tensile strength of Al10Co25Cr8Fe15Ni36Ti6 after annealing at 900 °C for 50 h?"
HEADER = "[Paper: Precipitate Strengthened Al10Co25Cr8Fe15Ni36Ti6 | Section: 3.2. Bridgman Process]"
CHUNKS = [
    Chunk("doi_x::0007", "doi_x", "3.2. Bridgman Process", "table", HEADER, "Table 2. UTS.\n\n| 700 °C | 840 ± 1 |"),
    Chunk("doi_x::0008", "doi_x", "3.2. Bridgman Process", "text", HEADER, "DS samples scattered much less."),
]
GOOD = Answer(value=840.0, unit="MPa", cited_chunk_ids=["doi_x::0007"], not_found=False)


class FakeMessages:
    """Stands in for client.messages: returns or raises the given replies in order, and records every call."""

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


def reply(
    answer: Answer | None, stop_reason: str = "end_turn", cache_write: int | None = 0, cache_read: int | None = 0
):
    """A reply as messages.parse returns it. The API reports cache tokens as 0, or None, when nothing was cached."""
    usage = SimpleNamespace(
        input_tokens=3000, output_tokens=40, cache_creation_input_tokens=cache_write, cache_read_input_tokens=cache_read
    )
    return SimpleNamespace(model=MODEL, stop_reason=stop_reason, parsed_output=answer, usage=usage)


def validation_error():
    """What messages.parse raises when the reply text is not valid JSON, for example a reply cut off mid-answer."""
    with pytest.raises(Exception) as caught:
        Answer.model_validate_json('{"value": 84')
    return caught.value


REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(error_class, status: int):
    return error_class("error", response=httpx.Response(status, request=REQUEST), body=None)


# --- the prompt ---


def test_the_prompt_labels_every_chunk_with_its_id_and_shows_its_index_text():
    prompt = build_prompt(QUESTION, CHUNKS)
    assert QUESTION in prompt
    for chunk in CHUNKS:
        assert f'<excerpt id="{chunk.chunk_id}">\n{chunk.index_text}\n</excerpt>' in prompt
    # The excerpts come first and the question after them.
    assert prompt.index(CHUNKS[-1].chunk_id) < prompt.index(QUESTION)


def test_the_prompt_with_excerpts_stays_byte_for_byte_the_same():
    # Earlier runs used exactly this prompt. A change would make their answers incomparable with new ones.
    one_chunk = [Chunk("doi_x::0007", "doi_x", "S", "table", "[Paper: P | Section: S]", "Table 2. UTS.\n\n| 840 ± 1 |")]
    assert build_prompt("What is X?", one_chunk) == (
        "Below are excerpts from scientific papers about alloys. Each one starts with its paper and section.\n"
        "\n"
        '<excerpt id="doi_x::0007">\n'
        "[Paper: P | Section: S]\n"
        "Table 2. UTS.\n"
        "\n"
        "| 840 ± 1 |\n"
        "</excerpt>\n"
        "\n"
        "Question: What is X?\n"
        "\n"
        "Answer from these excerpts only.\n"
        "- The value must be for exactly the alloy, processing history and test conditions in the question.\n"
        "  A value for another alloy, another processing state or another test temperature is not the answer.\n"
        "- Give the value as one number, with its unit as the paper writes it (for example MPa, GPa, HV or %).\n"
        "  For a value with an uncertainty, such as 840 ± 1, give the central value.\n"
        "- In cited_chunk_ids, list the ids of the excerpts that hold the value.\n"
        "- If the excerpts do not give this value, set not_found to true, value and unit to null, and cite nothing."
    )


def test_with_no_chunks_the_prompt_is_closed_book():
    prompt = build_prompt(QUESTION, [])
    assert "<excerpt" not in prompt and "excerpts" not in prompt
    assert f"Question: {QUESTION}" in prompt
    assert "Answer from your own knowledge if you can; otherwise set not_found" in prompt
    assert "cited_chunk_ids must be empty" in prompt
    # The rules about the value itself are the same as with excerpts.
    assert "The value must be for exactly the alloy, processing history and test conditions" in prompt
    assert "give the central value" in prompt


def test_a_closed_book_answer_can_cite_nothing():
    invented = GOOD.model_copy(update={"cited_chunk_ids": ["doi_x::0007"]})
    result = answer_question(FakeClient([reply(invented)]), QUESTION, [])
    assert result["cited_chunk_ids"] == []
    assert result["dropped_cited_ids"] == ["doi_x::0007"]
    assert result["value"] == 840.0


# --- prompt caching (D17, the whole-paper row) ---

QUESTION_2 = "What is the yield strength of Al10Co25Cr8Fe15Ni36Ti6 after annealing at 900 °C for 50 h?"


def test_without_caching_the_request_is_the_plain_prompt_as_before():
    client = FakeClient([reply(GOOD), reply(GOOD)])
    answer_question(client, QUESTION, CHUNKS)
    answer_question(client, QUESTION, CHUNKS, cache_excerpts=False)
    for call in client.messages.calls:
        # One string, byte for byte the prompt that test_the_prompt_with_excerpts_stays_byte_for_byte_the_same pins.
        assert call["messages"] == [{"role": "user", "content": build_prompt(QUESTION, CHUNKS)}]
        assert "cache_control" not in repr(call)


def test_with_caching_the_excerpts_are_a_cached_block_and_the_question_a_second_block():
    client = FakeClient([reply(GOOD)])
    answer_question(client, QUESTION, CHUNKS, cache_excerpts=True)
    [message] = client.messages.calls[0]["messages"]
    excerpts, question = message["content"]

    assert message["role"] == "user"
    assert excerpts["type"] == "text" and excerpts["cache_control"] == {"type": "ephemeral"}
    assert all(f'<excerpt id="{chunk.chunk_id}">' in excerpts["text"] for chunk in CHUNKS)
    assert QUESTION not in excerpts["text"]
    assert question == {"type": "text", "text": question["text"]}  # no cache_control on the question
    assert (
        question["text"].startswith(f"Question: {QUESTION}") and "Answer from these excerpts only." in question["text"]
    )
    # The same words as the plain prompt, cut in two at the blank line before the question.
    assert excerpts["text"] + "\n\n" + question["text"] == build_prompt(QUESTION, CHUNKS)


def test_two_questions_about_the_same_chunks_send_the_same_cached_block():
    # The cache is a prefix match, so the excerpt block must be byte-identical for the second question to read it.
    client = FakeClient([reply(GOOD), reply(GOOD)])
    answer_question(client, QUESTION, CHUNKS, cache_excerpts=True)
    answer_question(client, QUESTION_2, CHUNKS, cache_excerpts=True)
    first, second = (call["messages"][0]["content"] for call in client.messages.calls)
    assert first[0] == second[0]
    assert first[1] != second[1]


def test_cache_tokens_are_recorded_and_summed_over_both_attempts():
    client = FakeClient([reply(None, "max_tokens", cache_write=6000), reply(GOOD, cache_read=6000)])
    result = answer_question(client, QUESTION, CHUNKS, cache_excerpts=True)
    assert (result["cache_creation_input_tokens"], result["cache_read_input_tokens"]) == (6000, 6000)
    assert result["input_tokens"] == 6000 and result["value"] == 840.0


def test_cache_tokens_that_the_api_leaves_empty_count_as_zero():
    result = answer_question(FakeClient([reply(GOOD, cache_write=None, cache_read=None)]), QUESTION, CHUNKS)
    assert (result["cache_creation_input_tokens"], result["cache_read_input_tokens"]) == (0, 0)


# --- a good answer ---


def test_a_good_parse_gives_the_answer_the_model_and_the_tokens():
    client = FakeClient([reply(GOOD)])
    result = answer_question(client, QUESTION, CHUNKS)
    assert result == {
        "value": 840.0,
        "unit": "MPa",
        "cited_chunk_ids": ["doi_x::0007"],
        "not_found": False,
        "dropped_cited_ids": [],
        "model": "claude-opus-5-5",
        "input_tokens": 3000,
        "output_tokens": 40,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "stop_reason": "end_turn",
        "error": None,
    }


def test_the_call_uses_the_fixed_model_structured_output_and_the_given_effort():
    client = FakeClient([reply(GOOD), reply(GOOD)])
    answer_question(client, QUESTION, CHUNKS)
    answer_question(client, QUESTION, CHUNKS, effort="medium")
    low, medium = client.messages.calls
    assert low["model"] == MODEL == "claude-opus-5-5"
    assert low["max_tokens"] == 2000
    assert low["output_format"] is Answer
    assert low["output_config"] == {"effort": "low"}
    assert medium["output_config"] == {"effort": "medium"}
    assert low["messages"] == [{"role": "user", "content": build_prompt(QUESTION, CHUNKS)}]
    # No sampling or thinking settings, and no server-side fallback to another model.
    assert set(low) == {"model", "max_tokens", "output_format", "output_config", "messages"}


def test_a_not_found_answer_is_kept_as_the_model_gave_it():
    nothing = Answer(value=None, unit=None, cited_chunk_ids=[], not_found=True)
    result = answer_question(FakeClient([reply(nothing)]), QUESTION, CHUNKS)
    assert (result["value"], result["not_found"], result["error"]) == (None, True, None)


def test_a_cited_id_that_was_not_given_is_dropped_and_recorded():
    invented = GOOD.model_copy(update={"cited_chunk_ids": ["doi_x::0007", "doi_x::9999", "other::0001"]})
    result = answer_question(FakeClient([reply(invented)]), QUESTION, CHUNKS)
    assert result["cited_chunk_ids"] == ["doi_x::0007"]
    assert result["dropped_cited_ids"] == ["doi_x::9999", "other::0001"]
    assert result["value"] == 840.0


# --- refusals and failures ---


def test_a_refusal_gives_a_null_answer_with_stop_reason_refusal_and_no_retry():
    client = FakeClient([reply(None, stop_reason="refusal")])
    result = answer_question(client, QUESTION, CHUNKS)
    assert len(client.messages.calls) == 1
    assert result["stop_reason"] == "refusal"
    assert (result["value"], result["unit"], result["cited_chunk_ids"], result["not_found"]) == (None, None, [], None)
    assert result["error"] is None
    assert result["input_tokens"] == 3000


def test_a_validation_error_is_retried_once_and_the_second_answer_is_kept():
    client = FakeClient([validation_error(), reply(GOOD)])
    result = answer_question(client, QUESTION, CHUNKS)
    assert len(client.messages.calls) == 2
    assert result["value"] == 840.0
    assert result["error"] is None


def test_two_validation_errors_give_a_null_answer_and_say_why():
    client = FakeClient([validation_error(), validation_error()])
    result = answer_question(client, QUESTION, CHUNKS)
    assert len(client.messages.calls) == 2
    assert result["value"] is None and result["not_found"] is None
    assert result["error"].startswith("ValidationError")
    assert result["stop_reason"] is None


def test_a_reply_with_no_answer_in_it_is_retried_then_recorded():
    # With thinking on, a reply can stop at max_tokens before any text, so parse finds nothing to validate.
    client = FakeClient([reply(None, stop_reason="max_tokens"), reply(None, stop_reason="max_tokens")])
    result = answer_question(client, QUESTION, CHUNKS)
    assert len(client.messages.calls) == 2
    assert result["value"] is None
    assert result["stop_reason"] == "max_tokens"
    assert "max_tokens" in result["error"]
    assert result["input_tokens"] == 6000


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(request=REQUEST),
        status_error(anthropic.RateLimitError, 429),
        status_error(anthropic.InternalServerError, 529),
    ],
)
def test_a_retryable_api_error_is_retried_once_and_then_recorded(error):
    assert answer_question(FakeClient([error, reply(GOOD)]), QUESTION, CHUNKS)["value"] == 840.0

    result = answer_question(FakeClient([error, error]), QUESTION, CHUNKS)
    assert result["value"] is None
    assert result["error"].startswith(type(error).__name__)


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.NotFoundError, 404),  # a wrong model name would fail every question too
    ],
)
def test_an_error_that_would_fail_every_question_stops_the_run(error):
    client = FakeClient([error, reply(GOOD)])
    with pytest.raises(type(error)):
        answer_question(client, QUESTION, CHUNKS)
    assert len(client.messages.calls) == 1


# --- the helpers that agent.py and contextualize.py share ---


def test_a_null_record_has_no_answer_and_no_tokens():
    record = null_record()
    assert (record["value"], record["unit"], record["cited_chunk_ids"], record["not_found"]) == (None, None, [], None)
    assert record["model"] == MODEL and record["input_tokens"] == 0 and record["error"] is None
    record["cited_chunk_ids"].append("x")
    assert null_record()["cited_chunk_ids"] == []  # each call gives a fresh record


def test_answer_fields_keep_only_the_cited_ids_that_were_given():
    cited = Answer(value=840.0, unit="MPa", cited_chunk_ids=["doi_x::0007", "doi_x::9999"], not_found=False)
    assert answer_fields(cited, CHUNKS) == {
        "value": 840.0,
        "unit": "MPa",
        "cited_chunk_ids": ["doi_x::0007"],
        "not_found": False,
        "dropped_cited_ids": ["doi_x::9999"],
    }


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (anthropic.APIConnectionError(request=REQUEST), True),
        (anthropic.APITimeoutError(request=REQUEST), True),
        (status_error(anthropic.ConflictError, 409), True),
        (status_error(anthropic.RateLimitError, 429), True),
        (status_error(anthropic.InternalServerError, 500), True),
        (status_error(anthropic.InternalServerError, 529), True),
        (status_error(anthropic.BadRequestError, 400), False),
        (status_error(anthropic.AuthenticationError, 401), False),
        (status_error(anthropic.NotFoundError, 404), False),
    ],
)
def test_is_retryable_says_which_errors_may_pass_on_a_second_try(error, retryable):
    assert is_retryable(error) is retryable


def test_describe_error_gives_the_error_class_and_its_text_on_one_short_line():
    assert describe_error(ValueError("bad\n   input")) == "ValueError: bad input"
    assert len(describe_error(ValueError("x" * 1000))) == 300
