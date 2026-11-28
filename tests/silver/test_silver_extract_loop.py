"""Tests for the extractor's agent loop (step 2 of the silver pipeline), with a fake client and no network."""

import copy
import json
import re
from itertools import pairwise
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest
from litxbench.litxalloy import papers

from alloy_rag.silver import extract
from alloy_rag.silver.extract import (
    BUDGET_USED_UP,
    EXAMPLE_PAPER_IDS,
    EXTRACT_FILE,
    INSTRUCTION,
    MAX_TURNS,
    MAX_VALIDATIONS,
    NO_TOOL_CALL,
    SUBMIT_TOOL,
    VALIDATE_TOOL,
    example_ids_for,
    run_extraction,
    run_extractor,
    system_prompt,
)
from alloy_rag.silver.ledger import OPUS_PRICES, cost_usd, read_jsonl, silver_path
from alloy_rag.silver.schema import (
    ANNOTATION_SCHEMA,
    KNOWN_PROPERTIES,
    MATERIAL_PROPERTIES,
    PROCESS_KINDS,
    STATISTICS,
    annotation_from_experiments,
    validate_annotation,
)
from alloy_rag.splits import GOLD_DEV_PAPER_IDS

PAPER = "# Precipitation in CoCrFeNiMo0.2\n\nAfter hot extrusion the yield strength was about 400 MPa (Table 2)."
EXAMPLES = ("doi_10_3390__e21050448", "doi_10_3390__e21020122")
RECORD_KEYS = [
    "model",
    "ok",
    "stop",
    "n_turns",
    "n_validations",
    "n_submits",
    "validator_errors",
    "counts",
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "cost_usd",
    "error",
]


# --- Annotations: one valid material, and changed copies of it ---


def measurement(**changes) -> dict:
    """One approximate yield strength of 400 megapascal, with the given fields changed."""
    entry = {
        "property": "yield_strength_tension",
        "value": 400,
        "qualifier": "APPROXIMATE",
        "unit": "megapascal",
        "test_temperature": 23,
        "test_temperature_unit": "degree_Celsius",
        "statistic": None,
        "percentile": None,
        "measurement_group": None,
        "source": "Table 2",
    }
    return entry | changes


def annotation(*measurements: dict) -> dict:
    """One hot extruded and water quenched material, with the given measurements."""
    event = {"temperature": None, "temperature_unit": None, "duration": None, "duration_unit": None}
    return {
        "materials": [
            {
                "name": "as_extruded",
                "composition": "CoCrFeNiMo0.2",
                "allow_unbalanced_composition": False,
                "process": [
                    {"kind": "HotExtrusion", **event, "description": "Extruded with a ratio of 6."},
                    {"kind": "WaterQuenching", **event, "description": None},
                ],
                "measurements": list(measurements),
            }
        ]
    }


VALID = annotation(measurement())
# "megapascalz" is not a unit, so the validator reports "materials[0].measurements[0].unit: cannot read ...".
BAD_UNIT = annotation(measurement(unit="megapascalz"))


# --- Fakes, as in tests/test_agent.py ---


class MidStream:
    """A scripted error that the stream raises while it is read, after it has opened, as a real stream can."""

    def __init__(self, error: BaseException):
        self.error = error


class FakeStream:
    """Stands in for the SDK's MessageStreamManager: a context manager whose final message is the scripted reply.

    A scripted error is raised when the stream opens, as the SDK raises an HTTP error status. A MidStream error is
    raised by get_final_message, as the SDK raises an error event or a dropped connection while it reads the stream.
    """

    def __init__(self, reply):
        self.reply = reply
        self.closed = False

    def __enter__(self):
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self

    def __exit__(self, *exc_info):
        self.closed = True
        return False

    def get_final_message(self):
        if isinstance(self.reply, MidStream):
            raise self.reply.error
        return self.reply


class FakeMessages:
    """Stands in for client.messages: each stream gives or raises the next of the given replies.

    It records a deep copy of every call, so a later change to the messages list cannot hide what was sent. It has
    no create method, so a request that does not stream fails.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.streams = []

    def stream(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        self.streams.append(FakeStream(self.replies.pop(0)))
        return self.streams[-1]


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeMessages(replies)


def reply(*blocks, stop_reason="tool_use", input_tokens=1000, output_tokens=100, cache_write=0, cache_read=0):
    """A reply as messages.create returns it. The API reports cache tokens as 0, or None, when nothing was cached."""
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )
    return SimpleNamespace(model="claude-opus-5-5", stop_reason=stop_reason, content=list(blocks), usage=usage)


def tool_call(name, tool_input, call_id):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def validate(tool_input, call_id="toolu_validate"):
    return tool_call("validate", copy.deepcopy(tool_input), call_id)


def submit(tool_input, call_id="toolu_submit"):
    return tool_call("submit", copy.deepcopy(tool_input), call_id)


def thinking(text):
    return SimpleNamespace(type="thinking", thinking=text, signature=f"signature of {text}")


def text(words):
    return SimpleNamespace(type="text", text=words)


def last_message(call):
    return call["messages"][-1]


def turn_cost(n_turns: int) -> float:
    """The cost of n turns of the default reply: 1000 input and 100 output tokens each."""
    return cost_usd({"input_tokens": 1000 * n_turns, "output_tokens": 100 * n_turns}, OPUS_PRICES)


REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(error_class, status: int):
    return error_class("error", response=httpx.Response(status, request=REQUEST), body=None)


def stream_error_event(error_type: str):
    """An error event inside a stream that has started, as the SDK raises it: an APIStatusError with status 200."""
    body = {"type": "error", "error": {"type": error_type, "message": "the stream failed"}}
    return anthropic.APIStatusError(str(body), response=httpx.Response(200, request=REQUEST), body=body)


def run(replies, paper=PAPER):
    client = FakeClient(replies)
    record, result = run_extractor(client, paper, EXAMPLES)
    return client, record, result


# --- A normal paper ---


def test_validate_then_submit_gives_the_annotation_counts_and_summed_cost():
    client, record, result = run(
        [
            reply(thinking("write the annotation"), validate(VALID, "t1"), cache_write=1200),
            reply(submit(VALID, "t2"), output_tokens=60, cache_read=3000),
        ]
    )
    assert result == VALID
    assert len(client.messages.calls) == 2
    assert list(record) == RECORD_KEYS
    assert record == {
        "model": "claude-opus-5-5",
        "ok": True,
        "stop": "submitted",
        "n_turns": 2,
        "n_validations": 1,
        "n_submits": 1,
        "validator_errors": [],
        "counts": {"materials": 1, "measurements": 1, "events": 2},
        "input_tokens": 2000,
        "output_tokens": 160,
        "cache_creation_input_tokens": 1200,
        "cache_read_input_tokens": 3000,
        # 2000 input tokens at $4, 160 output tokens at $20, 1200 cache writes at $5 and 3000 cache reads at $0.20,
        # per million tokens: (8000 + 3200 + 6000 + 600) / 1,000,000 = $0.0178.
        "cost_usd": pytest.approx(0.0178),
        "error": None,
    }


def test_a_valid_validate_says_so_with_the_counts():
    client, _record, _result = run([reply(validate(VALID, "t1")), reply(submit(VALID, "t2"))])
    [result] = last_message(client.messages.calls[1])["content"]
    assert result["tool_use_id"] == "t1" and "is_error" not in result
    assert (
        "valid" in result["content"] and "1 material" in result["content"] and "2 process events" in result["content"]
    )
    assert "submit" in result["content"] and result["content"].endswith("Validate calls left: 5.")


def test_a_failed_validation_sends_the_errors_back():
    client, record, result = run([reply(validate(BAD_UNIT, "t1")), reply(submit(VALID, "t2"))])
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "t1"
    assert tool_result["is_error"] is True
    assert "materials[0].measurements[0].unit" in tool_result["content"]
    assert "megapascalz" in tool_result["content"]
    assert tool_result["content"].endswith("Validate calls left: 5.")
    # One list per failed check, holding that check's errors.
    [errors] = record["validator_errors"]
    assert errors == validate_annotation(BAD_UNIT)
    assert errors[0].startswith("materials[0].measurements[0].unit:")
    assert (record["n_validations"], record["ok"], result) == (1, True, VALID)


def test_a_seventh_validate_is_not_run():
    replies = [reply(validate(BAD_UNIT, f"t{n}")) for n in range(1, 8)]
    client, record, result = run([*replies, reply(submit(VALID, "t8"))])
    assert len(client.messages.calls) == 8
    [budget] = last_message(client.messages.calls[7])["content"]
    assert budget == {"type": "tool_result", "tool_use_id": "t7", "content": BUDGET_USED_UP, "is_error": True}
    assert BUDGET_USED_UP == "The validate budget is used up (6 calls). Call submit with your final annotation."
    # The seventh call was not checked, so it left no list of errors.
    assert record["n_validations"] == MAX_VALIDATIONS == 6
    assert len(record["validator_errors"]) == 6
    assert (record["stop"], result) == ("submitted", VALID)


UNLISTED = annotation(measurement(property="volume_fraction", unit="percent", value=14, qualifier="EXACT"))
UNLISTED_ERROR = (
    "materials[0].measurements[0].property: 'volume_fraction' is not one of the allowed property names; "
    "use a listed name only if it means the same property; otherwise leave this value out"
)


def test_validate_refuses_a_property_outside_the_list():
    client, record, _result = run([reply(validate(UNLISTED, "t1")), reply(submit(VALID, "t2"))])
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result["is_error"] is True and UNLISTED_ERROR in tool_result["content"]
    assert record["validator_errors"] == [[UNLISTED_ERROR]]


def test_submit_refuses_a_property_outside_the_list():
    client, record, result = run([reply(submit(UNLISTED, "t1")), reply(submit(VALID, "t2"))])
    [refused] = last_message(client.messages.calls[1])["content"]
    assert refused["is_error"] is True and "not submitted" in refused["content"]
    assert UNLISTED_ERROR in refused["content"]
    assert (record["stop"], result) == ("submitted", VALID)


def test_an_invalid_submit_continues_and_a_valid_one_ends():
    client, record, result = run(
        [reply(submit(BAD_UNIT, "t1")), reply(submit(VALID, "t2")), reply(submit(VALID, "never sent"))]
    )
    assert len(client.messages.calls) == 2
    [refused] = last_message(client.messages.calls[1])["content"]
    assert refused["tool_use_id"] == "t1" and refused["is_error"] is True
    assert "not submitted" in refused["content"] and "materials[0].measurements[0].unit" in refused["content"]
    assert (record["n_submits"], record["n_validations"], len(record["validator_errors"])) == (2, 0, 1)
    assert (record["ok"], record["stop"], result) == (True, "submitted", VALID)


def test_a_tool_input_that_is_not_an_object_or_lacks_materials_gets_an_error_result():
    client, record, result = run(
        [
            reply(validate(["not", "an", "object"], "t1")),
            reply(validate({}, "t2")),
            reply(submit("not an object either", "t3")),
            reply(submit(VALID, "t4")),
        ]
    )
    results = [last_message(call)["content"][0] for call in client.messages.calls[1:]]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]
    assert all(r["is_error"] is True for r in results)
    assert "must be an object" in results[0]["content"] and "not a list" in results[0]["content"]
    assert "materials: is missing" in results[1]["content"]
    assert "must be an object" in results[2]["content"] and "not a string" in results[2]["content"]
    assert (record["n_validations"], record["n_submits"], len(record["validator_errors"])) == (2, 2, 3)
    assert result == VALID


def test_the_recorded_errors_are_cut_to_20_of_at_most_300_characters():
    # 25 unreadable units give 25 errors, and a 500-character qualifier gives one error longer than 300 characters.
    many = annotation(measurement(qualifier="X" * 500), *[measurement(unit="megapascalz") for _ in range(25)])
    client, record, _result = run([reply(validate(many, "t1")), reply(submit(VALID, "t2"))])
    [errors] = record["validator_errors"]
    assert len(errors) == 20 and all(len(error) <= 300 for error in errors)
    assert len(validate_annotation(many)) == 26 and len(validate_annotation(many)[0]) > 300
    # The model still gets every error, uncut.
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result["content"].count("cannot read 'megapascalz'") == 25
    assert "X" * 500 in tool_result["content"]


def test_a_call_to_a_tool_that_does_not_exist_gets_an_error_result():
    client, record, result = run([reply(tool_call("fetch_paper", {"doi": "10.1/x"}, "t1")), reply(submit(VALID))])
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result["tool_use_id"] == "t1" and tool_result["is_error"] is True
    assert "fetch_paper" in tool_result["content"]
    assert (record["n_validations"], record["n_submits"], result) == (0, 1, VALID)


def test_two_calls_in_one_reply_are_answered_in_one_message_in_order():
    both = reply(validate(BAD_UNIT, "t1"), tool_call("search", {"query": "x"}, "t2"))
    client, record, _result = run([both, reply(submit(VALID, "t3"))])
    sent = last_message(client.messages.calls[1])
    assert sent["role"] == "user"
    assert [block["tool_use_id"] for block in sent["content"]] == ["t1", "t2"]
    assert (record["n_turns"], record["n_validations"]) == (2, 1)


def test_a_reply_without_a_tool_call_is_asked_to_call_validate():
    client, record, result = run([reply(text("Here is my annotation."), stop_reason="end_turn"), reply(submit(VALID))])
    assert last_message(client.messages.calls[1]) == {"role": "user", "content": NO_TOOL_CALL}
    assert NO_TOOL_CALL == "Please call validate, or submit when the annotation passes."
    assert (record["n_turns"], result) == (2, VALID)


# --- The limits and the endings without a submit ---


def test_the_turn_limit_fails_the_paper():
    replies = [reply(validate(BAD_UNIT, f"t{n}")) for n in range(20)]
    client, record, result = run(replies)
    assert len(client.messages.calls) == MAX_TURNS == 12
    assert result is None
    assert (record["ok"], record["stop"], record["counts"]) == (False, "turn_limit", None)
    assert (record["n_turns"], record["n_validations"], record["input_tokens"]) == (12, 6, 12000)
    assert "12" in record["error"]
    assert record["cost_usd"] == pytest.approx(turn_cost(12))


def test_a_valid_submit_in_the_twelfth_reply_still_counts():
    replies = [reply(validate(BAD_UNIT, f"t{n}")) for n in range(11)]
    client, record, result = run([*replies, reply(submit(VALID, "last"))])
    assert len(client.messages.calls) == 12
    assert (record["stop"], record["n_turns"], result) == ("submitted", 12, VALID)


ENDINGS = {
    "refusal": reply(stop_reason="refusal"),
    "max_tokens": reply(thinking("a very long thought"), stop_reason="max_tokens"),
    "empty": reply(stop_reason="end_turn"),
}


@pytest.mark.parametrize(
    "reply_kind, stop", [("refusal", "refusal"), ("max_tokens", "max_tokens"), ("empty", "empty_reply")]
)
def test_endings_without_a_submit(reply_kind, stop):
    client, record, result = run([reply(validate(BAD_UNIT, "t1")), ENDINGS[reply_kind], reply(submit(VALID))])
    assert len(client.messages.calls) == 2
    assert result is None
    assert (record["ok"], record["stop"], record["counts"]) == (False, stop, None)
    # The reply that ended the paper is a turn, and its tokens are paid for.
    assert (record["n_turns"], record["input_tokens"]) == (2, 2000)
    assert record["cost_usd"] == pytest.approx(turn_cost(2))
    if stop == "refusal":
        assert record["error"] is None
    else:
        assert record["error"]
    # The API rejects an empty assistant message, so an empty reply is never sent back.
    assert all(message["content"] for call in client.messages.calls for message in call["messages"])


def test_a_retryable_error_twice_is_api_error_and_a_bad_key_raises():
    failure = status_error(anthropic.RateLimitError, 429)
    client, record, result = run([reply(validate(BAD_UNIT, "t1")), failure, failure])
    assert len(client.messages.calls) == 3
    assert result is None
    assert (record["ok"], record["stop"], record["n_turns"]) == (False, "api_error", 1)
    assert record["error"].startswith("RateLimitError")
    # The turn that got a reply is paid for, and its cost stays in the record.
    assert record["cost_usd"] == pytest.approx(turn_cost(1)) and record["cost_usd"] > 0

    bad_key = FakeClient([status_error(anthropic.AuthenticationError, 401), reply(submit(VALID))])
    with pytest.raises(anthropic.AuthenticationError):
        run_extractor(bad_key, PAPER, EXAMPLES)
    assert len(bad_key.messages.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(request=REQUEST),
        status_error(anthropic.RateLimitError, 429),
        status_error(anthropic.InternalServerError, 529),
    ],
)
def test_a_retryable_error_once_is_tried_again_with_the_same_messages(error):
    client, record, result = run([reply(validate(VALID, "t1")), error, reply(submit(VALID, "t2"))])
    assert len(client.messages.calls) == 3
    assert client.messages.calls[1]["messages"] == client.messages.calls[2]["messages"]
    assert (record["stop"], record["n_turns"], record["error"], result) == ("submitted", 2, None, VALID)


@pytest.mark.parametrize(
    "error",
    [
        stream_error_event("overloaded_error"),
        stream_error_event("api_error"),
        httpx2.ReadError("peer closed connection without sending complete message body"),
        httpx2.ReadTimeout("the read timed out"),
        # The rare failures of the SDK's stream reader (B2): a body that cannot be decoded, a 200 stream that sent
        # no event (get_final_message asserts that it has a message), and events out of order or with a bad delta.
        httpx2.DecodingError("Error -3 while decompressing data: incorrect header check"),
        AssertionError(),
        RuntimeError('Unexpected event order, got content_block_delta before "message_start"'),
        ValueError("Unexpected event type for a content block delta"),
    ],
)
def test_a_stream_that_fails_after_it_opened_is_tried_again_and_then_is_api_error(error):
    # The stream opened, so the SDK did not wrap these as API errors with a retryable status. They still got no
    # complete reply, so they are retried once, and a second failure ends the paper with stop "api_error".
    client, record, result = run([reply(validate(VALID, "t1")), MidStream(error), reply(submit(VALID, "t2"))])
    assert len(client.messages.calls) == 3
    assert (record["stop"], record["n_turns"], result) == ("submitted", 2, VALID)

    client, record, result = run([reply(validate(VALID, "t1")), MidStream(error), MidStream(error)])
    assert (record["stop"], record["n_turns"], result) == ("api_error", 1, None)
    assert record["error"].startswith(type(error).__name__)
    assert record["cost_usd"] == pytest.approx(turn_cost(1))


def test_an_error_event_of_another_type_inside_a_stream_raises():
    client = FakeClient([MidStream(stream_error_event("invalid_request_error")), reply(submit(VALID))])
    with pytest.raises(anthropic.APIStatusError):
        run_extractor(client, PAPER, EXAMPLES)
    assert len(client.messages.calls) == 1


def test_a_value_error_of_our_own_code_is_raised_and_not_retried(monkeypatch):
    # The stream errors above are caught only around the stream calls. A bug in our own code, here the validator,
    # must raise at once and never look like a stream that gave no reply.
    def broken(annotation, allowed_properties=None):
        raise ValueError("a bug in the validator")

    monkeypatch.setattr(extract, "validate_annotation", broken)
    client = FakeClient([reply(validate(VALID, "t1")), reply(submit(VALID, "t2"))])
    with pytest.raises(ValueError, match="a bug in the validator"):
        run_extractor(client, PAPER, EXAMPLES)
    assert len(client.messages.calls) == 1


def test_a_stream_that_ends_before_message_stop_is_no_reply_and_its_tools_never_run():
    # A 200 stream that stops before message_stop gives a message whose stop_reason is None (B3). Its tool calls
    # may be cut off, so they are not run, and the same request is sent again.
    partial = reply(submit(VALID, "cut"), stop_reason=None)
    client, record, result = run([reply(validate(BAD_UNIT, "t1")), partial, reply(submit(VALID, "t2"))])
    assert len(client.messages.calls) == 3
    assert client.messages.calls[1]["messages"] == client.messages.calls[2]["messages"]
    assert (record["stop"], record["n_turns"], record["n_submits"], result) == ("submitted", 2, 1, VALID)

    client, record, result = run([reply(validate(BAD_UNIT, "t1")), partial, partial])
    assert (record["stop"], record["n_turns"], record["n_submits"], record["n_validations"], result) == (
        "api_error", 1, 0, 1, None
    )  # fmt: skip
    assert "message_stop" in record["error"]
    assert record["cost_usd"] == pytest.approx(turn_cost(1))


def test_an_error_that_fails_every_paper_keeps_the_record_of_the_paid_turns():
    # Two turns were paid for, then the key stops working (B1). The error still stops the run, and it carries the
    # record of the two turns, so the driver can count their cost.
    bad_key = status_error(anthropic.AuthenticationError, 401)
    client = FakeClient([reply(validate(BAD_UNIT, "t1")), reply(validate(BAD_UNIT, "t2")), bad_key])
    with pytest.raises(anthropic.AuthenticationError) as raised:
        run_extractor(client, PAPER, EXAMPLES)
    partial = raised.value.partial_record
    assert list(partial) == RECORD_KEYS
    assert (partial["ok"], partial["stop"], partial["n_turns"], partial["n_validations"]) == (False, "api_error", 2, 2)
    assert partial["cost_usd"] == pytest.approx(turn_cost(2)) and partial["input_tokens"] == 2000
    assert partial["error"].startswith("AuthenticationError")


def test_the_driver_writes_the_partial_record_then_raises(data_v2):
    jobs = [("PMC300", PAPER), ("PMC301", PAPER)]
    bad_key = status_error(anthropic.AuthenticationError, 401)
    client = FakeClient([reply(validate(BAD_UNIT, "t1")), reply(validate(BAD_UNIT, "t2")), bad_key])

    def extractor(paper_id, text):
        return run_extractor(client, text, EXAMPLES)

    with pytest.raises(anthropic.AuthenticationError):
        run_extraction(jobs, "candidate", data_v2, 100.0, extractor)
    (line,) = read_jsonl(silver_path(data_v2, EXTRACT_FILE))
    assert (line["paper_id"], line["kind"], line["stop"], line["n_turns"]) == ("PMC300", "candidate", "api_error", 2)
    assert line["cost_usd"] == pytest.approx(turn_cost(2))

    # The cost counts for the budget of the next run, and the paper is tried again, because it got no final reply.
    client = FakeClient([reply(submit(VALID, "t3")), reply(submit(VALID, "t4"))])
    summary = run_extraction(jobs, "candidate", data_v2, 100.0, extractor)
    assert [line["paper_id"] for line in summary["new_lines"]] == ["PMC300", "PMC301"]
    assert summary["total_usd"] == pytest.approx(turn_cost(4))


def test_every_stream_is_closed():
    failure = MidStream(stream_error_event("overloaded_error"))
    client, _record, _result = run([reply(validate(VALID, "t1")), failure, reply(submit(VALID, "t2"))])
    assert [stream.closed for stream in client.messages.streams] == [True, True, True]


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.NotFoundError, 404),
    ],
)
def test_an_error_that_would_fail_every_paper_raises(error):
    client = FakeClient([reply(validate(VALID, "t1")), error, reply(submit(VALID))])
    with pytest.raises(type(error)):
        run_extractor(client, PAPER, EXAMPLES)
    assert len(client.messages.calls) == 2


# --- The request and the history ---


def test_each_request_sets_adaptive_thinking_medium_effort_and_three_cache_breakpoints():
    client, _record, _result = run(
        [reply(validate(BAD_UNIT, "t1")), reply(validate(VALID, "t2")), reply(submit(VALID))]
    )
    for call in client.messages.calls:
        assert call["model"] == "claude-opus-5-5" and call["thinking"] == {"type": "adaptive"}
        assert call["output_config"] == {"effort": "medium"} and call["cache_control"] == {"type": "ephemeral"}
        assert call["max_tokens"] == 32000
        # Breakpoint 1 is the system prompt (with the tools before it), breakpoint 2 the paper, and the top-level
        # cache_control is breakpoint 3, which moves to the end of the conversation as it grows.
        assert call["system"] == [
            {"type": "text", "text": system_prompt(EXAMPLES), "cache_control": {"type": "ephemeral"}}
        ]
        assert call["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert PAPER in call["messages"][0]["content"][0]["text"]
        assert call["tools"] == [VALIDATE_TOOL, SUBMIT_TOOL]
        assert "tool_choice" not in call and "temperature" not in call
        assert set(call) == {
            "model",
            "max_tokens",
            "thinking",
            "output_config",
            "system",
            "tools",
            "messages",
            "cache_control",
        }


def test_the_first_message_is_the_cached_paper_then_the_instruction():
    client, _record, _result = run([reply(submit(VALID))])
    assert client.messages.calls[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"<paper>\n{PAPER}\n</paper>", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]
    assert INSTRUCTION == (
        "Annotate this paper in the JSON format of the system prompt. Call validate to check your annotation, "
        "fix every error it reports, then call submit."
    )


def test_the_messages_are_append_only():
    replies = [
        reply(thinking("first draft"), validate(BAD_UNIT, "t1")),
        reply(thinking("fix the unit"), validate(VALID, "t2")),
        reply(submit(VALID, "t3")),
    ]
    client, _record, _result = run(replies)
    sent = [call["messages"] for call in client.messages.calls]
    for before, after in pairwise(sent):
        assert after[: len(before)] == before
    # Each reply goes back exactly as the API returned it, thinking block included.
    assert sent[1][1] == {"role": "assistant", "content": replies[0].content}
    assert sent[2][3] == {"role": "assistant", "content": replies[1].content}
    assert sent[2][3]["content"][0].type == "thinking"


def test_the_tools_take_the_annotation_schema_and_are_not_strict():
    for tool, name in ((VALIDATE_TOOL, "validate"), (SUBMIT_TOOL, "submit")):
        assert tool["name"] == name and tool["description"]
        assert tool["input_schema"] == ANNOTATION_SCHEMA
        assert not tool.get("strict", False)


# --- The examples and the system prompt ---


@pytest.mark.parametrize("paper_id", [*sorted(papers), "PMC100"])
def test_a_paper_is_never_its_own_example(paper_id):
    assert paper_id not in example_ids_for(paper_id) and len(set(example_ids_for(paper_id))) == 2
    assert set(example_ids_for(paper_id)) <= set(EXAMPLE_PAPER_IDS)


def test_a_candidate_gets_the_first_two_examples():
    assert example_ids_for("PMC100") == EXAMPLE_PAPER_IDS[:2] == EXAMPLES
    assert example_ids_for("doi_10_3390__e21050448") == ("doi_10_3390__e21020122", "doi_10_3390__coatings9010016")


def test_the_examples_are_dev_gold_papers():
    # The 13 test gold papers decide the calibration, so none of them may teach the extractor by example.
    assert EXAMPLE_PAPER_IDS == (
        "doi_10_3390__e21050448",
        "doi_10_3390__e21020122",
        "doi_10_3390__coatings9010016",
    )
    assert set(EXAMPLE_PAPER_IDS) <= set(GOLD_DEV_PAPER_IDS)


# An example in the prompt is written as <example paper="ID">, then its JSON, then </example>.
EXAMPLE_BLOCK = re.compile(r'<example paper="([^"]+)">\n(.*?)\n</example>', re.DOTALL)


@pytest.mark.parametrize("paper_id", EXAMPLE_PAPER_IDS)
def test_the_examples_in_the_prompt_are_valid_annotations(paper_id):
    example_ids = example_ids_for(paper_id)
    blocks = EXAMPLE_BLOCK.findall(system_prompt(example_ids))
    assert [found_id for found_id, _ in blocks] == list(example_ids)
    for found_id, example_json in blocks:
        example = json.loads(example_json)
        # Each example is the writer's JSON of the experts' annotation of that LitXBench paper.
        assert example == json.loads(json.dumps(annotation_from_experiments(papers[found_id])))
        assert validate_annotation(example) == []
        assert validate_annotation(example, allowed_properties=MATERIAL_PROPERTIES) == []


def test_the_system_prompt_is_the_same_text_every_time():
    # The prompt cache needs the same bytes on every turn and for every paper with the same examples.
    assert system_prompt(EXAMPLES) == system_prompt(tuple(EXAMPLES))
    assert system_prompt(EXAMPLES) != system_prompt(example_ids_for(EXAMPLES[0]))


def test_the_system_prompt_names_every_process_kind_property_and_statistic():
    prompt = system_prompt(EXAMPLES)
    for name in (*PROCESS_KINDS, *MATERIAL_PROPERTIES, *STATISTICS):
        assert re.search(rf"\b{name}\b", prompt), name
    # Every property note is about a property that the extractor may use.
    assert set(extract.PROPERTY_NOTES) <= set(MATERIAL_PROPERTIES)


def test_the_system_prompt_lists_only_the_allowed_property_names():
    prompt = system_prompt(EXAMPLES)
    rules = prompt.split("# Worked examples")[0]  # the examples hold expert JSON, so look at the rules only
    assert "Use only these names" in rules and "leave the value out" in rules
    assert "When no name fits, write a short name" not in rules
    for name in set(KNOWN_PROPERTIES) - set(MATERIAL_PROPERTIES):  # volume_fraction, phase_size, length
        assert not re.search(rf"  - {name}\b", rules), name


def test_the_system_prompt_states_the_three_process_rules_from_the_dev_papers():
    rules = system_prompt(EXAMPLES).split("# Worked examples")[0]
    # Milling powders together to make the alloy (e21020122).
    assert "MechanicalAlloying, not PlanetaryMilling" in rules
    # LitXBench has no other milling kind, so the rule must not point at one (final review).
    assert "Use PlanetaryMilling only for milling a powder of an alloy that already exists" in rules
    assert "the other milling kinds" not in rules
    # The melt temperature and AsCast (e21020169).
    assert "The temperature of the melt goes on the melting step" in rules
    # How the starting powder was made comes first (e21050448).
    assert "how the starting powder was made" in rules and "VacuumFurnace" in rules
    assert "feedstock" not in rules  # the spec's rule is about powder only


def test_the_system_prompt_states_the_annotation_rules():
    prompt = system_prompt(EXAMPLES)
    assert f"at most {MAX_VALIDATIONS} validate calls" in prompt
    assert "materials[2].measurements[0].unit" in prompt
    assert "allow_unbalanced_composition" in prompt and "100" in prompt
    assert "ArcMelting" in prompt and "AsCast" in prompt and "directly followed by a casting step" in prompt
    assert '"about"' in prompt and '"~"' in prompt and '"approximately"' in prompt and "APPROXIMATE" in prompt
    assert '">500 MPa"' in prompt
    assert '23 "degree_Celsius"' in prompt
    assert '"Table 2"' in prompt and "Figure N" in prompt and "exact quote" in prompt
    assert "one short sentence" in prompt


def test_the_system_prompt_states_the_unit_spelling_of_the_validator():
    prompt = system_prompt(EXAMPLES)
    assert "joined by *, / and spaces" in prompt and "** 3" in prompt and "** -1" in prompt
    assert '"second ** -1", not "1/s"' in prompt
    assert "m²" in prompt and "·" in prompt
    assert "100 characters" in prompt


def test_a_vickers_hardness_in_mpa_or_gpa_keeps_its_unit():
    # In LitXBench's units, 1 HV is 9.807 MPa. A hardness that the paper gives as 4.9 GPa, written as 4.9 HV, would
    # be wrong by about 100 times, so only a hardness given in HV is written in HV.
    prompt = system_prompt(EXAMPLES)
    words = " ".join(prompt.split())  # the prompt's words, without its line breaks
    assert (
        'When the paper gives a Vickers hardness in HV, also with a load such as HV0.5 or HV10, write "HV". When it'
        ' gives the hardness in MPa or GPa, keep that unit, for example 4.9 with "gigapascal".'
    ) in words
    assert "  - vickers_hardness: Vickers hardness, in HV or in the paper's MPa or GPa\n" in prompt
    assert "for every Vickers hardness" not in words


# Every unit that the prompt recommends. Each one must pass the validator, so the model never wastes a validate
# call on a spelling that the prompt itself gave it.
PROMPT_UNITS = [
    "megapascal",
    "gigapascal",
    "HV",
    "percent",
    "micrometer",
    "nanometer",
    "gram / centimeter ** 3",
    "megapascal * meter ** 0.5",
    "degree_Celsius",
    "kelvin",
    "hour",
    "minute",
    "second",
    "second ** -1",
    "dimensionless",
    "meter ** 2",
    "megapascal * meter",
]


@pytest.mark.parametrize("unit", PROMPT_UNITS)
def test_every_unit_the_prompt_recommends_passes_the_validator(unit):
    assert f'"{unit}"' in system_prompt(EXAMPLES)
    assert validate_annotation(annotation(measurement(unit=unit))) == []


@pytest.mark.parametrize("unit", ["1/s", "m²", "MPa·m", "HV0.5"])
def test_the_spellings_the_prompt_forbids_are_refused_by_the_validator(unit):
    [error] = validate_annotation(annotation(measurement(unit=unit)))
    assert error.startswith("materials[0].measurements[0].unit:")
