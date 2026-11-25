import copy
from itertools import pairwise
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from alloy_rag import agent
from alloy_rag.agent import (
    BUDGET_USED_UP,
    MAX_TURNS,
    NO_TOOL_CALL,
    SEARCH_TOOL,
    SUBMIT_ANSWER_TOOL,
    SYSTEM_PROMPT,
    run_agent,
)
from alloy_rag.answer import MODEL, RULES, Answer
from alloy_rag.chunking import Chunk

QUESTION = "What is the fracture strain of Al10Co25Cr8Fe15Ni36Ti6 after directional solidification, tested at 700 °C?"
HEADER = "[Paper: Precipitate Strengthened Al10Co25Cr8Fe15Ni36Ti6 | Section: 3.2. Bridgman Process]"
TEXT_1 = Chunk("doi_x::0001", "doi_x", "1. Introduction", "text", HEADER, "Strength and ductility of the alloy.")
TEXT_2 = Chunk("doi_x::0002", "doi_x", "3.2. Bridgman Process", "text", HEADER, "DS samples scattered much less.")
TABLE = Chunk(
    "doi_x::0007", "doi_x", "3.2. Bridgman Process", "table", HEADER, "Table 2. εf of DS.\n\n| 700 °C | 12.5 |"
)
# The first search uses the question's words and misses the table. The second uses the table's words and finds it.
FIRST_QUERY = "fracture strain directional solidification Al10Co25Cr8Fe15Ni36Ti6"
SECOND_QUERY = "εf DS Al10Co25Cr8Fe15Ni36Ti6"
RESULTS = {FIRST_QUERY: [TEXT_1, TEXT_2], SECOND_QUERY: [TABLE, TEXT_2]}


class FakeRetriever:
    """Returns fixed chunks for each query, and records every search it runs."""

    def __init__(self, results=None):
        self.results = RESULTS if results is None else results
        self.searches = []

    def search(self, query, k):
        self.searches.append((query, k))
        return [(chunk, 1.0) for chunk in self.results.get(query, [])][:k]


class FakeMessages:
    """Stands in for client.messages: returns or raises the given replies in order.

    It records a deep copy of every call, so a later change to the messages list cannot hide what was sent.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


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
    return SimpleNamespace(model=MODEL, stop_reason=stop_reason, content=list(blocks), usage=usage)


def search(query, k=5, call_id="toolu_search"):
    return SimpleNamespace(type="tool_use", id=call_id, name="search", input={"query": query, "k": k})


def submit(value=12.5, unit="%", cited=("doi_x::0007",), not_found=False, call_id="toolu_submit"):
    answer = {"value": value, "unit": unit, "cited_chunk_ids": list(cited), "not_found": not_found}
    return SimpleNamespace(type="tool_use", id=call_id, name="submit_answer", input=answer)


def thinking(text):
    return SimpleNamespace(type="thinking", thinking=text, signature=f"signature of {text}")


def text(words):
    return SimpleNamespace(type="text", text=words)


def last_message(call):
    return call["messages"][-1]


REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(error_class, status: int):
    return error_class("error", response=httpx.Response(status, request=REQUEST), body=None)


def two_searches_then_submit():
    return [
        reply(thinking("search the question's words"), search(FIRST_QUERY, call_id="t1"), cache_write=1200),
        reply(thinking("try the table's words"), search(SECOND_QUERY, call_id="t2"), cache_read=1200),
        reply(submit(call_id="t3"), output_tokens=60, cache_read=3000),
    ]


# --- a normal episode ---


def test_two_searches_then_submit_give_the_answer_the_union_of_retrieved_ids_and_summed_usage():
    retriever = FakeRetriever()
    result = run_agent(FakeClient(two_searches_then_submit()), QUESTION, retriever)
    assert result == {
        "value": 12.5,
        "unit": "%",
        "cited_chunk_ids": ["doi_x::0007"],
        "not_found": False,
        "dropped_cited_ids": [],
        "model": "claude-opus-5-5",
        "input_tokens": 3000,
        "output_tokens": 260,
        "cache_creation_input_tokens": 1200,
        "cache_read_input_tokens": 4200,
        "stop_reason": "tool_use",
        "error": None,
        # Every id once, in the order the searches first returned it: TEXT_2 came back twice.
        "retrieved_chunk_ids": ["doi_x::0001", "doi_x::0002", "doi_x::0007"],
        "search_queries": [FIRST_QUERY, SECOND_QUERY],
        "n_searches": 2,
        "n_turns": 3,
    }
    assert retriever.searches == [(FIRST_QUERY, 5), (SECOND_QUERY, 5)]


def test_a_search_result_is_one_text_block_per_chunk_labelled_with_its_id():
    client = FakeClient(two_searches_then_submit())
    run_agent(client, QUESTION, FakeRetriever())
    sent = last_message(client.messages.calls[1])
    assert sent == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    {"type": "text", "text": f'<excerpt id="doi_x::0001">\n{TEXT_1.index_text}\n</excerpt>'},
                    {"type": "text", "text": f'<excerpt id="doi_x::0002">\n{TEXT_2.index_text}\n</excerpt>'},
                ],
            }
        ],
    }


def test_k_defaults_to_5_and_is_capped_at_10():
    no_k = SimpleNamespace(type="tool_use", id="t1", name="search", input={"query": FIRST_QUERY})
    client = FakeClient([reply(no_k), reply(search(SECOND_QUERY, k=50, call_id="t2")), reply(submit())])
    retriever = FakeRetriever()
    run_agent(client, QUESTION, retriever)
    assert retriever.searches == [(FIRST_QUERY, 5), (SECOND_QUERY, 10)]


def test_a_search_that_finds_nothing_says_so():
    client = FakeClient([reply(search("no such words", call_id="t1")), reply(submit(None, None, (), True))])
    result = run_agent(client, QUESTION, FakeRetriever())
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result["content"] == "This search found no excerpts."
    assert result["n_searches"] == 1 and result["retrieved_chunk_ids"] == []
    assert (result["not_found"], result["value"]) == (True, None)


def test_two_searches_in_one_turn_are_answered_in_one_message_in_order():
    both = reply(search(FIRST_QUERY, call_id="t1"), search(SECOND_QUERY, call_id="t2"))
    client = FakeClient([both, reply(submit())])
    result = run_agent(client, QUESTION, FakeRetriever())
    sent = last_message(client.messages.calls[1])
    assert [block["tool_use_id"] for block in sent["content"]] == ["t1", "t2"]
    assert (result["n_searches"], result["n_turns"]) == (2, 2)


def test_a_call_to_a_tool_that_does_not_exist_gets_an_error_result():
    unknown = SimpleNamespace(type="tool_use", id="t1", name="fetch_paper", input={"doi": "10.1/x"})
    client = FakeClient([reply(unknown), reply(submit(cited=()))])
    result = run_agent(client, QUESTION, FakeRetriever())
    [tool_result] = last_message(client.messages.calls[1])["content"]
    assert tool_result == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "There is no tool called fetch_paper.",
        "is_error": True,
    }
    assert (result["value"], result["n_searches"], result["n_turns"]) == (12.5, 0, 2)


def test_more_than_5_searches_in_one_turn_run_the_first_5_and_the_rest_get_the_budget_result():
    queries = [f"query {n}" for n in range(1, 8)]
    seven = reply(*[search(query, call_id=f"t{n}") for n, query in enumerate(queries, start=1)])
    client = FakeClient([seven, reply(submit(cited=()))])
    retriever = FakeRetriever()
    result = run_agent(client, QUESTION, retriever)

    assert [query for query, _k in retriever.searches] == queries[:5]
    results = last_message(client.messages.calls[1])["content"]
    # One result for each call, in the order of the calls. The 6th and the 7th are not run.
    assert [block["tool_use_id"] for block in results] == [f"t{n}" for n in range(1, 8)]
    assert all("is_error" not in block for block in results[:5])
    assert results[5:] == [
        {"type": "tool_result", "tool_use_id": "t6", "content": BUDGET_USED_UP, "is_error": True},
        {"type": "tool_result", "tool_use_id": "t7", "content": BUDGET_USED_UP, "is_error": True},
    ]
    assert (result["n_searches"], result["search_queries"], result["n_turns"]) == (5, queries[:5], 2)


def test_a_reply_without_a_tool_call_is_asked_to_finish_with_submit_answer():
    client = FakeClient([reply(text("The value is probably 12.5 %."), stop_reason="end_turn"), reply(submit())])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert last_message(client.messages.calls[1]) == {"role": "user", "content": NO_TOOL_CALL}
    assert "submit_answer" in NO_TOOL_CALL
    # Nothing was searched, so the cited table was never returned and is dropped.
    assert result["value"] == 12.5 and result["dropped_cited_ids"] == ["doi_x::0007"]
    assert result["n_turns"] == 2


# --- the limits ---


def test_the_sixth_search_is_not_run_and_its_result_asks_for_the_answer():
    queries = [f"query {n}" for n in range(1, 7)]
    searches = [reply(search(query, call_id=f"t{n}")) for n, query in enumerate(queries, start=1)]
    client = FakeClient([*searches, reply(submit(cited=()))])
    retriever = FakeRetriever()
    result = run_agent(client, QUESTION, retriever)

    assert [query for query, _k in retriever.searches] == queries[:5]
    [budget] = last_message(client.messages.calls[6])["content"]
    assert budget == {"type": "tool_result", "tool_use_id": "t6", "content": BUDGET_USED_UP, "is_error": True}
    assert "used up" in BUDGET_USED_UP and "submit_answer" in BUDGET_USED_UP
    assert (result["n_searches"], result["search_queries"], result["n_turns"]) == (5, queries[:5], 7)
    assert result["value"] == 12.5 and result["error"] is None


def test_no_submit_within_8_turns_gives_a_null_answer_with_error_turn_limit():
    client = FakeClient([reply(search(f"query {n}", call_id=f"t{n}")) for n in range(20)])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == MAX_TURNS == 8
    assert result["error"] == "turn limit"
    assert (result["value"], result["unit"], result["cited_chunk_ids"], result["not_found"]) == (None, None, [], None)
    assert (result["n_turns"], result["n_searches"]) == (8, 5)
    assert result["input_tokens"] == 8000


def test_a_reply_cut_off_at_max_tokens_gives_a_null_answer_and_says_why():
    client = FakeClient([reply(thinking("long thought"), stop_reason="max_tokens")])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 1
    assert result["stop_reason"] == "max_tokens" and "max_tokens" in result["error"]
    assert result["value"] is None and result["not_found"] is None


def test_an_empty_reply_ends_the_question_with_a_null_answer_and_is_not_sent_back():
    # The API rejects an empty assistant message. Sending this reply back would fail with a bad request, and a bad
    # request stops the whole run.
    client = FakeClient([reply(search(FIRST_QUERY, call_id="t1")), reply(stop_reason="end_turn"), reply(submit())])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 2
    assert all(message["content"] for call in client.messages.calls for message in call["messages"])
    assert result["error"] == "empty reply"
    assert (result["value"], result["unit"], result["cited_chunk_ids"], result["not_found"]) == (None, None, [], None)
    # The empty reply is a reply: it counts as a turn, its tokens are added, and its stop_reason is kept.
    assert (result["n_turns"], result["input_tokens"], result["stop_reason"]) == (2, 2000, "end_turn")


def test_the_stop_reason_is_none_after_an_api_failure_or_at_the_turn_limit():
    # As in answer.py. The stop_reason of the last good turn would look like a normal end of the question.
    failure = status_error(anthropic.RateLimitError, 429)
    client = FakeClient([reply(search(FIRST_QUERY, call_id="t1")), failure, failure])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert result["error"].startswith("RateLimitError")
    assert (result["stop_reason"], result["n_turns"]) == (None, 1)

    looping = FakeClient([reply(search(f"query {n}", call_id=f"t{n}")) for n in range(MAX_TURNS)])
    result = run_agent(looping, QUESTION, FakeRetriever())
    assert (result["error"], result["stop_reason"]) == ("turn limit", None)


# --- validation ---


def test_a_cited_id_that_no_search_returned_is_dropped():
    replies = two_searches_then_submit()
    replies[-1] = reply(submit(cited=("doi_x::0007", "doi_x::9999", "other::0001")))
    result = run_agent(FakeClient(replies), QUESTION, FakeRetriever())
    assert result["cited_chunk_ids"] == ["doi_x::0007"]
    assert result["dropped_cited_ids"] == ["doi_x::9999", "other::0001"]
    assert result["value"] == 12.5


def test_an_invalid_submit_gets_one_corrective_tool_result_and_the_next_valid_one_is_kept():
    missing_fields = SimpleNamespace(type="tool_use", id="bad", name="submit_answer", input={"value": 12.5})
    client = FakeClient([reply(missing_fields), reply(submit(cited=()))])
    result = run_agent(client, QUESTION, FakeRetriever())

    [corrective] = last_message(client.messages.calls[1])["content"]
    assert corrective["tool_use_id"] == "bad" and corrective["is_error"] is True
    assert "submit_answer" in corrective["content"] and "not_found" in corrective["content"]
    assert (result["value"], result["unit"], result["error"]) == (12.5, "%", None)


def test_two_invalid_submits_give_a_null_answer_and_say_why():
    bad = [SimpleNamespace(type="tool_use", id=f"bad{n}", name="submit_answer", input={"value": "x"}) for n in (1, 2)]
    client = FakeClient([reply(bad[0]), reply(bad[1]), reply(submit())])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 2
    assert result["value"] is None and result["not_found"] is None
    assert result["error"].startswith("submit_answer input was invalid twice")


# --- refusals and API errors ---


def test_a_refusal_gives_a_null_answer_with_stop_reason_refusal():
    client = FakeClient([reply(search(FIRST_QUERY, call_id="t1")), reply(stop_reason="refusal")])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 2
    assert result["stop_reason"] == "refusal" and result["error"] is None
    assert (result["value"], result["unit"], result["cited_chunk_ids"], result["not_found"]) == (None, None, [], None)
    # What happened before the refusal is kept: its tokens and its search.
    assert result["input_tokens"] == 2000 and result["retrieved_chunk_ids"] == ["doi_x::0001", "doi_x::0002"]


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(request=REQUEST),
        status_error(anthropic.RateLimitError, 429),
        status_error(anthropic.InternalServerError, 529),
    ],
)
def test_a_retryable_api_error_is_retried_once_and_then_recorded(error):
    client = FakeClient([reply(search(FIRST_QUERY, call_id="t1")), error, reply(submit())])
    result = run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 3
    assert result["value"] == 12.5 and result["error"] is None
    assert result["n_turns"] == 2  # a failed call is not a turn

    result = run_agent(FakeClient([error, error]), QUESTION, FakeRetriever())
    assert result["value"] is None and result["not_found"] is None
    assert result["error"].startswith(type(error).__name__)


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.NotFoundError, 404),
    ],
)
def test_an_error_that_would_fail_every_question_stops_the_run(error):
    client = FakeClient([error, reply(submit())])
    with pytest.raises(type(error)):
        run_agent(client, QUESTION, FakeRetriever())
    assert len(client.messages.calls) == 1


# --- the history and the request ---


def test_the_history_is_append_only_and_keeps_each_reply_unchanged():
    replies = two_searches_then_submit()
    client = FakeClient(replies)
    run_agent(client, QUESTION, FakeRetriever())
    sent = [call["messages"] for call in client.messages.calls]

    assert sent[0] == [{"role": "user", "content": QUESTION}]  # the user message is the question only
    for before, after in pairwise(sent):
        assert after[: len(before)] == before
    # Each reply goes back exactly as the API returned it, thinking block included.
    assert sent[1][1] == {"role": "assistant", "content": replies[0].content}
    assert sent[2][3] == {"role": "assistant", "content": replies[1].content}
    assert sent[2][3]["content"][0].type == "thinking"


def test_the_call_uses_the_fixed_model_low_effort_strict_tools_and_no_forced_tool_choice():
    client = FakeClient(two_searches_then_submit())
    run_agent(client, QUESTION, FakeRetriever())
    for call in client.messages.calls:
        assert call["model"] == MODEL == "claude-opus-5-5"
        assert call["output_config"] == {"effort": "low"}
        assert call["max_tokens"] == 4000
        # The system prompt is one text block with a cache breakpoint. The tools come before it in the prompt, so the
        # tools and the system prompt, the same for every question, are cached together and read by later questions.
        assert call["system"] == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
        assert [tool["name"] for tool in call["tools"]] == ["search", "submit_answer"]
        assert all(tool["strict"] is True for tool in call["tools"])
        assert all(tool["input_schema"]["additionalProperties"] is False for tool in call["tools"])
        assert call.get("tool_choice", {"type": "auto"}) == {"type": "auto"}
        # The conversation is cached as it grows, so each turn reads the earlier ones at the cache-read price.
        assert call["cache_control"] == {"type": "ephemeral"}
        # No sampling settings, no thinking settings and no server-side fallback to another model.
        assert set(call) == {"model", "max_tokens", "output_config", "system", "tools", "messages", "cache_control"}


def test_the_effort_can_be_changed():
    client = FakeClient([reply(submit())])
    run_agent(client, QUESTION, FakeRetriever(), effort="medium")
    assert client.messages.calls[0]["output_config"] == {"effort": "medium"}


def test_submit_answer_has_the_fields_of_answer_and_requires_every_one():
    schema = SUBMIT_ANSWER_TOOL["input_schema"]
    assert list(schema["properties"]) == list(Answer.model_fields) == ["value", "unit", "cited_chunk_ids", "not_found"]
    assert schema["required"] == list(Answer.model_fields)
    assert schema["additionalProperties"] is False
    assert SEARCH_TOOL["input_schema"]["required"] == ["query"]


def test_the_system_prompt_has_the_answer_rules_the_search_budget_and_the_rephrasing_hint():
    # The same rules as the single-shot answer prompt, apart from its first line, which is about given excerpts.
    for rule in RULES[1:]:
        assert rule in SYSTEM_PROMPT
    assert f"at most {agent.MAX_SEARCHES} searches" in SYSTEM_PROMPT
    assert '"DS"' in SYSTEM_PROMPT and '"εf"' in SYSTEM_PROMPT
    assert "submit_answer" in SYSTEM_PROMPT
