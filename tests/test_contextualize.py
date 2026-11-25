import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from alloy_rag import answer, contextualize
from alloy_rag.chunking import Chunk, corpus_hash, load_corpus
from alloy_rag.contextualize import (
    body_sha,
    build_messages,
    context_for_chunk,
    contexts_path,
    cost_usd,
    generate_contexts,
    load_contexts,
    matching_contexts,
    with_contexts,
)

MODEL = "claude-haiku-5-5"
PAPER = "## Microstructure of CoCrFeNi\n\nWe annealed the alloy.\n\nTable 1. Yield strength.\n\n| 700 | 840 |"
HEADER = "[Paper: Microstructure of CoCrFeNi | Section: 3. Results]"
CHUNK = Chunk("doi_x::0000", "doi_x", "3. Results", "table", HEADER, "Table 1. Yield strength.\n\n| 700 | 840 |")


def reply(text="This chunk gives the yield strength of CoCrFeNi.", stop_reason="end_turn", created=0, read=0):
    usage = SimpleNamespace(
        input_tokens=50, output_tokens=20, cache_creation_input_tokens=created, cache_read_input_tokens=read
    )
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason, usage=usage)


class FakeMessages:
    """Stands in for client.messages: returns or raises the given replies in order, and records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.replies.pop(0) if self.replies else reply()
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, replies=()):
        self.messages = FakeMessages(replies)


REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(error_class, status: int, message: str = "error"):
    return error_class(message, response=httpx.Response(status, request=REQUEST), body=None)


def write_corpus(data_dir, papers: dict[str, str]):
    gold = data_dir / "papers" / "gold"
    (data_dir / "papers" / "distractors").mkdir(parents=True)
    gold.mkdir(parents=True)
    for name, text in papers.items():
        (gold / f"{name}.md").write_text(text, encoding="utf-8")


def two_paper_corpus(data_dir):
    write_corpus(
        data_dir,
        {
            "doi_a": "## Paper A\n\n## 1. One\n\nFirst text.\n\n## 2. Two\n\nSecond text.",
            "doi_b": "## Paper B\n\nOnly text.",
        },
    )


# --- the prompt ---


def test_build_messages_caches_the_whole_paper_and_not_the_chunk_block():
    (message,) = build_messages(PAPER, CHUNK)
    first, second = message["content"]
    assert message["role"] == "user"
    assert first == {
        "type": "text",
        "text": f"<document>\n{PAPER}\n</document>",
        "cache_control": {"type": "ephemeral"},
    }
    assert "cache_control" not in second
    assert f"<chunk>\n{CHUNK.body}\n</chunk>" in second["text"]
    assert "Answer only with the context and nothing else." in second["text"]
    assert "Name the alloy, the processing state and the property" in second["text"]


# --- the call ---


def test_the_call_has_exactly_the_agreed_keywords():
    client = FakeClient([reply()])
    context_for_chunk(client, PAPER, CHUNK, MODEL)
    (call,) = client.messages.calls
    assert call == {
        "model": MODEL,
        "max_tokens": 300,
        "thinking": {"type": "disabled"},
        "output_config": {"effort": "low"},
        "messages": build_messages(PAPER, CHUNK),
    }
    assert "temperature" not in call


def test_the_result_holds_the_text_and_the_usage():
    result = context_for_chunk(FakeClient([reply("  Context.  ", created=900, read=0)]), PAPER, CHUNK, MODEL)
    assert result == {
        "chunk_id": "doi_x::0000",
        "context": "Context.",
        "model": MODEL,
        "input_tokens": 50,
        "output_tokens": 20,
        "cache_creation_input_tokens": 900,
        "cache_read_input_tokens": 0,
        "stop_reason": "end_turn",
        "error": None,
        "thinking": "disabled",
        "body_sha": hashlib.sha256(CHUNK.body.encode("utf-8")).hexdigest()[:12],
    }


def test_every_row_records_the_hash_of_the_body_it_was_written_for():
    failed = context_for_chunk(FakeClient([status_error(anthropic.InternalServerError, 500)] * 2), PAPER, CHUNK, MODEL)
    assert failed["body_sha"] == body_sha(CHUNK.body)
    assert len(body_sha(CHUNK.body)) == 12
    assert body_sha(CHUNK.body + " ") != body_sha(CHUNK.body)


def test_a_refusal_gives_an_empty_context_and_records_the_reason():
    result = context_for_chunk(FakeClient([reply("I cannot help.", stop_reason="refusal")]), PAPER, CHUNK, MODEL)
    assert result["context"] == ""
    assert result["stop_reason"] == "refusal"
    assert "refusal" in result["error"]


def test_a_retryable_error_is_retried_once():
    client = FakeClient([status_error(anthropic.RateLimitError, 429), reply("Fine.")])
    result = context_for_chunk(client, PAPER, CHUNK, MODEL)
    assert result["context"] == "Fine."
    assert len(client.messages.calls) == 2


def test_contextualize_uses_the_retry_rule_and_error_text_of_the_answer_step():
    # contextualize.py had its own copies of these two helpers. The copies were identical, so they were replaced.
    assert contextualize.is_retryable is answer.is_retryable
    assert contextualize.describe_error is answer.describe_error


def test_a_retryable_error_twice_is_recorded_not_raised():
    error = anthropic.APIConnectionError(request=REQUEST)
    client = FakeClient([error, error])
    result = context_for_chunk(client, PAPER, CHUNK, MODEL)
    assert result["context"] == ""
    assert result["error"].startswith("APIConnectionError")
    assert len(client.messages.calls) == 2


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.NotFoundError, 404),
    ],
)
def test_an_error_that_would_fail_every_chunk_is_raised(error):
    client = FakeClient([error])
    with pytest.raises(type(error)):
        context_for_chunk(client, PAPER, CHUNK, MODEL)
    assert len(client.messages.calls) == 1


THINKING_REJECTED = "thinking: disabled is not allowed for this model"


def thinking_rejected():
    return status_error(anthropic.BadRequestError, 400, THINKING_REJECTED)


def test_a_rejected_thinking_setting_falls_back_to_default_thinking_with_low_effort():
    client = FakeClient([thinking_rejected(), reply("Fine.")])
    result = context_for_chunk(client, PAPER, CHUNK, MODEL)
    first, second = client.messages.calls
    assert "thinking" in first
    assert "thinking" not in second
    assert second["output_config"] == {"effort": "low"}
    assert first["max_tokens"] == 300
    assert second["max_tokens"] == 1024
    assert result["context"] == "Fine."
    assert result["thinking"] == "default"


def test_a_bad_request_that_the_fallback_does_not_fix_is_raised():
    error = status_error(anthropic.BadRequestError, 400, "Thinking is not allowed")
    with pytest.raises(anthropic.BadRequestError):
        context_for_chunk(FakeClient([error, error]), PAPER, CHUNK, MODEL)


def test_a_capitalised_thinking_in_the_first_bad_request_also_switches_the_mode():
    error = status_error(anthropic.BadRequestError, 400, "Thinking: disabled is not supported by this model")
    client = FakeClient([error, reply("Fine.")])
    result = context_for_chunk(client, PAPER, CHUNK, MODEL)
    assert len(client.messages.calls) == 2
    assert "thinking" not in client.messages.calls[1]
    assert (result["context"], result["thinking"]) == ("Fine.", "default")


def test_a_bad_request_that_is_not_about_thinking_is_raised_at_once():
    client = FakeClient([status_error(anthropic.BadRequestError, 400, "prompt is too long")])
    with pytest.raises(anthropic.BadRequestError):
        context_for_chunk(client, PAPER, CHUNK, MODEL)
    assert len(client.messages.calls) == 1


def test_an_empty_max_tokens_reply_is_a_failed_attempt():
    result = context_for_chunk(FakeClient([reply("", stop_reason="max_tokens")]), PAPER, CHUNK, MODEL)
    assert result["context"] == ""
    assert result["stop_reason"] is None
    assert "max_tokens" in result["error"]


def test_an_empty_end_turn_reply_keeps_its_stop_reason():
    result = context_for_chunk(FakeClient([reply("", stop_reason="end_turn")]), PAPER, CHUNK, MODEL)
    assert result["stop_reason"] == "end_turn"
    assert result["error"]


# --- the run ---


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_generate_contexts_writes_one_line_per_chunk_in_order_and_sums_the_totals(tmp_path):
    two_paper_corpus(tmp_path)
    out = tmp_path / "out.jsonl"
    client = FakeClient([reply(created=1000), reply(read=1000), reply(created=500)])

    totals = generate_contexts(client, tmp_path, out, MODEL)

    assert [row["chunk_id"] for row in lines(out)] == ["doi_a::0000", "doi_a::0001", "doi_b::0000"]
    assert totals["calls"] == 3
    assert totals["input_tokens"] == 150
    assert totals["output_tokens"] == 60
    assert totals["cache_creation_input_tokens"] == 1500
    assert totals["cache_read_input_tokens"] == 1000
    assert totals["est_usd"] == round(cost_usd(150, 60, 1500, 1000), 4)
    # Each call holds the whole paper of its chunk.
    assert "First text." in client.messages.calls[0]["messages"][0]["content"][0]["text"]
    assert "Only text." in client.messages.calls[2]["messages"][0]["content"][0]["text"]


def test_a_rerun_skips_the_chunks_that_are_done_without_an_api_call(tmp_path):
    two_paper_corpus(tmp_path)
    out = tmp_path / "out.jsonl"
    generate_contexts(FakeClient(), tmp_path, out, MODEL, limit=2)
    assert len(lines(out)) == 2

    client = FakeClient()
    totals = generate_contexts(client, tmp_path, out, MODEL)

    assert len(client.messages.calls) == 1
    assert totals["calls"] == 1
    assert len(lines(out)) == 3


def test_a_cut_off_last_line_is_skipped_with_a_warning_and_asked_again(tmp_path):
    two_paper_corpus(tmp_path)
    out = tmp_path / "out.jsonl"
    generate_contexts(FakeClient(), tmp_path, out, MODEL)
    out.write_text(out.read_text(encoding="utf-8")[:-30], encoding="utf-8")

    client = FakeClient()
    with pytest.warns(UserWarning, match="cut-off"):
        generate_contexts(client, tmp_path, out, MODEL)

    assert [call["messages"][0]["content"][1]["text"].count("Only text.") for call in client.messages.calls] == [1]
    assert [row["chunk_id"] for row in lines(out)] == ["doi_a::0000", "doi_a::0001", "doi_b::0000"]


def test_the_limit_handles_only_the_first_chunks(tmp_path):
    two_paper_corpus(tmp_path)
    client = FakeClient()
    totals = generate_contexts(client, tmp_path, tmp_path / "out.jsonl", MODEL, limit=1)
    assert totals["calls"] == 1


def test_once_the_thinking_setting_is_rejected_later_chunks_do_not_send_it(tmp_path):
    two_paper_corpus(tmp_path)
    client = FakeClient([thinking_rejected()])
    generate_contexts(client, tmp_path, tmp_path / "out.jsonl", MODEL)
    assert ["thinking" in call for call in client.messages.calls] == [True, False, False, False]


def test_a_failed_attempt_is_asked_again_but_a_refusal_or_empty_end_turn_is_not(tmp_path):
    two_paper_corpus(tmp_path)
    out = tmp_path / "out.jsonl"
    # doi_a::0000 hit max_tokens with no text, doi_a::0001 was refused, doi_b::0000 was an empty end_turn.
    client = FakeClient([reply("", stop_reason="max_tokens"), reply("No.", stop_reason="refusal"), reply("")])
    totals = generate_contexts(client, tmp_path, out, MODEL)
    assert totals["empty_contexts"] == 3

    client = FakeClient([reply("Now fine.")])
    totals = generate_contexts(client, tmp_path, out, MODEL)

    assert [call["messages"][0]["content"][1]["text"].count("First text.") for call in client.messages.calls] == [1]
    assert totals["calls"] == 1


def test_the_totals_count_empty_contexts_and_modes(tmp_path):
    two_paper_corpus(tmp_path)
    client = FakeClient([thinking_rejected(), reply("A."), reply(""), reply("C.")])
    totals = generate_contexts(client, tmp_path, tmp_path / "out.jsonl", MODEL)
    assert totals["empty_contexts"] == 1
    assert totals["mode_counts"] == {"default": 3}


def test_a_chunk_that_failed_and_then_succeeded_is_not_counted_as_empty(tmp_path):
    two_paper_corpus(tmp_path)
    out = tmp_path / "out.jsonl"
    # doi_a::0000 hits max_tokens with no text, a failed attempt that a rerun asks again.
    first = generate_contexts(
        FakeClient([reply("", stop_reason="max_tokens"), reply("B."), reply("C.")]), tmp_path, out
    )
    assert first["empty_contexts"] == 1

    totals = generate_contexts(FakeClient([reply("Now fine.")]), tmp_path, out)

    # The file holds 4 lines, one of them empty, but each chunk's latest line has a context.
    assert len(lines(out)) == 4
    assert totals["empty_contexts"] == 0
    assert totals["mode_counts"] == {"disabled": 3}


def test_load_contexts_maps_chunk_id_to_context(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"chunk_id": "a::0000", "context": "One."})
        + "\n"
        + json.dumps({"chunk_id": "a::0001", "context": ""})
        + "\n",
        encoding="utf-8",
    )
    # Rows written before body_sha existed have none.
    assert load_contexts(out) == {"a::0000": ("One.", None), "a::0001": ("", None)}
    assert load_contexts(tmp_path / "missing.jsonl") == {}


def test_matching_contexts_keeps_only_the_rows_written_for_the_current_body():
    other = replace(CHUNK, chunk_id="doi_x::0001", body="Other text.")
    third = replace(CHUNK, chunk_id="doi_x::0002", body="Third text.")
    contexts = {
        "doi_x::0000": ("Right.", body_sha(CHUNK.body)),
        "doi_x::0001": ("Stale.", body_sha("Other text, before an edit.")),
        "doi_x::0002": ("Old row.", None),
    }
    assert matching_contexts([CHUNK, other, third], contexts) == {"doi_x::0000": "Right."}


# --- using the contexts ---


def test_with_contexts_puts_the_context_into_index_text_and_leaves_other_chunks_alone():
    other = replace(CHUNK, chunk_id="doi_x::0001")
    result = with_contexts([CHUNK, other], {"doi_x::0000": "It is about CoCrFeNi."})
    assert result[0].context == "It is about CoCrFeNi."
    assert result[0].index_text == f"{HEADER}\nIt is about CoCrFeNi.\n{CHUNK.body}"
    assert result[1] is other
    assert CHUNK.context == ""


def test_cost_counts_input_output_and_both_cache_prices():
    # 1M of each token kind costs 0.10 + 0.50 + 0.125 + 0.01 dollars.
    assert cost_usd(1_000_000, 1_000_000, 1_000_000, 1_000_000) == pytest.approx(0.735)
    assert cost_usd(0, 0, 0, 0) == 0


def test_contexts_path_is_named_by_the_corpus_hash(tmp_path):
    write_corpus(tmp_path, {"doi_a": "## Paper A\n\nText one."})
    assert contexts_path(tmp_path, MODEL).name == f"{MODEL}-{corpus_hash(load_corpus(tmp_path))}.jsonl"


def test_contexts_path_changes_when_a_chunk_body_changes(tmp_path):
    write_corpus(tmp_path, {"doi_a": "## Paper A\n\nText one."})
    first = contexts_path(tmp_path, MODEL)
    assert first.parent == tmp_path / "cache" / "contexts"
    assert first.name.startswith(f"{MODEL}-")
    assert first.suffix == ".jsonl"
    assert contexts_path(tmp_path, MODEL) == first
    (tmp_path / "papers" / "gold" / "doi_a.md").write_text("## Paper A\n\nText two.", encoding="utf-8")
    assert contexts_path(tmp_path, MODEL) != first
