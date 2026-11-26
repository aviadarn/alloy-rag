"""Tests for silver step 1: the free rules and the Haiku rubric. Only a fake client is used."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.silver import collision, score
from alloy_rag.silver.ledger import HAIKU_PRICES, read_jsonl, silver_path
from alloy_rag.silver.pool import POOL_FILE
from alloy_rag.silver.score import (
    CRITERIA,
    MODEL,
    Rubric,
    build_rubric_prompt,
    candidate_passes,
    count_tables,
    gold_threshold,
    is_review_title,
    rule_failure,
    run_scores,
    score_paper,
)

KEY = composition_key("Al0.5CoCrFeNi")
TABLE = "| a | b |\n|---|---|\n| 1 | 2 |\n"
LONG = "word " * 1600


class FakeMessages:
    """Stands in for client.messages: returns or raises the scripted replies in order and records every call."""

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


def reply(total=None, stop_reason="end_turn", scores=None):
    """A reply as messages.parse returns it. total is spread over the five criteria (7 gives 2, 2, 1, 1, 1)."""
    if scores is None and total is not None:
        base = [min(2, total // 5 + (1 if i < total % 5 else 0)) for i in range(5)]
        scores = dict(zip(CRITERIA, base))
    parsed = Rubric(**scores) if scores else None
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=20, cache_creation_input_tokens=None, cache_read_input_tokens=0
    )
    return SimpleNamespace(model=MODEL, stop_reason=stop_reason, parsed_output=parsed, usage=usage)


def one_call_cost():
    return (1000 * HAIKU_PRICES["input_tokens"] + 20 * HAIKU_PRICES["output_tokens"]) / 1_000_000


@pytest.fixture(autouse=True)
def small_gold_keys(monkeypatch):
    """The real gold keys need the LitXBench rows, which is slow. One key is enough for these tests."""
    monkeypatch.setattr(collision, "gold_alloy_keys", lambda: {KEY})


def add_candidate(data_dir, pmcid, text, title="A good paper", status="fetched"):
    path = silver_path(data_dir, f"candidates/{pmcid}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    line = {"pmcid": pmcid, "title": title, "status": status, "n_words": len(text.split())}
    with silver_path(data_dir, POOL_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def gold_replies(totals=(7, 8, 9, 10)):
    return [reply(totals[i % len(totals)]) for i in range(len(gold_paper_ids()))]


# --- rules ---


def test_the_rules_run_in_order_and_cost_nothing():
    keys = {KEY}
    assert rule_failure("short " * 1200, "T", keys) == "too short: 1200 words"
    assert rule_failure(LONG, "T", keys) == "no table"
    assert rule_failure(LONG + TABLE, "A review of alloys", keys) == "review title: A review of alloys"
    collides = LONG + TABLE + "Al0.5CoCrFeNi " * 7
    reason = rule_failure(collides, "T", keys)
    assert reason == f"studies a gold or silver alloy: {KEY} (7 mentions)"
    assert rule_failure(LONG + TABLE, "T", keys) is None
    # A short paper that also has no table and a review title reports only the first reason.
    assert rule_failure("x", "Review", keys) == "too short: 1 words"


def test_tables_and_review_titles():
    assert count_tables(TABLE + "text\n" + TABLE) == 2
    assert count_tables("no table | in the middle") == 0
    assert is_review_title("A Review of HEAs")
    assert is_review_title("Progress in alloys")
    assert not is_review_title("Previews of alloys")


# --- prompt and request ---


def test_the_prompt_holds_the_five_criteria_and_the_whole_paper():
    prompt = build_rubric_prompt("THE WHOLE PAPER")
    for text in CRITERIA.values():
        assert text in prompt
    assert len(CRITERIA) == 5
    assert "0 means" in prompt and "1 means" in prompt and "2 means" in prompt
    assert prompt.index("0 means") < prompt.index("THE WHOLE PAPER")


def test_requests_set_the_model_and_effort():
    client = FakeClient([reply(7)])
    result = score_paper(client, "paper")
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5" == MODEL
    assert call["output_config"] == {"effort": "low"}
    assert call["output_format"] is Rubric
    assert not {"temperature", "thinking", "tool_choice"} & set(call)
    assert result["total"] == 7
    assert result["cost_usd"] == pytest.approx(one_call_cost())
    assert result["cache_creation_input_tokens"] == 0


def test_a_retryable_error_is_tried_once_more_and_a_fatal_one_raises():
    import anthropic
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    def error(cls, status):
        return cls("e", response=httpx.Response(status, request=request), body=None)

    client = FakeClient([error(anthropic.InternalServerError, 500), reply(8)])
    assert score_paper(client, "p")["total"] == 8
    client = FakeClient([error(anthropic.InternalServerError, 500), error(anthropic.InternalServerError, 500)])
    result = score_paper(client, "p")
    assert result["total"] is None and result["stop_reason"] is None and "InternalServerError" in result["error"]
    with pytest.raises(anthropic.AuthenticationError):
        score_paper(FakeClient([error(anthropic.AuthenticationError, 401)]), "p")


def test_a_refusal_is_kept_with_no_total():
    result = score_paper(FakeClient([reply(None, stop_reason="refusal")]), "p")
    assert result["stop_reason"] == "refusal"
    assert result["total"] is None and result["scores"] is None and result["error"] is None


# --- the run ---


def test_gold_papers_are_scored_first_and_set_the_threshold(data_v2):
    add_candidate(data_v2, "PMC300", LONG + TABLE)
    add_candidate(data_v2, "PMC301", LONG + TABLE)
    client = FakeClient(gold_replies() + [reply(7), reply(6)])
    summary = run_scores(client, data_v2, budget_usd=10)
    lines = read_jsonl(silver_path(data_v2, "scores.jsonl"))
    assert [line["kind"] for line in lines] == ["gold"] * 19 + ["candidate"] * 2
    assert [line["paper_id"] for line in lines[:19]] == gold_paper_ids()
    assert gold_threshold(lines) == summary["threshold"] == 7
    assert summary["passing"] == ["PMC300"]
    assert candidate_passes(lines[19], 7) and not candidate_passes(lines[20], 7)
    cost = json.loads(silver_path(data_v2, "cost_score.json").read_text())
    assert cost["total_usd"] == pytest.approx(21 * one_call_cost())


def test_a_candidate_that_fails_a_rule_never_reaches_the_model(data_v2):
    add_candidate(data_v2, "PMC300", "short text", title="T")
    add_candidate(data_v2, "PMC301", LONG + TABLE, status="no_fulltext")
    client = FakeClient(gold_replies())
    summary = run_scores(client, data_v2, budget_usd=10)
    assert len(client.messages.calls) == 19
    line = read_jsonl(silver_path(data_v2, "scores.jsonl"))[-1]
    assert line["paper_id"] == "PMC300" and line["rule"] == "too short: 2 words"
    assert line["cost_usd"] == 0 and line["total"] is None
    assert summary["failures"] == {"too short": 1}


def test_a_rerun_pays_for_nothing_already_scored(data_v2):
    add_candidate(data_v2, "PMC300", LONG + TABLE)
    run_scores(FakeClient(gold_replies() + [reply(8)]), data_v2, budget_usd=10)
    client = FakeClient([])
    run_scores(client, data_v2, budget_usd=10)
    assert client.messages.calls == []


def test_a_transport_error_twice_leaves_the_paper_open_for_a_rerun(data_v2):
    import anthropic
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    boom = anthropic.APIConnectionError(request=request)
    add_candidate(data_v2, "PMC300", LONG + TABLE)
    run_scores(FakeClient(gold_replies() + [boom, boom]), data_v2, budget_usd=10)
    assert read_jsonl(silver_path(data_v2, "scores.jsonl"))[-1]["error"]
    client = FakeClient([reply(9)])
    run_scores(client, data_v2, budget_usd=10)
    assert len(client.messages.calls) == 1
    assert read_jsonl(silver_path(data_v2, "scores.jsonl"))[-1]["total"] == 9


def test_the_budget_stops_before_the_next_paid_call(data_v2):
    client = FakeClient(gold_replies())
    summary = run_scores(client, data_v2, budget_usd=0.000001)
    assert len(client.messages.calls) == 1
    assert summary["stopped"] == "budget"
    assert len(read_jsonl(silver_path(data_v2, "scores.jsonl"))) == 1


def test_the_limit_stops_the_paid_calls(data_v2):
    client = FakeClient(gold_replies())
    assert run_scores(client, data_v2, budget_usd=10, limit=3)["stopped"] == "limit"
    assert len(client.messages.calls) == 3


def test_a_refused_gold_paper_is_kept_and_not_asked_again(data_v2):
    client = FakeClient([reply(None, stop_reason="refusal")] + gold_replies()[:18])
    run_scores(client, data_v2, budget_usd=10)
    first = read_jsonl(silver_path(data_v2, "scores.jsonl"))[0]
    assert first["stop_reason"] == "refusal" and first["total"] is None
    again = FakeClient([])
    run_scores(again, data_v2, budget_usd=10)
    assert again.messages.calls == []


def validation_error():
    with pytest.raises(ValidationError) as caught:
        Rubric.model_validate_json('{"makes_and_tests": 2')
    return caught.value


def test_a_cut_off_reply_is_final_and_asked_only_once(data_v2):
    add_candidate(data_v2, "PMC300", LONG + TABLE)
    cut = reply(None, stop_reason="max_tokens")
    client = FakeClient(gold_replies() + [cut])
    run_scores(client, data_v2, budget_usd=10)
    assert len(client.messages.calls) == 20
    line = read_jsonl(silver_path(data_v2, "scores.jsonl"))[-1]
    assert line["stop_reason"] == "max_tokens" and line["total"] is None
    assert line["error"] == "the reply held no scores (stop_reason max_tokens)"
    again = FakeClient([])
    run_scores(again, data_v2, budget_usd=10)
    assert again.messages.calls == []


def test_invalid_json_twice_is_final_and_charged_an_estimate(data_v2):
    add_candidate(data_v2, "PMC300", LONG + TABLE)
    client = FakeClient(gold_replies() + [validation_error(), validation_error()])
    run_scores(client, data_v2, budget_usd=10)
    line = read_jsonl(silver_path(data_v2, "scores.jsonl"))[-1]
    assert line["stop_reason"] == "invalid_json" and line["total"] is None
    assert line["cost_estimated"] is True and line["cost_usd"] > 0
    assert line["output_tokens"] == 2 * score.MAX_TOKENS
    again = FakeClient([])
    run_scores(again, data_v2, budget_usd=10)
    assert again.messages.calls == []
