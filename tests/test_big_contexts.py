import json
from types import SimpleNamespace

import pytest
from test_corpus_scale import big  # noqa: F401 - a fixture

from alloy_rag.big_contexts import left_out, row_usd, write_contexts
from alloy_rag.chunking import load_corpus
from alloy_rag.contextualize import body_sha


class FakeClient:
    """Answers every call with a context that names the paper block's length, at a fixed token use."""

    def __init__(self, fail_after: int | None = None):
        self.calls: list[dict] = []
        self.fail_after = fail_after
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("stopped")
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            input_tokens=1_000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=10_000
        )
        return SimpleNamespace(
            usage=usage, stop_reason="end_turn", content=[SimpleNamespace(type="text", text="a context")]
        )


@pytest.fixture
def published(big, tmp_path):  # noqa: F811
    """The contexts of the two published papers, gold1 and PMC1."""
    path = tmp_path / "published.jsonl"
    rows = [
        {
            "chunk_id": c.chunk_id,
            "context": "old",
            "stop_reason": "end_turn",
            "body_sha": body_sha(c.body),
            "input_tokens": 9,
            "output_tokens": 9,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        for c in load_corpus(big)
        if c.paper_id in ("gold1", "PMC1")
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


COUNTS = {"PMC2": [50, 80], "PMC3": [99_000, 100_001]}


def test_long_prompts_cost_five_times_more_and_their_papers_are_left_out():
    row = {
        "input_tokens": 1_000,
        "output_tokens": 100,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 10_000,
    }
    assert row_usd(row) == pytest.approx((1_000 * 0.10 + 100 * 0.50 + 10_000 * 0.01) / 1e6)
    assert row_usd(row | {"cache_read_input_tokens": 99_500}) == pytest.approx(5 * (100 + 50 + 995) / 1e6)
    assert left_out(COUNTS) == {"PMC3"}


def test_write_contexts_keeps_the_published_ones_and_asks_only_for_the_rest(big, published, tmp_path):  # noqa: F811
    out, client = tmp_path / "contexts.jsonl", FakeClient()
    summary = write_contexts(client, big, published, COUNTS, out, budget_usd=1, workers=2)
    asked = [c.chunk_id for c in load_corpus(big) if c.paper_id == "PMC2"]
    rows = {row["chunk_id"]: row for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert summary["calls"] == len(client.calls) == len(asked)
    assert (summary["unanswered"], summary["empty"], summary["papers_left_out"]) == (0, 0, ["PMC3"])
    assert all(rows[chunk_id]["context"] == "a context" for chunk_id in asked)
    assert sum(row["context"] == "old" for row in rows.values()) == len(rows) - len(asked)
    assert not any(chunk_id.startswith("PMC3") for chunk_id in rows)
    again = write_contexts(FakeClient(fail_after=0), big, published, COUNTS, out, budget_usd=1, workers=2)
    assert again["calls"] == 0 and again["usd"] == summary["usd"]


def test_write_contexts_stops_at_the_budget_and_on_an_error(big, published, tmp_path):  # noqa: F811
    one_call = 0.00025
    client = FakeClient()
    summary = write_contexts(client, big, published, COUNTS, tmp_path / "a.jsonl", budget_usd=one_call, workers=1)
    assert len(client.calls) == 1 and summary["unanswered"] == 1
    with pytest.raises(RuntimeError, match="stopped"):
        write_contexts(FakeClient(fail_after=1), big, published, COUNTS, tmp_path / "b.jsonl", 1, workers=1)
    assert "a context" in (tmp_path / "b.jsonl").read_text(encoding="utf-8")  # the finished call is saved
