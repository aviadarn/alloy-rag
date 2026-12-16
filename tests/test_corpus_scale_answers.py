import json
from types import SimpleNamespace

import pytest

from alloy_rag.corpus_scale_answers import BudgetClient, answerable, different_lists, prepare, spent_so_far


def fake_client(input_tokens: int):
    usage = SimpleNamespace(
        input_tokens=input_tokens, output_tokens=0, cache_creation_input_tokens=None, cache_read_input_tokens=None
    )
    return SimpleNamespace(messages=SimpleNamespace(parse=lambda **kwargs: SimpleNamespace(usage=usage, kwargs=kwargs)))


def test_budget_client_passes_the_call_on_and_stops_before_the_budget():
    client = BudgetClient(fake_client(100_000), budget_usd=1.0)  # $0.40 a call
    assert client.messages.parse(model="m").kwargs == {"model": "m"}
    client.messages.parse()
    assert client.spent == pytest.approx(0.8)
    with pytest.raises(SystemExit, match="budget"):
        client.messages.parse()
    with pytest.raises(SystemExit):
        BudgetClient(fake_client(1), budget_usd=1.0, spent_before=0.9).messages.parse()


def test_spent_so_far_adds_every_run(tmp_path):
    for name, tokens in (("a", 1_000_000), ("b", 500_000)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "answers.jsonl").write_text(json.dumps({"input_tokens": tokens}) + "\n")
    assert spent_so_far(tmp_path) == pytest.approx(6.0)
    assert spent_so_far(tmp_path / "missing") == 0


def test_different_lists_compares_only_the_first_chunks():
    searched = {"q1": ["a", "b"], "q2": ["c"], "q3": ["d"]}
    answers = [
        {"qid": "q1", "retrieved_chunk_ids": ["a", "b", "x"]},
        {"qid": "q2", "retrieved_chunk_ids": ["x", "c"]},
        {"qid": "q4", "retrieved_chunk_ids": []},
    ]
    assert different_lists(answers, searched) == ["q2", "q3", "q4"]


def test_prepare_links_the_papers_that_are_not_left_out(tmp_path):
    big, data = tmp_path / "big", tmp_path / "big" / "small"
    for folder, names in (("gold", ["g"]), ("distractors", ["keep", "long"])):
        (big / "papers" / folder).mkdir(parents=True)
        for name in names:
            (big / "papers" / folder / f"{name}.md").write_text(name)
    (big / "questions.jsonl").write_text("{}\n")
    (big / "token_counts.json").write_text(json.dumps({"keep": [10, 20], "long": [99_000, 100_001]}))
    assert prepare(big, data) == prepare(big, data) == 2
    assert sorted(path.stem for path in data.glob("papers/*/*.md")) == ["g", "keep"]
    assert (data / "papers" / "gold" / "g.md").read_text() == "g"


def test_accuracy_leaves_out_the_unanswerable_questions():
    rows = [{"qid": "q1", "answerable": True}, {"qid": "q2", "answerable": False}, {"qid": "q3", "answerable": True}]
    assert [row["qid"] for row in answerable(rows)] == ["q1", "q3"]
    assert [row["qid"] for row in answerable(rows, frozenset({"q3"}))] == ["q1"]
