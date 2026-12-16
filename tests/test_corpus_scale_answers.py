import json
from types import SimpleNamespace

import pytest

from alloy_rag import corpus_scale_answers
from alloy_rag.corpus_scale_answers import BudgetClient, answerable, different_lists, prepare, report, spent_so_far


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


QUESTIONS = [
    {"qid": f"q{paper}{n}", "paper_id": f"p{paper}", "split": "test", "answerable": True, "figure_only": False}
    for paper in range(3)
    for n in range(2)
]


@pytest.fixture
def report_runs(tmp_path, monkeypatch):
    """A published row, and a function that writes a row with the first n questions answered, as a stopped run does."""
    data, runs, published = tmp_path / "data", tmp_path / "runs", tmp_path / "published"
    metrics = dict.fromkeys(
        ("accuracy", "wrong_state_rate", "other_paper_rate", "wrong_other_paper_rate", "citation_ok_rate"), 0.5
    ) | {"false_abstain_rate": 0.0, "abstention_accuracy": 1.0, "errors": 0}

    def write_lines(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def scores(rows):
        return [row | {"correct": row["qid"].endswith("0")} for row in rows]

    def fake_score_run(run_dir, data_dir):
        answers = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
        write_lines(run_dir / "scores.jsonl", scores([q for q in QUESTIONS if q["qid"] in {a["qid"] for a in answers}]))
        cost = json.loads((run_dir / "cost.json").read_text())["est_usd"] if (run_dir / "cost.json").exists() else None
        return {"by_split": {"test": metrics}, "cost_usd": cost}

    def write_row(name, n):
        write_lines(runs / name / "answers.jsonl", [{"qid": q["qid"]} for q in QUESTIONS[:n]])
        if n == len(QUESTIONS):  # run_slice writes the cost only at the end
            (runs / name / "cost.json").write_text(json.dumps({"est_usd": 1.0}))

    write_lines(data / "questions.jsonl", QUESTIONS)
    write_lines(published / "scores.jsonl", scores(QUESTIONS))
    (published / "summary.json").write_text(json.dumps({"by_split": {"test": metrics}, "cost_usd": 2.0}))
    for name, value in (("DATA", data), ("RUNS", runs), ("PUBLISHED", published), ("score_run", fake_score_run)):
        monkeypatch.setattr(corpus_scale_answers, name, value)
    monkeypatch.setattr(corpus_scale_answers, "passed_text_rates", lambda dirs: dict.fromkeys(dirs, (0.5, 0.5)))
    return write_row


def comparisons(text: str) -> set[str]:
    return {line[2:4] for line in text.splitlines() if line.startswith(("| A1", "| A2", "| A3"))}


def test_report_compares_complete_rows(report_runs):
    report_runs("ctx-10", 6)
    report_runs("ctx-20", 6)
    text = report()
    assert comparisons(text) == {"A1", "A2", "A3"}
    assert "incomplete" not in text


def test_report_labels_a_row_the_budget_cut_short_and_leaves_out_its_comparisons(report_runs):
    report_runs("ctx-10", 6)
    report_runs("ctx-20", 4)
    text = report()
    assert "ctx-20 is incomplete: 4 of 6 questions answered" in text
    assert comparisons(text) == {"A2"}
    assert not any(line.startswith("| ctx-20") for line in text.splitlines())


def test_report_labels_a_row_that_never_started(report_runs):
    report_runs("ctx-10", 4)
    text = report()
    assert "ctx-10 is incomplete: 4 of 6 questions answered" in text
    assert "ctx-20 is incomplete: 0 of 6 questions answered" in text
    assert comparisons(text) == set()
