import hashlib
import json

import pytest

from alloy_rag import retry_not_found
from alloy_rag.retry_not_found import (
    changed_files,
    merge,
    not_found_qids,
    papers_digest,
    prepare_second,
    prepare_smoke,
    report,
    second_try_counts,
    spent,
    with_wrong,
)


def line(qid: str, value: float | None, tokens: int = 100, chunks: tuple[str, ...] = ("p1::0000",), **extra) -> dict:
    """One answer line, as run_slice writes it. No value means "not found"."""
    return {
        "qid": qid,
        "retrieved_chunk_ids": list(chunks),
        "value": value,
        "unit": None if value is None else "MPa",
        "cited_chunk_ids": [] if value is None else [chunks[0]],
        "not_found": value is None,
        "input_tokens": tokens,
        "output_tokens": 10,
        "stop_reason": "end_turn",
        "error": None,
    } | extra


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_a_changed_or_missing_frozen_file_is_named(tmp_path):
    same, other = tmp_path / "same", tmp_path / "other"
    same.write_text("a")
    other.write_text("b")
    digest = hashlib.sha256(b"a").hexdigest()
    frozen = {same: digest, other: digest, tmp_path / "missing": digest}
    assert changed_files(frozen) == [str(other), str(tmp_path / "missing")]


def test_papers_digest_changes_with_the_text_and_the_name_of_a_paper(tmp_path):
    paper = tmp_path / "papers" / "gold" / "p1.md"
    paper.parent.mkdir(parents=True)
    paper.write_text("one")
    before = papers_digest(tmp_path)
    paper.write_text("two")
    changed = papers_digest(tmp_path)
    renamed = paper.rename(paper.with_name("p2.md"))
    assert len({before, changed, papers_digest(tmp_path)}) == 3
    assert renamed.exists()


def test_prepare_smoke_takes_two_dev_questions_with_an_answer_and_two_without(tmp_path):
    kinds = [("test", True), *[("dev", True)] * 3, *[("dev", False)] * 3]
    rows = [{"qid": f"q{n}", "split": s, "answerable": a, "figure_only": n == 1} for n, (s, a) in enumerate(kinds)]
    write(tmp_path / "data" / "questions.jsonl", rows)
    write(tmp_path / "data" / "papers" / "gold" / "p1.md", [])
    assert prepare_smoke(tmp_path / "data", tmp_path / "smoke") == 4
    chosen = [json.loads(row)["qid"] for row in (tmp_path / "smoke" / "questions.jsonl").open()]
    assert chosen == ["q2", "q3", "q4", "q5"]


def test_only_a_not_found_answer_is_asked_again():
    failed = line("q3", None, not_found=None, error="APIError: overloaded")
    assert not_found_qids([line("q1", 5.0), line("q2", None), failed]) == {"q2"}


def test_merge_takes_the_second_answer_only_after_not_found_and_adds_the_tokens():
    first = [line("q1", 5.0), line("q2", None), line("q3", None)]
    # q1 was found, so a second line for it must not replace the first one.
    second = [line("q1", 9.0, 200), line("q2", 7.0, 200), line("q3", None, 200)]
    merged = merge(first, second)
    assert [(row["qid"], row["value"], row["tries"]) for row in merged] == [
        ("q1", 5.0, 1),
        ("q2", 7.0, 2),
        ("q3", None, 2),
    ]
    assert [row["input_tokens"] for row in merged] == [100, 300, 300]
    assert [row["output_tokens"] for row in merged] == [10, 20, 20]


def test_merge_stops_when_the_second_step_is_incomplete():
    with pytest.raises(SystemExit, match="1 questions have no second answer"):
        merge([line("q1", None), line("q2", None)], [line("q1", 5.0)])


def test_prepare_second_keeps_the_open_questions_and_refuses_those_of_another_run(tmp_path):
    data, second = tmp_path / "data", tmp_path / "second"
    write(data / "questions.jsonl", [{"qid": f"q{n}"} for n in range(4)])
    write(data / "papers" / "gold" / "p1.md", [])
    first = [line("q0", 5.0), line("q1", None), line("q2", None)]
    assert prepare_second(first, data, second) == prepare_second(first, data, second) == 2
    assert [row["qid"] for row in map(json.loads, (second / "questions.jsonl").open())] == ["q1", "q2"]
    assert (second / "papers" / "gold" / "p1.md").exists()
    with pytest.raises(SystemExit, match="another run"):
        prepare_second([line("q0", None)], data, second)


def test_spent_counts_new_contexts_wording_and_answers(tmp_path):
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    old = {"chunk_id": "p0::0000", **usage, "input_tokens": 50_000}
    new = {"chunk_id": "p1::0000", **usage, "input_tokens": 50_000}
    write(tmp_path / "old.jsonl", [old])
    write(tmp_path / "contexts.jsonl", [old, new])
    write(tmp_path / "wording.jsonl", [{"usage": {"input_tokens": 100_000, "output_tokens": 10_000}}])
    write(tmp_path / "runs" / "first" / "answers.jsonl", [{"input_tokens": 1_000_000}])
    names = ("runs", "contexts.jsonl", "old.jsonl", "wording.jsonl")
    total = spent(*(tmp_path / name for name in names))
    # The old context is not counted again. Wording: $0.40 + $0.20. Answers: $4.00.
    assert total == pytest.approx(retry_not_found.row_usd(new) + 0.6 + 4.0)
    assert spent(*(tmp_path / "missing" / name for name in names)) == 0


def scored(qid: str, answerable: bool, outcome: str) -> dict:
    """One scored row, as the scorer writes it for a right, wrong, not found or failed answer."""
    abstained, gave_value = outcome == "not found", outcome in ("right", "wrong")
    correct = outcome == "right" if answerable else abstained
    cited = True if gave_value else None
    return {"qid": qid, "answerable": answerable, "correct": correct, "abstained": abstained, "citation_ok": cited}


def test_second_try_counts_tell_every_outcome_apart():
    first = [scored("a", True, "right")] + [scored(q, True, "not found") for q in "bcdg"]
    first += [scored(q, False, "not found") for q in "efh"]
    later = {"b": "right", "c": "wrong", "d": "not found", "g": "failed", "e": "not found", "f": "wrong", "h": "failed"}
    merged = [first[0]] + [scored(row["qid"], row["answerable"], later[row["qid"]]) for row in first[1:]]
    counts = second_try_counts(first, merged)
    # A failed or refused call brought no value, so it is neither a wrong value nor a made-up one.
    assert list(counts.values()) == [1, 1, 1, 1, 1, 2]
    assert sum(counts.values()) == 7


def test_a_failed_call_is_not_a_wrong_value():
    rows = [scored(outcome, True, outcome) for outcome in ("right", "wrong", "not found", "failed")]
    rows.append(scored("made up", False, "wrong"))
    assert [row["wrong"] for row in with_wrong(rows)] == [False, True, False, False, False]


@pytest.fixture
def small_runs(tmp_path):
    """Three papers with one question each, and the saved answers of both steps: q1 is found by the second one."""
    data = tmp_path / "data"
    questions = []
    for n in range(3):
        (data / "papers" / "gold").mkdir(parents=True, exist_ok=True)
        (data / "papers" / "gold" / f"p{n}.md").write_text(f"## Paper {n}\n\nThe strength is {500 + n} MPa.\n")
        questions.append(
            {
                "qid": f"q{n}",
                "paper_id": f"p{n}",
                "split": "test",
                "answerable": True,
                "figure_only": False,
                "gold_value": 500.0 + n,
                "gold_unit": "megapascal",
                "qualifier": "EXACT",
                "property": "ultimate_tensile_strength",
                "source": f"The strength is {500 + n} MPa.",
                "source_type": "quote",
                "sibling_values": [],
            }
        )
    write(data / "questions.jsonl", questions)
    first, second = tmp_path / "first", tmp_path / "second"
    write(
        first / "answers.jsonl",
        [line(f"q{n}", None if n == 1 else 500.0 + n, chunks=(f"p{n}::0000",)) for n in range(3)],
    )
    write(second / "answers.jsonl", [line("q1", 501.0, chunks=("p1::0000",))])
    config = {"args": {"k": 10, "split": "test", "retriever": "hybrid"}, "corpus": {}}
    (first / "config.json").write_text(json.dumps(config))
    (first / "cost.json").write_text(json.dumps({"est_usd": 0.5}))
    return first, second, tmp_path / "merged", data


def test_report_compares_the_merged_row_with_the_first_one(small_runs):
    text = report(*small_runs)
    assert "| accuracy, all | 3 | 66.7 | 100.0 | +33.3" in text
    assert "| answerable, now right | 1 |" in text
    assert "Values that the second try brought: 1, right: 1 (100.0 %)." in text
    assert "without oxidation" not in text  # none of these questions asks for a rate constant


def test_report_does_not_score_an_incomplete_first_step(small_runs):
    first, *rest = small_runs
    write(first / "answers.jsonl", [line("q0", 500.0, chunks=("p0::0000",))])
    assert "incomplete: 1 of 3" in report(first, *rest)


def test_the_report_command_works_before_there_is_a_merged_row(small_runs, tmp_path, monkeypatch, capsys):
    first, _, _, data = small_runs
    runs = tmp_path / "runs"
    (runs / "first").mkdir(parents=True)
    (runs / "first" / "config.json").write_text((first / "config.json").read_text())
    write(runs / "first" / "answers.jsonl", [line("q0", 500.0, chunks=("p0::0000",))])
    monkeypatch.setattr(retry_not_found, "RUNS", runs)
    monkeypatch.setattr(retry_not_found, "MERGED", tmp_path / "new" / "merged")
    monkeypatch.setattr(retry_not_found, "DATA", data)
    retry_not_found.main(["report"])
    assert "incomplete: 1 of 3" in capsys.readouterr().out
    assert "incomplete: 1 of 3" in (tmp_path / "new" / "merged" / "report.md").read_text()
