import json
from pathlib import Path

import pytest

from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import closed_book_warning, main

GOLD_A = """## Annealing of CoCrFeNiMo0.2

CoCrFeNiMo0.2 was annealed at 700 °C for 72 h. After annealing, the yield strength was 512 MPa.

Table 1. Vickers hardness of the alloy.

| State | Hardness (HV) |
| --- | --- |
| as cast | 300 |
| annealed | 350 |
"""
DISTRACTOR = """## Wear of CoCrFeNi coatings

The laser-clad CoCrFeNi coating reached 160 HV.
"""
# The chunk ids that chunking gives these papers.
GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT = "gold_a::0000", "gold_a::0001", "dist_x::0000"

HARDNESS = {
    "qid": "q1",
    "paper_id": "gold_a",
    "question": "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 350.0,
    "gold_unit": "HV",
    "qualifier": "EXACT",
    "sibling_values": [{"value": 300.0, "unit": "HV", "process_text": "casting", "conditions": ""}],
    "source": "Table 1",
    "source_type": "table",
    "answerable": True,
    "split": "dev",
    "figure_only": False,
}
YIELD = HARDNESS | {
    "qid": "q2",
    "question": "What is the yield strength of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 512.0,
    "gold_unit": "megapascal",
    "sibling_values": [],
    "source": "After annealing, the yield strength was 512 MPa.",
    "source_type": "quote",
}
SWAPPED = HARDNESS | {
    "qid": "q3",
    "question": "What is the elongation of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": None,
    "gold_unit": "percent",
    "qualifier": "",
    "sibling_values": [],
    "source": "",
    "source_type": "",
    "answerable": False,
}

# A value that only a plot shows. Spec §7.2: reported apart, never in the headline numbers.
FROM_A_PLOT = HARDNESS | {
    "qid": "q4",
    "question": "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 800 °C for 72 h?",
    "gold_value": 340.0,
    "sibling_values": [],
    "source": "Figure 1 caption",
    "source_type": "figure",
    "figure_only": True,
}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir(parents=True)
    (data / "papers" / "gold" / "gold_a.md").write_text(GOLD_A, encoding="utf-8")
    (data / "papers" / "distractors" / "dist_x.md").write_text(DISTRACTOR, encoding="utf-8")
    lines = "".join(json.dumps(record) + "\n" for record in [HARDNESS, YIELD, SWAPPED, FROM_A_PLOT])
    (data / "questions.jsonl").write_text(lines, encoding="utf-8")
    return data


def answer(qid: str, retrieved: list[str], value=None, unit=None, cited=(), not_found=False) -> dict:
    return {
        "qid": qid,
        "retrieved_chunk_ids": retrieved,
        "value": value,
        "unit": unit,
        "cited_chunk_ids": list(cited),
        "not_found": not_found,
        "stop_reason": "end_turn",
        "error": None,
    }


def make_run(
    data_dir: Path,
    run_id: str,
    k: int,
    lines: list[dict],
    est_usd: float = 0.0,
    retriever: str | None = None,
    chunking: str | None = None,
) -> Path:
    """A run folder as run_slice writes it: config.json, answers.jsonl and cost.json.

    With no retriever or no chunking, the config has no such arg, like a run made before that flag existed.
    """
    run_dir = data_dir.parent / "runs" / run_id
    run_dir.mkdir(parents=True)
    args = {"run_id": run_id, "split": "dev", "k": k} | ({"retriever": retriever} if retriever else {})
    args |= {"chunking": chunking} if chunking else {}
    config = {"args": args, "data_sha256": data_fingerprint(data_dir)}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    (run_dir / "cost.json").write_text(json.dumps({"est_usd": est_usd}), encoding="utf-8")
    return run_dir


@pytest.fixture
def bm25_run(data_dir: Path) -> Path:
    lines = [
        answer("q1", [GOLD_TABLE, GOLD_TEXT, DISTRACTOR_TEXT], 350.0, "HV", [GOLD_TABLE]),
        answer("q2", [DISTRACTOR_TEXT, GOLD_TABLE, GOLD_TEXT], 300.0, "MPa", [GOLD_TABLE]),
        answer("q3", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], not_found=True),
        answer("q4", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], 340.0, "HV", [GOLD_TEXT]),
    ]
    return make_run(data_dir, "bm25", 3, lines, est_usd=0.25)


@pytest.fixture
def closed_book_run(data_dir: Path) -> Path:
    lines = [answer("q1", [], 350.0, "HV"), answer("q2", [], 520.0, "MPa"), answer("q3", [], 20.0, "%")]
    lines.append(answer("q4", [], 340.0, "HV"))  # if this figure-only answer counted, accuracy would be 2 of 3
    return make_run(data_dir, "closed", 0, lines)


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def score(run_dir: Path, data_dir: Path) -> None:
    main(["--run", str(run_dir), "--data", str(data_dir)])


def test_scoring_a_run_writes_one_score_per_question_and_a_summary(bm25_run, data_dir, capsys):
    score(bm25_run, data_dir)

    scores = {line["qid"]: line for line in read_lines(bm25_run / "scores.jsonl")}
    assert list(scores) == ["q1", "q2", "q3", "q4"]
    assert scores["q1"]["gold_chunk_ids"] == [GOLD_TABLE] and scores["q1"]["hit1"] is True
    assert scores["q2"]["gold_chunk_ids"] == [GOLD_TEXT] and scores["q2"]["hit1"] is False
    assert scores["q2"]["hit5"] is None  # the run retrieved only 3 chunks, so its top 5 is unknown
    assert (scores["q1"]["correct"], scores["q2"]["correct"], scores["q3"]["correct"]) == (True, False, True)
    assert scores["q3"]["hit1"] is None

    summary = json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))
    assert (summary["run"], summary["retriever"], summary["k"], summary["closed_book"]) == ("bm25", "bm25", 3, False)
    dev = summary["by_split"]["dev"]
    assert (dev["n"], dev["accuracy"], dev["abstention_accuracy"], dev["hit@1"]) == (3, 0.5, 1.0, 0.5)
    assert summary["by_source_type"]["dev"]["table"]["hit@1"] == 1.0
    assert summary["cost_usd"] == 0.25
    assert summary["warnings"] == []

    out = capsys.readouterr().out
    assert "bm25" in out and "hit@10" in out and "accuracy" in out and "50.0%" in out
    assert "WARNING" not in out


def test_figure_only_questions_are_left_out_of_the_headline_and_reported_apart(bm25_run, data_dir, capsys):
    score(bm25_run, data_dir)

    summary = json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))
    headline, figure_only = summary["by_split"]["dev"], summary["figure_only"]["dev"]
    assert (headline["n"], headline["accuracy"]) == (3, 0.5)
    assert (figure_only["n"], figure_only["accuracy"]) == (1, 1.0)
    # The source type breakdown still shows every question.
    assert summary["by_source_type"]["dev"]["figure"]["n"] == 1

    header = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("metric"))
    assert header.split() == ["metric", "headline", "figure_only"]


def test_a_retrieval_only_run_gets_retrieval_scores_and_no_answer_scores(data_dir, capsys):
    lines = [{"qid": "q1", "retrieved_chunk_ids": [GOLD_TEXT, GOLD_TABLE]}, {"qid": "q2", "retrieved_chunk_ids": []}]
    run_dir = make_run(data_dir, "retrieval", 2, lines)
    score(run_dir, data_dir)

    dev = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["by_split"]["dev"]
    assert (dev["hit@1"], dev["gold_chunk_found_rate"]) == (0.0, 1.0)
    # The run retrieved only 2 chunks per question, so hit@5 and hit@10 cannot be measured.
    assert (dev["hit@5"], dev["hit@10"]) == (None, None)
    assert dev["accuracy"] is None
    assert "accuracy" in capsys.readouterr().out


def test_compare_prints_one_row_per_scored_run(bm25_run, closed_book_run, data_dir, capsys):
    score(bm25_run, data_dir)
    score(closed_book_run, data_dir)
    capsys.readouterr()

    main(["--compare", str(bm25_run), str(closed_book_run)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:4] == ["run", "retriever", "k", "n"] and lines[0].endswith("cost $")
    assert "wrong_other_paper" in lines[0].split()
    rows = [line.split() for line in lines[1:] if line.split() and line.split()[0] in ("bm25", "closed")]
    assert [row[:4] for row in rows] == [["bm25", "bm25", "3", "3"], ["closed", "none", "0", "3"]]


def test_a_fixed_chunking_run_is_scored_against_its_own_windows(data_dir):
    # As fixed windows, gold_a is a single window, gold_a::0000, which holds both the quote and the table.
    lines = [answer("q1", ["gold_a::0001"]), answer("q2", ["gold_a::0000"])]
    run_dir = make_run(data_dir, "fixed", 10, lines, chunking="fixed")
    main(["--run", str(run_dir), "--data", str(data_dir)])
    scores = {line["qid"]: line for line in read_lines(run_dir / "scores.jsonl")}

    assert scores["q2"]["gold_chunk_ids"] == ["gold_a::0000"] and scores["q2"]["hit1"] is True
    # The table rule wants a chunk that starts with the caption "Table 1.", and this window starts with text. So the
    # table is not located among fixed windows, and q1 is left out of hit@k. Scored against section chunks instead,
    # gold_a::0001 would have counted as a hit, though no such window exists in this run.
    assert scores["q1"]["gold_chunk_ids"] == [] and scores["q1"]["hit1"] is None


def test_a_closed_book_run_above_15_percent_on_dev_prints_the_memorization_warning(closed_book_run, data_dir, capsys):
    score(closed_book_run, data_dir)

    summary = json.loads((closed_book_run / "summary.json").read_text(encoding="utf-8"))
    assert summary["closed_book"] is True
    # A closed-book run retrieves nothing, so hit@k cannot be measured.
    assert summary["by_split"]["dev"]["hit@10"] is None
    assert summary["by_split"]["dev"]["accuracy"] == 0.5
    warning = "closed-book accuracy 50.0% > 15%: check memorization before trusting retrieval rows"
    assert summary["warnings"] == [warning]
    assert warning in capsys.readouterr().out

    main(["--compare", str(closed_book_run)])
    assert warning in capsys.readouterr().out


def test_figure_only_answers_never_count_toward_the_closed_book_gate(data_dir, capsys):
    # Only the figure-only question is right. Counted, it would give 1 of 3, which is above 15 %.
    lines = [answer("q1", [], 999.0, "HV"), answer("q2", [], 1.0, "MPa"), answer("q3", [], 20.0, "%")]
    lines.append(answer("q4", [], 340.0, "HV"))
    run_dir = make_run(data_dir, "closed-figure", 0, lines)
    score(run_dir, data_dir)
    assert "WARNING" not in capsys.readouterr().out


def test_a_closed_book_run_at_or_below_15_percent_prints_no_warning(data_dir, capsys):
    lines = [answer("q1", [], 999.0, "HV"), answer("q2", [], 1.0, "MPa"), answer("q3", [], not_found=True)]
    run_dir = make_run(data_dir, "closed-low", 0, lines)
    score(run_dir, data_dir)
    assert "WARNING" not in capsys.readouterr().out


def closed_book_summary(accuracy: float, closed_book: bool = True) -> dict:
    return {"closed_book": closed_book, "by_split": {"dev": {"accuracy": accuracy}}}


def test_the_closed_book_gate_fires_above_15_percent_and_not_at_it():
    assert closed_book_warning(closed_book_summary(0.15)) is None
    assert closed_book_warning(closed_book_summary(3 / 20)) is None  # 3 right out of 20
    assert closed_book_warning(closed_book_summary(0.151)) == (
        "closed-book accuracy 15.1% > 15%: check memorization before trusting retrieval rows"
    )
    assert closed_book_warning(closed_book_summary(0.9, closed_book=False)) is None


def test_a_closed_book_run_with_no_dev_headline_rows_says_so_instead_of_staying_silent():
    summary = {"closed_book": True, "by_split": {"dev": {"accuracy": None}}}
    assert closed_book_warning(summary) == "closed-book gate: no dev headline rows"
    assert closed_book_warning({"closed_book": True, "by_split": {}}) == "closed-book gate: no dev headline rows"
    # A run with a retriever has no gate to report.
    assert closed_book_warning({"closed_book": False, "by_split": {}}) is None


def test_a_run_with_retriever_none_is_closed_book_even_with_k_above_zero(data_dir, capsys):
    lines = [answer("q1", [], 350.0, "HV"), answer("q2", [], 1.0, "MPa"), answer("q3", [], not_found=True)]
    run_dir = make_run(data_dir, "none-k10", 10, lines, retriever="none")
    score(run_dir, data_dir)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert (summary["retriever"], summary["k"], summary["closed_book"]) == ("none", 10, True)
    assert summary["by_split"]["dev"]["hit@1"] is None
    assert "closed-book accuracy 50.0% > 15%" in capsys.readouterr().out


def test_scoring_warns_when_the_data_changed_since_the_run(bm25_run, data_dir, capsys):
    (data_dir / "papers" / "distractors" / "dist_y.md").write_text("## Another paper\n\nText.\n", encoding="utf-8")
    score(bm25_run, data_dir)
    summary = json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))
    assert any("data files changed" in warning for warning in summary["warnings"])


def test_an_answer_for_a_question_the_data_lacks_stops_with_a_clear_message(data_dir):
    run_dir = make_run(data_dir, "stray", 1, [{"qid": "q99", "retrieved_chunk_ids": []}])
    with pytest.raises(SystemExit, match="q99"):
        score(run_dir, data_dir)
