import json
import re
from pathlib import Path

import numpy as np
import pytest

import alloy_rag.retrieval
from alloy_rag import run_slice
from alloy_rag.chunking import corpus_hash, load_corpus
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import closed_book_warning, corpus_warning, format_comparison, main
from alloy_rag.splits import MIXED_WARNING, SILVER_NOTE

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
    split: str = "dev",
) -> Path:
    """A run folder as run_slice writes it: config.json, answers.jsonl and cost.json.

    With no retriever or no chunking, the config has no such arg, like a run made before that flag existed.
    """
    run_dir = data_dir.parent / "runs" / run_id
    run_dir.mkdir(parents=True)
    args = {"run_id": run_id, "split": split, "k": k} | ({"retriever": retriever} if retriever else {})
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


def test_a_fixed_chunking_run_warns_that_its_hit_at_k_covers_few_questions(data_dir, capsys):
    lines = [answer("q1", ["gold_a::0000"]), answer("q2", ["gold_a::0000"]), answer("q3", ["gold_a::0000"])]
    run_dir = make_run(data_dir, "fixed", 10, lines, chunking="fixed")
    score(run_dir, data_dir)
    # Only q2 (a quote) is located among the windows; q1 is a table question.
    warning = (
        "hit@k uses section-style gold location and covers only 1 of 2 answerable questions; "
        "compare chunkings with value@10"
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["warnings"] == [warning]
    assert warning in capsys.readouterr().out
    # value@10 needs no located chunk: the single window writes both 350 and 512.
    assert summary["by_split"]["dev"]["value@10"] == 1.0


def test_value_at_k_is_scored_for_every_row_and_shown_by_compare(data_dir, capsys):
    lines = [answer("q1", [DISTRACTOR_TEXT, GOLD_TABLE]), answer("q2", [GOLD_TABLE]), answer("q3", [GOLD_TEXT])]
    run_dir = make_run(data_dir, "values", 10, lines, retriever="hybrid")
    score(run_dir, data_dir)
    scores = {line["qid"]: line for line in read_lines(run_dir / "scores.jsonl")}
    # q1: the table, second, writes 350. q2: the table does not write 512 (the text does). q3 is unanswerable.
    assert (scores["q1"]["value1"], scores["q1"]["value10"]) == (False, True)
    assert scores["q2"]["value10"] is False
    assert scores["q3"]["value10"] is None
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["by_split"]["dev"]["value@10"] == 0.5
    capsys.readouterr()

    main(["--compare", str(run_dir)])
    header, row = capsys.readouterr().out.splitlines()[:2]
    assert header.split().index("value@10") == header.split().index("hit@10") + 1
    assert row.split()[header.split().index("value@10")] == "50.0%"


def test_a_closed_book_run_has_no_value_at_k(closed_book_run, data_dir):
    score(closed_book_run, data_dir)
    summary = json.loads((closed_book_run / "summary.json").read_text(encoding="utf-8"))
    assert summary["by_split"]["dev"]["value@10"] is None


@pytest.mark.parametrize("retriever", ["oracle", "whole_paper"])
def test_the_reference_rows_have_no_hit_at_k_and_no_value_at_k(data_dir, retriever):
    # They do not rank: the oracle's hit@k is 100 % by construction, and the whole paper holds every value.
    lines = [
        answer("q1", [GOLD_TEXT, GOLD_TABLE], 350.0, "HV", [GOLD_TABLE]),
        answer("q2", [GOLD_TEXT, GOLD_TABLE], 512.0, "MPa", [GOLD_TEXT]),
    ]
    run_dir = make_run(data_dir, retriever, 10, lines, retriever=retriever)
    score(run_dir, data_dir)
    dev = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["by_split"]["dev"]
    assert [dev[name] for name in ("hit@1", "hit@5", "hit@10", "value@1", "value@5", "value@10")] == [None] * 6
    assert dev["accuracy"] == 1.0 and dev["gold_chunk_found_rate"] == 1.0


def test_an_agent_run_is_scored_from_the_first_k_of_the_union_of_its_searches(data_dir):
    # The agent's retrieved_chunk_ids is the union of its searches, in the order they first came back. The scorer
    # needs no change for it: it reads the first k like the ranking of any other row.
    agent_fields = {"search_queries": ["hardness", "HV annealed"], "n_searches": 2, "n_turns": 3}
    lines = [
        answer("q1", [DISTRACTOR_TEXT, GOLD_TEXT, GOLD_TABLE], 350.0, "HV", [GOLD_TABLE]) | agent_fields,
        answer("q2", [GOLD_TEXT], 512.0, "MPa", [GOLD_TEXT]) | agent_fields,
    ]
    run_dir = make_run(data_dir, "agent", 10, lines, retriever="agent")
    score(run_dir, data_dir)
    scores = {line["qid"]: line for line in read_lines(run_dir / "scores.jsonl")}
    assert (scores["q1"]["hit1"], scores["q1"]["hit5"], scores["q1"]["hit10"]) == (False, True, True)
    assert scores["q2"]["hit1"] is True
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert (summary["retriever"], summary["closed_book"]) == ("agent", False)
    assert summary["by_split"]["dev"]["accuracy"] == 1.0


def test_an_oracle_run_warns_that_its_accuracy_covers_only_the_located_questions(data_dir, capsys):
    # The dev split has 2 answerable headline questions, q1 and q2. The oracle located only q1, and skipped q2 and
    # the unanswerable q3.
    run_dir = make_run(
        data_dir, "oracle", 10, [answer("q1", [GOLD_TABLE], 350.0, "HV", [GOLD_TABLE])], retriever="oracle"
    )
    skipped = [{"qid": "q2", "reason": "no located gold chunk"}, {"qid": "q3", "reason": "no located gold chunk"}]
    (run_dir / "skipped.jsonl").write_text("".join(json.dumps(row) + "\n" for row in skipped), encoding="utf-8")
    score(run_dir, data_dir)

    warning = "oracle accuracy covers 1 of 2 answerable questions; 2 skipped (1 unanswerable); compare with --paired"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["warnings"] == [warning]
    assert warning in capsys.readouterr().out

    # Without the list of skipped questions, the warning still gives the denominator.
    (run_dir / "skipped.jsonl").unlink()
    score(run_dir, data_dir)
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["warnings"] == [
        "oracle accuracy covers 1 of 2 answerable questions; compare with --paired"
    ]


def test_scoring_warns_when_the_corpus_differs_from_the_one_the_run_used(bm25_run, data_dir, capsys):
    config = json.loads((bm25_run / "config.json").read_text(encoding="utf-8"))
    config["corpus"] = {"papers": 2, "chunks": 99, "oversize_chunks": 0}
    (bm25_run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    score(bm25_run, data_dir)
    warning = "run bm25 retrieved from 99 chunks, but the corpus loaded now has 3: chunk ids may name other text"
    assert json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))["warnings"] == [warning]

    config["corpus"]["chunks"] = 3
    (bm25_run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    score(bm25_run, data_dir)
    assert json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))["warnings"] == []


def test_corpus_warning_is_public_so_inspect_checks_the_corpus_the_same_way():
    assert corpus_warning("r", {}, []) is None  # a run made before the corpus was recorded
    assert corpus_warning("r", {"chunks": 2}, []) == (
        "run r retrieved from 2 chunks, but the corpus loaded now has 0: chunk ids may name other text"
    )


def test_scoring_compares_the_corpus_hash_when_the_run_recorded_one(bm25_run, data_dir):
    config = json.loads((bm25_run / "config.json").read_text(encoding="utf-8"))
    # The same number of chunks, but another text: only the hash can tell.
    config["corpus"] = {"papers": 2, "chunks": 3, "oversize_chunks": 0, "sha256": "0123456789abcdef"}
    (bm25_run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    score(bm25_run, data_dir)
    now = corpus_hash(load_corpus(data_dir))
    warning = (
        f"run bm25 retrieved from another corpus (hash 0123456789abcdef, now {now}): chunk ids may name other text"
    )
    assert json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))["warnings"] == [warning]

    config["corpus"]["sha256"] = now
    (bm25_run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    score(bm25_run, data_dir)
    assert json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))["warnings"] == []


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


def test_the_closed_book_gate_of_a_test2_run_reads_the_test2_headline_rows():
    # The test2 pre-registration names the closed-book row as a gate, so a test2 run is gated on its own rows,
    # with the same threshold.
    def test2_summary(by_split: dict) -> dict:
        return {"closed_book": True, "split": "test2", "by_split": by_split}

    assert closed_book_warning(test2_summary({"test2": {"accuracy": 0.15}})) is None
    assert closed_book_warning(test2_summary({"test2": {"accuracy": 0.2}})) == (
        "closed-book accuracy 20.0% > 15% on test2: check memorization before trusting retrieval rows"
    )
    assert (
        closed_book_warning(test2_summary({"test2": {"accuracy": None}})) == "closed-book gate: no test2 headline rows"
    )
    assert closed_book_warning(test2_summary({})) == "closed-book gate: no test2 headline rows"
    # Only the test2 rows count: dev rows in a test2 summary are not read.
    assert closed_book_warning(test2_summary({"dev": {"accuracy": 0.9}, "test2": {"accuracy": 0.1}})) is None
    # Dev and test runs are gated as before, on the dev rows only.
    assert closed_book_warning({"closed_book": True, "split": "dev", "by_split": {"dev": {"accuracy": 0.2}}}) == (
        "closed-book accuracy 20.0% > 15%: check memorization before trusting retrieval rows"
    )
    test_run = {"closed_book": True, "split": "test", "by_split": {"test": {"accuracy": 0.9}}}
    assert closed_book_warning(test_run) == "closed-book gate: no dev headline rows"
    assert closed_book_warning({"closed_book": False, "split": "test2", "by_split": {}}) is None


def test_a_closed_book_test2_run_above_15_percent_prints_the_warning(data_dir, capsys):
    path = data_dir / "questions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r | {"split": "test2"}) + "\n" for r in records), encoding="utf-8")
    lines = [answer("q1", [], 350.0, "HV"), answer("q2", [], 1.0, "MPa"), answer("q3", [], not_found=True)]
    run_dir = make_run(data_dir, "closed-test2", 0, lines, split="test2")
    score(run_dir, data_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    warning = "closed-book accuracy 50.0% > 15% on test2: check memorization before trusting retrieval rows"
    assert summary["warnings"] == [warning]
    assert warning in capsys.readouterr().out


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


# --- Evening 8: confidence intervals, paired comparisons and the A/A noise floor ---

GOLD_B = """## Hardness of AlCoCrFeNi

AlCoCrFeNi had a hardness of 520 HV after casting.
"""
GOLD_B_TEXT = "gold_b::0000"
B_HARDNESS = HARDNESS | {
    "qid": "q5",
    "paper_id": "gold_b",
    "question": "What is the Vickers hardness of AlCoCrFeNi after casting?",
    "gold_value": 520.0,
    "sibling_values": [],
    "source": "AlCoCrFeNi had a hardness of 520 HV after casting.",
    "source_type": "quote",
}
B_SWAPPED = SWAPPED | {
    "qid": "q6",
    "paper_id": "gold_b",
    "question": "What is the elongation of AlCoCrFeNi after casting?",
}
CI_METRICS = ["accuracy", "hit@10", "value@10", "wrong_state_rate", "abstention_accuracy", "citation_ok_rate"]


@pytest.fixture
def two_papers(data_dir: Path) -> Path:
    """The data with a second gold paper, gold_b, and two questions on it: q5 (answerable) and q6 (unanswerable)."""
    (data_dir / "papers" / "gold" / "gold_b.md").write_text(GOLD_B, encoding="utf-8")
    with (data_dir / "questions.jsonl").open("a", encoding="utf-8") as questions:
        questions.writelines(json.dumps(record) + "\n" for record in [B_HARDNESS, B_SWAPPED])
    return data_dir


def weak_lines() -> list[dict]:
    """Wrong on every answerable question, never retrieves a gold chunk, and makes up an answer to q6."""
    return [
        answer("q1", [DISTRACTOR_TEXT], 999.0, "HV", [GOLD_TABLE]),
        answer("q2", [DISTRACTOR_TEXT], 1.0, "MPa"),
        answer("q3", [DISTRACTOR_TEXT], not_found=True),
        answer("q4", [DISTRACTOR_TEXT], 340.0, "HV", [GOLD_TEXT]),  # figure-only: in no headline number
        answer("q5", [DISTRACTOR_TEXT], 999.0, "HV", [GOLD_B_TEXT]),
        answer("q6", [DISTRACTOR_TEXT], 20.0, "%"),
    ]


def strong_lines() -> list[dict]:
    """Right on every question, with the gold chunk retrieved first and cited."""
    return [
        answer("q1", [GOLD_TABLE, DISTRACTOR_TEXT], 350.0, "HV", [GOLD_TABLE]),
        answer("q2", [GOLD_TEXT, DISTRACTOR_TEXT], 512.0, "MPa", [GOLD_TEXT]),
        answer("q3", [GOLD_TEXT], not_found=True),
        answer("q4", [GOLD_TEXT], 340.0, "HV", [GOLD_TEXT]),
        answer("q5", [GOLD_B_TEXT, DISTRACTOR_TEXT], 520.0, "HV", [GOLD_B_TEXT]),
        answer("q6", [GOLD_B_TEXT], not_found=True),
    ]


def mid_lines() -> list[dict]:
    """Like strong, but wrong on q5: right on every answerable question of gold_a and on none of gold_b."""
    lines = strong_lines()
    lines[4] = answer("q5", [GOLD_B_TEXT, DISTRACTOR_TEXT], 999.0, "HV", [GOLD_B_TEXT])
    return lines


def abstainer_lines() -> list[dict]:
    """Like strong, but says "not found" on q5. Then no answer from gold_b gives a value, so gold_b has no
    citation_ok_rate, and a resample that draws gold_b twice has none either."""
    lines = strong_lines()
    lines[4] = answer("q5", [GOLD_B_TEXT], not_found=True)
    return lines


def closed_lines() -> list[dict]:
    """A closed-book run: it retrieves nothing, so it has no hit@10."""
    return [
        answer(line["qid"], [], line["value"], line["unit"], not_found=line["not_found"]) for line in strong_lines()
    ]


def scored_run(data_dir: Path, run_id: str, lines: list[dict], k: int = 10, split: str = "dev") -> Path:
    run_dir = make_run(data_dir, run_id, k, lines, retriever="hybrid" if k else "none", split=split)
    score(run_dir, data_dir)
    return run_dir


def output_rows(out: str) -> dict[str, str]:
    """The printed table lines, by their first word."""
    return {line.split()[0]: line for line in out.splitlines() if line.split()}


def test_scoring_writes_paper_level_and_question_level_intervals_for_the_headline_metrics(two_papers):
    run_dir = scored_run(two_papers, "weak", weak_lines())

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["ci_settings"] == {"level": 0.95, "B": 2000, "seed": 0, "interval": "percentile"}
    paper_level, question_level = summary["ci_paper"]["dev"], summary["ci_question"]["dev"]
    assert list(paper_level) == list(question_level) == CI_METRICS
    for name in CI_METRICS:
        assert paper_level[name]["point"] == question_level[name]["point"] == summary["by_split"]["dev"][name]
    # 5 headline questions (q4 is figure-only) from 2 papers.
    assert (paper_level["accuracy"]["n_clusters"], paper_level["accuracy"]["n_rows"]) == (2, 5)
    assert (question_level["accuracy"]["n_clusters"], question_level["accuracy"]["n_rows"]) == (5, 5)
    # q3 (gold_a) is abstained on and q6 (gold_b) is made up. Drawing gold_a twice gives 100 %, gold_b twice 0 %.
    abstention = paper_level["abstention_accuracy"]
    assert (abstention["point"], abstention["lo"], abstention["hi"]) == (0.5, 0.0, 1.0)
    assert "wilson" not in abstention
    # Accuracy is 0 of 3, so every resample gives 0 %, and the paper-level interval has no width. The count and a
    # question-level Wilson interval stand in for it.
    wilson = paper_level["accuracy"]["wilson"]
    assert (wilson["k"], wilson["n"], wilson["lo"]) == (0, 3, 0.0)
    assert wilson["hi"] == pytest.approx(0.5615, abs=0.001)
    assert "ignores paper clustering" in wilson["note"]


def test_figure_only_questions_are_left_out_of_the_intervals(bm25_run, data_dir):
    score(bm25_run, data_dir)

    summary = json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))
    accuracy = summary["ci_paper"]["dev"]["accuracy"]
    # The figure-only q4 is right. Counted, accuracy would be 2 of 3; without it, it is 1 of 2, over 3 rows.
    assert (accuracy["point"], accuracy["n_rows"]) == (0.5, 3)
    # All the questions come from one paper, so the paper-level interval has no width.
    assert (accuracy["lo"], accuracy["hi"]) == (0.5, 0.5)
    assert summary["ci_question"]["dev"]["accuracy"]["n_rows"] == 3


def test_compare_with_ci_prints_each_headline_metric_with_its_paper_level_interval(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    capsys.readouterr()

    main(["--compare", str(weak), str(strong), "--ci"])
    out = capsys.readouterr().out
    rows = output_rows(out)
    assert "50.0% [0.0, 100.0]" in rows["weak"]
    # A rate of 0 % or 100 % has a zero-width interval, so it shows its count and a Wilson interval instead.
    assert re.search(r"0\.0% \(0/3\) \[Wilson 0, 56\.\d; ignores clustering\]", rows["weak"])
    assert re.search(r"100\.0% \(3/3\) \[Wilson 43\.\d, 100; ignores clustering\]", rows["strong"])
    assert "[0.0, 0.0]" not in out and "[100.0, 100.0]" not in out
    assert "paper-level cluster bootstrap" in out
    assert "skipped" not in out

    # Without --ci, the table has no intervals.
    main(["--compare", str(weak), str(strong)])
    assert "[" not in capsys.readouterr().out


def test_compare_with_ci_on_a_run_scored_before_the_intervals_existed_stops_with_a_clear_message(bm25_run, data_dir):
    score(bm25_run, data_dir)
    summary_path = bm25_run / "summary.json"
    old = json.loads(summary_path.read_text(encoding="utf-8"))
    del old["ci_paper"]
    summary_path.write_text(json.dumps(old), encoding="utf-8")

    with pytest.raises(SystemExit, match="score it again"):
        main(["--compare", str(bm25_run), "--ci"])


def test_paired_prints_the_diff_its_interval_and_a_verdict_for_each_metric(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    capsys.readouterr()

    main(["--paired", str(weak), str(strong), "--data", str(two_papers)])
    out = capsys.readouterr().out
    rows = output_rows(out)
    # The figure-only q4 is left out: 5 headline questions remain.
    assert "5 shared headline questions from 2 papers, 0 dropped" in out
    assert "+100.0 pp" in rows["accuracy"] and "[+100.0, +100.0]" in rows["accuracy"]
    # With no A/A pair, every verdict says that no A/A gap was checked.
    assert rows["accuracy"].endswith("  clear difference (no A/A gap)")
    assert rows["hit@10"].endswith("  clear difference (no A/A gap)")
    assert "+0.0 pp" in rows["wrong_state_rate"]
    assert rows["wrong_state_rate"].endswith("no clear difference (no A/A gap)")
    # Abstention differs only on gold_b. A resample that draws gold_a twice shows no difference, so 0 is in it.
    assert "+50.0 pp" in rows["abstention_accuracy"] and "[+0.0, +100.0]" in rows["abstention_accuracy"]
    assert rows["abstention_accuracy"].endswith("no clear difference (no A/A gap)")
    assert "No A/A pair given" in out
    assert "skipped" not in out


def test_aa_prints_the_gap_table(two_papers, capsys):
    strong = scored_run(two_papers, "strong", strong_lines())
    again = strong_lines()
    again[4] = answer("q5", [GOLD_B_TEXT, DISTRACTOR_TEXT], 999.0, "HV", [GOLD_B_TEXT])  # the rerun misses q5
    strong_again = scored_run(two_papers, "strong-again", again)
    capsys.readouterr()

    main(["--aa", str(strong), str(strong_again), "--data", str(two_papers)])
    out = capsys.readouterr().out
    rows = output_rows(out)
    assert "A/A" in out and "WARNING" not in out
    # The rerun is right on 2 of the 3 answerable questions instead of 3: a gap of 33.3 points.
    assert "-33.3 pp" in rows["accuracy"] and rows["accuracy"].endswith("33.3 pp")
    assert rows["abstention_accuracy"].endswith("0.0 pp")


def test_aa_warns_when_the_two_runs_do_not_have_identical_configs(two_papers, capsys):
    strong = scored_run(two_papers, "strong", strong_lines())
    other_k = scored_run(two_papers, "strong-k5", strong_lines(), k=5)
    capsys.readouterr()

    main(["--aa", str(strong), str(other_k), "--data", str(two_papers)])
    assert "the A/A runs differ in k" in capsys.readouterr().out


def set_contexts(run_dir: Path, path: str, sha256: str) -> None:
    """Record in a run's config that it read the contexts file at path, whose hash is sha256."""
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config["args"]["contexts"] = path
    config["contexts"] = {"path": path, "sha256": sha256, "n_with_context": 3}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_aa_warns_when_the_contexts_differ_but_not_when_only_their_path_differs(two_papers, capsys):
    x = scored_run(two_papers, "ctx", strong_lines())
    x2 = scored_run(two_papers, "ctx-again", strong_lines())
    # The same file, copied to another folder for the second run.
    set_contexts(x, "/one/contexts.jsonl", "aaaaaaaaaaaaaaaa")
    set_contexts(x2, "/two/contexts.jsonl", "aaaaaaaaaaaaaaaa")
    capsys.readouterr()
    main(["--aa", str(x), str(x2), "--data", str(two_papers)])
    assert "WARNING" not in capsys.readouterr().out

    # Another contexts file: the gap is not pure noise.
    set_contexts(x2, "/two/contexts.jsonl", "bbbbbbbbbbbbbbbb")
    main(["--aa", str(x), str(x2), "--data", str(two_papers)])
    assert "the A/A runs differ in contexts_sha256" in capsys.readouterr().out


def test_aa_warns_when_one_folder_is_given_twice(two_papers, capsys):
    strong = scored_run(two_papers, "strong", strong_lines())
    capsys.readouterr()

    main(["--aa", str(strong), str(strong), "--data", str(two_papers)])
    assert "the A/A runs are one folder" in capsys.readouterr().out


def test_paired_with_an_aa_pair_calls_a_difference_within_the_aa_gap_no_clear_difference(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    strong_again = scored_run(two_papers, "strong-again", strong_lines())
    capsys.readouterr()

    # Identical reruns: every gap is 0, so the clear differences stay clear.
    main(["--paired", str(weak), str(strong), "--aa", str(strong), str(strong_again), "--data", str(two_papers)])
    rows = output_rows(capsys.readouterr().out)
    assert re.search(r" 0\.0 pp +clear difference$", rows["accuracy"])

    # Here the "A/A" pair is as far apart as weak and strong, so no difference is above its noise floor.
    main(["--paired", str(weak), str(strong), "--aa", str(weak), str(strong), "--data", str(two_papers)])
    rows = output_rows(capsys.readouterr().out)
    assert "[+100.0, +100.0]" in rows["accuracy"]
    assert re.search(r" 100\.0 pp +no clear difference$", rows["accuracy"])


def test_paired_and_aa_need_data(bm25_run, closed_book_run, capsys):
    with pytest.raises(SystemExit):
        main(["--paired", str(bm25_run), str(closed_book_run)])
    assert "--run, --paired and --aa need --data" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--aa", str(bm25_run), str(closed_book_run)])
    assert "--run, --paired and --aa need --data" in capsys.readouterr().err


def test_loo_goes_with_paired(bm25_run, closed_book_run, capsys):
    with pytest.raises(SystemExit):
        main(["--compare", str(bm25_run), "--loo"])
    assert "--loo goes with --paired" in capsys.readouterr().err


def test_paired_on_an_unscored_run_stops_with_a_clear_message(bm25_run, closed_book_run, data_dir):
    score(bm25_run, data_dir)
    with pytest.raises(SystemExit, match="score it first"):
        main(["--paired", str(bm25_run), str(closed_book_run), "--data", str(data_dir)])


def test_a_metric_one_run_cannot_measure_has_no_paired_verdict(bm25_run, closed_book_run, data_dir, capsys):
    score(bm25_run, data_dir)
    score(closed_book_run, data_dir)
    capsys.readouterr()

    main(["--paired", str(closed_book_run), str(bm25_run), "--data", str(data_dir)])
    rows = output_rows(capsys.readouterr().out)
    # A closed-book run retrieves nothing, so its hit@10 cannot be measured.
    assert rows["hit@10"].endswith("not measurable")


# --- Fix round 1: the A/A pair must fit the A/B pair, leave one paper out, skipped resamples ---


def test_an_aa_pair_on_another_split_stops_with_a_clear_message(two_papers):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    on_test = scored_run(two_papers, "strong-test", strong_lines(), split="test")
    on_test_again = scored_run(two_papers, "strong-test-again", strong_lines(), split="test")

    # Its gaps would all be "-", and the verdicts would quietly read only the interval.
    with pytest.raises(SystemExit, match="split"):
        main(["--paired", str(weak), str(strong), "--aa", str(on_test), str(on_test_again), "--data", str(two_papers)])
    with pytest.raises(SystemExit, match="split"):
        main(["--aa", str(strong), str(on_test), "--data", str(two_papers)])


def test_an_aa_pair_that_shares_under_90_percent_of_the_ab_questions_gets_a_warning(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    short = scored_run(two_papers, "strong-short", strong_lines()[:4])  # q1 to q4: 3 of the 5 headline questions
    capsys.readouterr()

    main(["--paired", str(weak), str(strong), "--aa", str(strong), str(short), "--data", str(two_papers)])
    assert "the A/A pair shares only 3 of the 5 questions of the A/B pair" in capsys.readouterr().out

    full = scored_run(two_papers, "strong-full", strong_lines())
    capsys.readouterr()
    main(["--paired", str(weak), str(strong), "--aa", str(strong), str(full), "--data", str(two_papers)])
    assert "WARNING" not in capsys.readouterr().out


def test_a_verdict_whose_aa_gap_is_missing_says_so(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    strong = scored_run(two_papers, "strong", strong_lines())
    closed = scored_run(two_papers, "closed", closed_lines(), k=0)
    closed_again = scored_run(two_papers, "closed-again", closed_lines(), k=0)
    capsys.readouterr()

    # Closed-book runs have no hit@10, so this A/A pair gives no gap for it.
    main(["--paired", str(weak), str(strong), "--aa", str(closed), str(closed_again), "--data", str(two_papers)])
    rows = output_rows(capsys.readouterr().out)
    assert re.search(r" 0\.0 pp +clear difference$", rows["accuracy"])
    assert rows["hit@10"].endswith("  clear difference (no A/A gap)")


def test_paired_describes_how_much_single_papers_matter_for_accuracy(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    mid = scored_run(two_papers, "mid", mid_lines())
    capsys.readouterr()

    main(["--paired", str(weak), str(mid), "--data", str(two_papers)])
    out = capsys.readouterr().out
    # mid beats weak on gold_a (2 of 2 against 0 of 2) and ties on gold_b (0 of 1 each).
    assert "B is better on 1 of 2 papers, tied on 1, worse on 0" in out
    # Without gold_a, B - A is 0; without gold_b, it is +100 points.
    assert "With one paper left out, B - A ranges from +0.0 to +100.0 pp" in out
    # The full verdict is "no clear difference": a resample that draws gold_b twice shows no difference. It still
    # holds without gold_a, but not without gold_b.
    assert 'The verdict "no clear difference" holds in 1 of 2' in out
    assert "not a second verdict rule" in out
    # Only --loo prints the line of each left-out paper.
    assert "gold_a" not in output_rows(out)

    main(["--paired", str(weak), str(mid), "--data", str(two_papers), "--loo"])
    rows = output_rows(capsys.readouterr().out)
    assert "+0.0 pp" in rows["gold_a"] and "[+0.0, +0.0]" in rows["gold_a"]
    assert rows["gold_a"].endswith("no clear difference (no A/A gap)")
    assert "+100.0 pp" in rows["gold_b"] and rows["gold_b"].endswith("  clear difference (no A/A gap)")


def test_every_table_notes_resamples_that_were_skipped(two_papers, capsys):
    weak = scored_run(two_papers, "weak", weak_lines())
    abstainer = scored_run(two_papers, "abstainer", abstainer_lines())
    capsys.readouterr()

    main(["--compare", str(weak), str(abstainer), "--ci"])
    out = capsys.readouterr().out
    # A draw of gold_b twice has no answer with a value, so it has no citation_ok_rate: about 1 draw in 4.
    note = re.search(r"abstainer, citation_ok_rate: (\d+) of 2000 resamples had no value and were skipped", out)
    assert note and 350 < int(note.group(1)) < 650
    assert "weak, citation_ok_rate" not in out

    main(["--paired", str(weak), str(abstainer), "--data", str(two_papers)])
    assert re.search(
        r"B - A, citation_ok_rate: \d+ of 2000 resamples had no value and were skipped", capsys.readouterr().out
    )

    main(["--aa", str(weak), str(abstainer), "--data", str(two_papers)])
    assert re.search(r"X2 - X, citation_ok_rate: \d+ of 2000 resamples", capsys.readouterr().out)


# --- a run of the exploratory v2 retriever ---


class SameVectorEncoder:
    """A stand-in for the embedding model: every text gets the same vector, so dense ties and orders by chunk id."""

    max_seq_length = 512

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4), dtype=np.float32)

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


def test_a_v2_run_with_neighbours_is_scored_from_its_first_k_only(data_dir, monkeypatch):
    # With neighbours=1 a v2 run returns k chunks and then their neighbours. score.py needs no change: run_k is the
    # run's k, so hit@k reads the first k, and hit@5 and hit@10 stay null for a run with k = 1.
    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", lambda model_name, device: SameVectorEncoder())
    args = ["--data", str(data_dir), "--runs-dir", str(data_dir.parent / "runs"), "--run-id", "v2", "--k", "1"]
    run_slice.main([*args, "--retriever", "v2", "--v2", "context_in=none,neighbours=1"])
    run_dir = data_dir.parent / "runs" / "v2"
    answers = {line["qid"]: line for line in read_lines(run_dir / "answers.jsonl")}
    # The text chunk comes first for q1 and q2, and the table follows as its neighbour.
    assert answers["q1"]["retrieved_chunk_ids"] == [GOLD_TEXT, GOLD_TABLE]
    assert answers["q2"]["retrieved_chunk_ids"] == [GOLD_TEXT, GOLD_TABLE]

    score(run_dir, data_dir)
    scores = {line["qid"]: line for line in read_lines(run_dir / "scores.jsonl")}
    # q1's gold chunk is the table, which came after k = 1 as a neighbour: a miss at k. q2's quote is in the text.
    assert (scores["q1"]["hit1"], scores["q2"]["hit1"]) == (False, True)
    assert all(scores[qid]["hit5"] is None and scores[qid]["hit10"] is None for qid in scores)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert (summary["retriever"], summary["k"]) == ("v2", 1)
    assert summary["by_split"]["dev"]["hit@1"] == 0.5


def test_a_test2_summary_is_labelled_silver_and_its_table_says_so(data_dir, capsys):
    path = data_dir / "questions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r | {"split": "test2"}) + "\n" for r in records), encoding="utf-8")
    lines = [answer("q1", [GOLD_TABLE, GOLD_TEXT, DISTRACTOR_TEXT], 350.0, "HV", [GOLD_TABLE])]
    run_dir = make_run(data_dir, "silver", 3, lines, split="test2")
    score(run_dir, data_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "test2" and summary["labels"] == "silver"
    assert SILVER_NOTE in capsys.readouterr().out


def test_a_dev_summary_is_labelled_litxbench(bm25_run, data_dir, capsys):
    score(bm25_run, data_dir)
    summary = json.loads((bm25_run / "summary.json").read_text(encoding="utf-8"))
    assert summary["labels"] == "litxbench" and SILVER_NOTE not in capsys.readouterr().out


def test_compare_warns_when_silver_and_litxbench_runs_share_a_table():
    def summary(name, split):
        return {
            "run": name,
            "retriever": "bm25",
            "k": 10,
            "split": split,
            "cost_usd": None,
            "warnings": [],
            "by_split": {split: {"n": 1}},
        }

    text = format_comparison([summary("a", "test"), summary("b", "test2")])
    assert MIXED_WARNING in text and SILVER_NOTE in text
    assert MIXED_WARNING not in format_comparison([summary("a", "test"), summary("c", "dev")])
    only_silver = format_comparison([summary("b", "test2")])
    assert SILVER_NOTE in only_silver and MIXED_WARNING not in only_silver


def test_paired_and_aa_tables_of_test2_runs_carry_the_silver_note(data_dir, capsys):
    path = data_dir / "questions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r | {"split": "test2"}) + "\n" for r in records), encoding="utf-8")
    lines = [answer("q1", [GOLD_TABLE, GOLD_TEXT, DISTRACTOR_TEXT], 350.0, "HV", [GOLD_TABLE])]
    runs = [make_run(data_dir, name, 3, lines, split="test2") for name in ("s1", "s2")]
    for run_dir in runs:
        score(run_dir, data_dir)
    capsys.readouterr()
    main(["--paired", str(runs[0]), str(runs[1]), "--data", str(data_dir)])
    assert SILVER_NOTE in capsys.readouterr().out
    main(["--aa", str(runs[0]), str(runs[1]), "--data", str(data_dir)])
    assert SILVER_NOTE in capsys.readouterr().out
