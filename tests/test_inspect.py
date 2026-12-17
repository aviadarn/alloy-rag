import json
import subprocess
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import alloy_rag.retrieval
from alloy_rag.chunking import load_corpus
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.inspect import (
    TEST_BANNER,
    commit_warning,
    failed_qids,
    has_gold_value,
    load_inspection,
    main,
    question_view,
)
from alloy_rag.retrieval import BM25Retriever, DenseRetriever
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import score_run
from alloy_rag.scoring import score_answer
from alloy_rag.tokenize import tokenize

# The chunks of GOLD_A are the intro text (0000), Table 1 with its caption (0001, the gold chunk of the hardness
# questions) and the discussion (0002), which writes the gold value 350 too.
GOLD_A = """## Hardness of CoCrFeNiMo0.2 after annealing

CoCrFeNiMo0.2 was cast and then annealed at 700 °C for 72 h.

Table 1. Vickers hardness of the annealed alloy.

| Alloy | Hardness (HV) |
| --- | --- |
| CoCrFeNiMo0.2 | 350 |

## Discussion

The annealed alloy reached 350 HV because of fine precipitates [12].
"""
DIST_X = """## Wear of CoCrFeNi coatings

The laser-clad CoCrFeNi coating reached 160 HV after annealing.
"""
DIST_Y = """## Corrosion of Al0.5CoCrFeNi

Al0.5CoCrFeNi was cold rolled. Its corrosion rate was 0.12 mm per year.
"""
INTRO, TABLE, DISCUSSION = "gold_a::0000", "gold_a::0001", "gold_a::0002"
WEAR, CORROSION = "dist_x::0000", "dist_y::0000"

HARDNESS = {
    "qid": "q1",
    "paper_id": "gold_a",
    "question": "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 350.0,
    "gold_unit": "HV",
    "qualifier": "EXACT",
    "sibling_values": [],
    "source": "Table 1",
    "source_type": "table",
    "answerable": True,
    "split": "dev",
    "figure_only": False,
}
UNANSWERABLE = HARDNESS | {
    "gold_value": None,
    "qualifier": "",
    "source": "",
    "source_type": "",
    "answerable": False,
}
QUESTIONS = [
    HARDNESS,  # q1: a wrong value, so it fails
    HARDNESS | {"qid": "q2", "question": "What Vickers hardness did annealed CoCrFeNiMo0.2 reach?"},  # right
    UNANSWERABLE | {"qid": "q3", "question": "What is the elongation of CoCrFeNiMo0.2?"},  # abstains: right
    UNANSWERABLE | {"qid": "q4", "question": "What is the density of CoCrFeNiMo0.2?"},  # gives a value: fails
    HARDNESS | {"qid": "q5", "source": "Figure 2", "source_type": "figure", "figure_only": True},  # wrong, skipped
    HARDNESS | {"qid": "q6", "question": "How hard is CoCrFeNiMo0.2 after annealing?"},  # abstains: fails
]
FAILED = ["q1", "q4", "q6"]


def answer(qid: str, retrieved: list[str], value=None, unit=None, cited=(), not_found=False) -> dict:
    return {
        "qid": qid,
        "paper_id": "gold_a",
        "retrieved_chunk_ids": retrieved,
        "retrieved_scores": [round(1.0 - 0.1 * rank, 6) for rank in range(len(retrieved))],
        "value": value,
        "unit": unit,
        "cited_chunk_ids": list(cited),
        "not_found": not_found,
        "stop_reason": "end_turn",
        "error": None,
    }


ANSWERS = [
    answer("q1", [DISCUSSION, WEAR, INTRO], 300.0, "HV", [INTRO]),
    answer("q2", [TABLE, DISCUSSION, INTRO], 350.0, "HV", [TABLE]),
    answer("q3", [INTRO, WEAR, CORROSION], not_found=True),
    answer("q4", [INTRO, WEAR, CORROSION], 8.1, "g/cm3", [INTRO]),
    answer("q5", [INTRO, WEAR, CORROSION], 340.0, "HV", [INTRO]),
    answer("q6", [TABLE, WEAR, CORROSION], not_found=True),
]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir(parents=True)
    (data / "papers" / "gold" / "gold_a.md").write_text(GOLD_A, encoding="utf-8")
    (data / "papers" / "distractors" / "dist_x.md").write_text(DIST_X, encoding="utf-8")
    (data / "papers" / "distractors" / "dist_y.md").write_text(DIST_Y, encoding="utf-8")
    (data / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8")
    return data


def make_run(
    data_dir: Path,
    run_id: str,
    answers: list[dict] = ANSWERS,
    retriever: str = "bm25",
    split: str = "dev",
    k: int = 3,
    extra_args: dict | None = None,
    contexts: dict | None = None,
) -> Path:
    """A run folder as run_slice writes it: config.json and answers.jsonl."""
    run_dir = data_dir.parent / "runs" / run_id
    run_dir.mkdir(parents=True)
    args = {"run_id": run_id, "split": split, "k": k, "retriever": retriever, "chunking": "section", "device": "cpu"}
    config = {"args": args | (extra_args or {}), "data_sha256": data_fingerprint(data_dir), "contexts": contexts}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(line) + "\n" for line in answers), encoding="utf-8")
    return run_dir


def flags_of(view: dict) -> dict[str, set[str]]:
    """The flags of each retrieved chunk, by chunk id."""
    names = ("gold", "has_value", "cited", "same_paper")
    return {row["chunk_id"]: {name for name in names if row[name]} for row in view["retrieved"]}


# --- The question view ---


def test_the_question_view_marks_gold_has_value_cited_and_same_paper(data_dir):
    inspection = load_inspection(make_run(data_dir, "bm25"), data_dir)

    q1 = question_view(inspection, "q1")
    assert [row["rank"] for row in q1["retrieved"]] == [1, 2, 3]
    assert flags_of(q1) == {DISCUSSION: {"has_value", "same_paper"}, WEAR: set(), INTRO: {"cited", "same_paper"}}
    assert q1["gold_chunk_ids"] == [TABLE]
    assert q1["gold_rank_in_run"] is None  # the gold table is not in the run's top 3

    q6 = question_view(inspection, "q6")
    assert flags_of(q6)[TABLE] == {"gold", "has_value", "same_paper"}
    assert q6["gold_rank_in_run"] == 1


def test_the_question_view_shows_the_section_score_and_first_words_of_each_chunk(data_dir):
    view = question_view(load_inspection(make_run(data_dir, "bm25"), data_dir), "q1")
    first = view["retrieved"][0]
    assert first["section"] == "Discussion"
    assert first["score"] == 1.0
    assert first["preview"] == "The annealed alloy reached 350 HV because of fine precipitates [12]."


def test_has_value_agrees_with_value_at_1_of_the_scorer(data_dir):
    chunks = load_corpus(data_dir)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    gold_ids = locate_gold_chunks(HARDNESS, chunks_by_paper(chunks))
    for chunk in chunks_by_paper(chunks)["gold_a"]:
        row = {"retrieved_chunk_ids": [chunk.chunk_id]}
        assert has_gold_value(HARDNESS, chunk.body) == score_answer(HARDNESS, row, by_id, gold_ids)["value1"]


def test_has_value_skips_label_numbers_and_unanswerable_questions():
    assert not has_gold_value(HARDNESS | {"gold_value": 12.0}, "fine precipitates [12].")
    assert not has_gold_value(HARDNESS | {"gold_value": 1.0}, "Table 1. Vickers hardness")
    assert has_gold_value(HARDNESS | {"gold_value": 1311.0}, "it reached 1,311 MPa")
    assert not has_gold_value(UNANSWERABLE, "it reached 350 HV")


def test_the_neighbours_of_the_gold_chunk_are_reported_with_their_retrieved_rank(data_dir):
    inspection = load_inspection(make_run(data_dir, "bm25"), data_dir)

    [gold] = question_view(inspection, "q1")["gold_chunks"]
    assert gold["chunk_id"] == TABLE
    assert gold["before"]["chunk_id"] == INTRO and gold["before"]["retrieved_rank"] == 3
    assert gold["after"]["chunk_id"] == DISCUSSION and gold["after"]["retrieved_rank"] == 1

    [gold] = question_view(inspection, "q6")["gold_chunks"]
    assert gold["before"]["retrieved_rank"] is None and gold["after"]["retrieved_rank"] is None


def test_the_first_chunk_of_a_paper_has_no_chunk_before_it(data_dir):
    first = HARDNESS | {"qid": "q7", "source": "CoCrFeNiMo0.2 was cast and then annealed", "source_type": "quote"}
    (data_dir / "questions.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in [*QUESTIONS, first]), encoding="utf-8"
    )
    run_dir = make_run(data_dir, "bm25", answers=[*ANSWERS, answer("q7", [WEAR], 300.0, "HV")])
    [gold] = question_view(load_inspection(run_dir, data_dir), "q7")["gold_chunks"]
    assert gold["chunk_id"] == INTRO and gold["before"] is None and gold["after"]["chunk_id"] == TABLE


def test_the_gold_chunk_shows_its_header_and_first_25_words(data_dir):
    [gold] = question_view(load_inspection(make_run(data_dir, "bm25"), data_dir), "q1")["gold_chunks"]
    assert gold["header"].startswith("[Paper: Hardness of CoCrFeNiMo0.2")
    assert gold["preview"].startswith("Table 1. Vickers hardness of the annealed alloy.")
    assert len(gold["preview"].split()) <= 25


def test_token_overlap_lists_shared_and_missing_question_tokens_for_bm25_runs(data_dir):
    [gold] = question_view(load_inspection(make_run(data_dir, "bm25"), data_dir), "q1")["gold_chunks"]
    tokens = gold["tokens"]
    assert {"vickers", "hardness", "cocrfenimo0.2"} <= set(tokens["shared"])
    assert {"700°c", "72h"} <= set(tokens["missing"])  # the table never says how the alloy was annealed
    # Each question token is in exactly one of the two lists.
    assert sorted(tokens["shared"] + tokens["missing"]) == sorted(set(tokenize(HARDNESS["question"])))


def test_a_dense_run_shows_no_token_overlap(data_dir):
    [gold] = question_view(load_inspection(make_run(data_dir, "dense", retriever="dense"), data_dir), "q1")[
        "gold_chunks"
    ]
    assert gold["tokens"] is None


def test_the_text_view_prints_the_question_the_gold_value_and_the_answer(data_dir, capsys):
    run_dir = make_run(data_dir, "bm25")
    main(["--run", str(run_dir), "--data", str(data_dir), "--qid", "q1"])
    out = capsys.readouterr().out
    assert HARDNESS["question"] in out
    assert "350.0 HV" in out
    assert "answer: 300.0 HV" in out
    assert "gold_a::0002" in out and "has_value" in out and "cited" in out
    assert TEST_BANNER not in out


# --- The failures list ---


def test_failures_lists_exactly_the_failed_headline_questions(data_dir):
    inspection = load_inspection(make_run(data_dir, "bm25"), data_dir)
    assert failed_qids(inspection) == FAILED  # q5 is figure-only, so it is left out


def test_failures_reads_the_scorer_rows_when_scores_jsonl_exists(data_dir):
    run_dir = make_run(data_dir, "bm25")
    score_run(run_dir, data_dir)
    assert failed_qids(load_inspection(run_dir, data_dir)) == FAILED

    # The rows of scores.jsonl are what counts: a row that says q2 is wrong makes q2 a failure.
    rows = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row | {"correct": False} if row["qid"] == "q2" else row for row in rows]
    (run_dir / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert failed_qids(load_inspection(run_dir, data_dir)) == ["q1", "q2", "q4", "q6"]


@pytest.mark.parametrize("rank, text", [(None, "no"), (3, "#3"), (4, "no, but passed on at #4")])
def test_a_gold_chunk_below_the_top_k_is_not_shown_as_in_the_top_k(rank, text):
    view = {"gold_chunk_ids": ["a"], "gold_rank_in_run": rank, "k": 3}
    assert alloy_rag.inspect._gold_in_top_k(view) == text


def test_a_retrieval_only_run_fails_the_questions_whose_gold_chunk_is_not_in_the_top_k(data_dir):
    keys = ("qid", "paper_id", "retrieved_chunk_ids", "retrieved_scores")
    lines = [{key: line[key] for key in keys} for line in ANSWERS]
    inspection = load_inspection(make_run(data_dir, "search-only", answers=lines), data_dir)
    # q1 misses the gold table. q3 and q4 have no gold chunk, and q5 is figure-only.
    assert failed_qids(inspection) == ["q1"]
    assert any("no answers" in note for note in inspection.notes)


def test_the_failures_output_prints_one_summary_line_per_failed_question_first(data_dir, capsys):
    main(["--run", str(make_run(data_dir, "bm25")), "--data", str(data_dir), "--failures"])
    lines = capsys.readouterr().out.splitlines()
    summary = [line for line in lines if line.startswith("q")]
    assert [line.split()[0] for line in summary[:3]] == FAILED
    assert "gold in top 3: no" in summary[0] and "not_found false" in summary[0]
    assert "gold in top 3: #1" in summary[2] and "not_found true" in summary[2]
    assert "== q5" not in "\n".join(lines)


# --- The deep rank ---


class BagEncoder:
    """A stand-in for the embedding model: a hashed bag of words, so texts that share words point the same way."""

    max_seq_length = 512

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.encode()) % 64] += 1
        return vectors

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


@pytest.fixture
def fake_encoder(monkeypatch):
    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", lambda model_name, device: BagEncoder())


def manual_ranks(data_dir: Path, question: str, gold: str, dense_weight: float) -> dict[str, int]:
    """The gold chunk's rank in BM25 alone, in dense alone, and in their weighted RRF, worked out here by hand."""
    chunks = load_corpus(data_dir)
    bm25 = [chunk.chunk_id for chunk, _ in BM25Retriever(chunks).search(question, 200)]
    dense = [chunk.chunk_id for chunk, _ in DenseRetriever(chunks, encoder=BagEncoder()).search(question, 200)]
    fused = defaultdict(float)
    for weight, ids in [(1.0, bm25), (dense_weight, dense)]:
        for rank, chunk_id in enumerate(ids[:100], start=1):
            fused[chunk_id] += weight / (60 + rank)
    order = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))
    return {"BM25": bm25.index(gold) + 1, "dense": dense.index(gold) + 1, "fused": order.index(gold) + 1}


@pytest.mark.parametrize("dense_weight", [1.0, 3.0])
def test_the_deep_rank_matches_bm25_dense_and_their_manual_rrf(data_dir, fake_encoder, tmp_path, dense_weight):
    run_dir = make_run(data_dir, "hybrid", retriever="hybrid", extra_args={"dense_weight": dense_weight})
    inspection = load_inspection(run_dir, data_dir)
    view = question_view(inspection, "q1", deep=inspection.deep_ranker(tmp_path / "cache"))

    deep = view["deep"]
    assert deep["lists"] == ["BM25", "dense", "fused"]
    assert deep["ranks"][TABLE] == manual_ranks(data_dir, HARDNESS["question"], TABLE, dense_weight)


def test_the_deep_rank_of_a_bm25_run_is_its_bm25_rank(data_dir):
    chunks = load_corpus(data_dir)
    bm25 = BM25Retriever(chunks).search(HARDNESS["question"], 200)
    stored = answer("q1", [chunk.chunk_id for chunk, _ in bm25[:3]], 300.0, "HV")
    inspection = load_inspection(make_run(data_dir, "bm25", answers=[stored]), data_dir)
    deep = question_view(inspection, "q1", deep=inspection.deep_ranker(None))["deep"]

    assert deep["lists"] == ["BM25"]
    assert deep["ranks"][TABLE] == {"BM25": [chunk.chunk_id for chunk, _ in bm25].index(TABLE) + 1}
    assert deep["rebuilt_matches_run"] is True


@pytest.mark.parametrize("extra, expected", [({}, False), ({"family_names": True}, True)])
def test_the_deep_rank_reads_family_names_only_when_the_run_did(data_dir, monkeypatch, extra, expected):
    seen = {}
    monkeypatch.setattr(alloy_rag.inspect, "make_retriever", lambda *args, **options: seen.update(options))
    load_inspection(make_run(data_dir, "bm25", extra_args=extra), data_dir).deep_ranker(None)
    assert seen["family_names"] is expected


def test_the_deep_rank_says_when_the_rebuilt_search_differs_from_the_run(data_dir, capsys):
    run_dir = make_run(data_dir, "bm25")  # its stored lists are made up, so the rebuilt top 3 differs
    main(["--run", str(run_dir), "--data", str(data_dir), "--qid", "q1", "--deep"])
    out = capsys.readouterr().out
    assert "BM25 #" in out
    assert "differs from the run's stored top 3" in out


def test_the_deep_text_explains_the_fused_score(data_dir, fake_encoder, tmp_path, capsys):
    run_dir = make_run(data_dir, "hybrid", retriever="hybrid")
    main(["--run", str(run_dir), "--data", str(data_dir), "--qid", "q1", "--deep", "--cache-dir", str(tmp_path)])
    out = capsys.readouterr().out
    ranks = manual_ranks(data_dir, HARDNESS["question"], TABLE, 1.0)
    assert f"BM25 #{ranks['BM25']}, dense #{ranks['dense']}, fused #{ranks['fused']}" in out
    assert f"1/(60+{ranks['BM25']}) + 1/(60+{ranks['dense']})" in out


def test_a_missing_contexts_file_gives_a_note_not_a_crash(data_dir, fake_encoder, tmp_path, capsys):
    contexts = {"path": str(tmp_path / "missing.jsonl"), "sha256": "0123456789abcdef", "n_with_context": 5}
    run_dir = make_run(data_dir, "ctx", retriever="hybrid", contexts=contexts)
    main(["--run", str(run_dir), "--data", str(data_dir), "--qid", "q1", "--deep", "--cache-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "missing.jsonl" in out and "deep rank skipped" in out
    assert HARDNESS["question"] in out  # the rest of the view is still there


def test_closed_book_runs_have_no_deep_rank(data_dir, capsys):
    run_dir = make_run(data_dir, "none", answers=[answer("q1", [], 300.0, "HV")], retriever="none", k=0)
    main(["--run", str(run_dir), "--data", str(data_dir), "--qid", "q1", "--deep"])
    assert "deep rank skipped" in capsys.readouterr().out


# --- The test-split guard ---


def test_the_test_split_banner_tops_every_output(data_dir, tmp_path, capsys):
    run_dir = make_run(data_dir, "test-run", split="test")
    for mode in (["--qid", "q1"], ["--failures"]):
        main(["--run", str(run_dir), "--data", str(data_dir), *mode])
        assert capsys.readouterr().out.splitlines()[0] == TEST_BANNER
    page = tmp_path / "page.html"
    main(["--run", str(run_dir), "--data", str(data_dir), "--html", str(page)])
    assert capsys.readouterr().out.splitlines()[0] == TEST_BANNER
    assert TEST_BANNER in page.read_text(encoding="utf-8")


# --- The HTML page ---


def test_the_html_page_is_self_contained_lists_every_failed_qid_and_highlights_the_gold_value(data_dir, tmp_path):
    page = tmp_path / "page.html"
    main(["--run", str(make_run(data_dir, "bm25")), "--data", str(data_dir), "--html", str(page)])
    html = page.read_text(encoding="utf-8")

    assert "<script" not in html and "<link" not in html
    for qid in FAILED:
        assert f'href="#{qid}"' in html and f'id="{qid}"' in html
    assert 'id="q2"' not in html and 'id="q5"' not in html  # right, and figure-only
    assert "| CoCrFeNiMo0.2 | <mark>350</mark> |" in html  # the full gold table, with the value marked
    assert "<details" in html
    assert TEST_BANNER not in html


def test_the_html_page_with_all_has_every_question_and_is_deterministic(data_dir, tmp_path):
    run_dir = make_run(data_dir, "bm25")
    pages = [tmp_path / "a.html", tmp_path / "b.html"]
    for page in pages:
        main(["--run", str(run_dir), "--data", str(data_dir), "--html", str(page), "--all"])
    html = pages[0].read_text(encoding="utf-8")
    assert all(f'id="{q["qid"]}"' in html for q in QUESTIONS)
    assert html == pages[1].read_text(encoding="utf-8")


def test_the_html_page_goes_into_the_run_folder_by_default(data_dir):
    run_dir = make_run(data_dir, "bm25")
    main(["--run", str(run_dir), "--data", str(data_dir), "--html"])
    assert (run_dir / "inspect.html").exists()


def test_the_html_escapes_paper_text(data_dir, tmp_path):
    (data_dir / "papers" / "distractors" / "dist_x.md").write_text(
        DIST_X.replace("160 HV", "160 HV <b>bold</b> & more"), encoding="utf-8"
    )
    page = tmp_path / "page.html"
    main(["--run", str(make_run(data_dir, "bm25")), "--data", str(data_dir), "--html", str(page)])
    html = page.read_text(encoding="utf-8")
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; more" in html and "<b>bold</b>" not in html


def git_repo(folder: Path) -> Path:
    """A new git work tree that ignores runs/, as this repository does."""
    folder.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    (folder / ".gitignore").write_text("runs/\n", encoding="utf-8")
    return folder


def test_an_html_page_that_git_could_commit_gets_a_loud_warning(data_dir, tmp_path, capsys):
    page = git_repo(tmp_path / "repo") / "page.html"
    main(["--run", str(make_run(data_dir, "bm25")), "--data", str(data_dir), "--html", str(page)])
    out = capsys.readouterr().out
    assert f"!!! WARNING: {page} is inside a git work tree and git does not ignore it." in out
    assert "paper text" in out and "never commit it" in out


def test_an_html_page_under_an_ignored_folder_or_outside_git_gets_no_warning(tmp_path):
    repo = git_repo(tmp_path / "repo")
    ignored = repo / "runs" / "dev-hybrid" / "inspect.html"
    ignored.parent.mkdir(parents=True)
    assert commit_warning(ignored) is None
    outside = tmp_path / "elsewhere" / "page.html"
    outside.parent.mkdir()
    assert commit_warning(outside) is None
    assert commit_warning(repo / "page.html") is not None
