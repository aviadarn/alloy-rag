from test_corpus_scale import big  # noqa: F401 - a fixture
from test_retrieval import FakeEncoder

from alloy_rag.chunking import Chunk
from alloy_rag.gold_chunks import chunks_by_paper
from alloy_rag.paper_first import (
    best_chunks_of_papers,
    best_papers,
    format_report,
    rows_of,
    run,
    same_length_list,
    verdict,
    whole_papers,
)


def chunk(paper: str, n: int) -> Chunk:
    return Chunk(f"{paper}::{n:04d}", paper, "S", "text", "", f"body {n}")


A, B, C = ([chunk(paper, n) for n in range(4)] for paper in "ABC")
BY_PAPER = chunks_by_paper([*A, *B, *C])


def test_best_papers_counts_the_top_k_and_breaks_ties_by_rank():
    ranked = [B[0], A[0], A[1], B[1], C[0], C[1], C[2]]
    assert best_papers(ranked, 3, k=4) == ["B", "A"]  # C is below the top 4
    assert best_papers(ranked, 2, k=7) == ["C", "B"]


def test_whole_papers_gives_every_chunk_in_document_order():
    assert whole_papers([B[2], A[3], B[0]], BY_PAPER, 1) == B
    assert whole_papers([B[2], A[3], B[0]], BY_PAPER, 2) == [*B, *A]


def test_best_chunks_of_papers_keeps_the_fused_order_then_document_order():
    ranked = [B[2], C[0], A[3], B[0], A[1]]
    # A and C tie with one chunk each in the top 4, and C ranks higher.
    assert best_chunks_of_papers(ranked, BY_PAPER, 2, 4) == [B[2], A[3], B[0], A[1]]
    assert best_chunks_of_papers([B[2], A[0]], BY_PAPER, 1, 3) == [B[2], B[0], B[1]]


def test_the_control_never_gets_less_text_than_its_row():
    length = {c.chunk_id: n for c, n in zip([*A, *B], [5, 5, 5, 5, 3, 3, 3, 3])}
    ranked = [B[0], A[0], B[1], A[1]]
    assert same_length_list(ranked, 8, lambda c: length[c.chunk_id]) == ranked[:2]
    assert same_length_list(ranked, 9, lambda c: length[c.chunk_id]) == ranked[:3]
    assert same_length_list(ranked, 99, lambda c: length[c.chunk_id]) == ranked
    rows = rows_of(ranked, BY_PAPER, lambda c: length[c.chunk_id])
    assert rows["P1"] == B and rows["C1"] == ranked  # B has 12 tokens, and the first three chunks only 11


def test_verdict_needs_enough_net_wins_from_two_papers():
    paper_of = {f"q{n}": "A" if n < 6 else "B" for n in range(8)}
    wins = [f"q{n}" for n in range(8)]
    assert verdict({"wins": wins, "losses": ["x", "y", "z"]}, paper_of) == {"net": 5, "win_papers": 2, "passes": True}
    assert not verdict({"wins": wins, "losses": ["w", "x", "y", "z"]}, paper_of)["passes"]
    assert not verdict({"wins": wins[:6], "losses": []}, paper_of)["passes"]


def test_run_scores_both_corpora(big, tmp_path):  # noqa: F811
    result = run(big, tmp_path / "out", "cpu", FakeEncoder())
    assert [(c["corpus"], c["papers"]) for c in result["corpora"]] == [("base", 2), ("all", 4)]
    rows = result["corpora"][1]["rows"]
    assert set(rows) == {"H10", "P1", "P2", "P2-top20", "C1", "C2", "C20"}
    assert rows["P1"]["metrics"]["hit@ctx"] == 1.0
    for row, control in (("P1", "C1"), ("P2", "C2"), ("P2-top20", "C20")):
        tokens = [rows[name]["metrics"]["mean_index_tokens"] for name in (row, control)]
        every = sum(1 for _ in rows[control]["questions"][0]["passed"]) == 8  # the list ran out
        assert tokens[1] >= tokens[0] or every
    assert "## 4 papers" in format_report(result)
