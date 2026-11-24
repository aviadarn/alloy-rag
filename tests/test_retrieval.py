import pytest

import alloy_rag.retrieval
from alloy_rag.chunking import Chunk
from alloy_rag.retrieval import BM25Retriever, Retriever
from alloy_rag.tokenize import tokenize


def chunk(chunk_id: str, body: str, header: str = "") -> Chunk:
    """A chunk with no header unless asked, so its index_text is just the body."""
    return Chunk(chunk_id, chunk_id.split("::")[0], "Results", "text", header, body)


TOY = [
    chunk("d1::0000", "alloy hardness alloy"),  # 3 tokens
    chunk("d2::0000", "alloy strength"),  # 2 tokens
    chunk("d3::0000", "copper wire"),  # 2 tokens
]


def test_scores_match_the_formula_worked_by_hand():
    # N = 3 chunks, average length = 7/3, k1 = 1.5, b = 0.75. Query tokens: "alloy", "hardness".
    # IDF(alloy)    = ln((3 - 2 + 0.5) / (2 + 0.5) + 1) = ln(1.6)   = 0.470003629  (in 2 chunks)
    # IDF(hardness) = ln((3 - 1 + 0.5) / (1 + 0.5) + 1) = ln(8/3)   = 0.980829253  (in 1 chunk)
    # d1, length 3: alloy    0.470003629 * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / (7/3))) = 0.614958020
    #               hardness 0.980829253 * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / (7/3))) = 0.869089212
    # d2, length 2: alloy    0.470003629 * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / (7/3))) = 0.502293955
    # d3 shares no token with the query, so it scores 0 and is not returned.
    results = BM25Retriever(TOY).search("alloy hardness", k=10)

    assert [c.chunk_id for c, _ in results] == ["d1::0000", "d2::0000"]
    assert results[0][1] == pytest.approx(0.614958020 + 0.869089212, abs=1e-6)
    assert results[1][1] == pytest.approx(0.502293955, abs=1e-6)


def test_a_query_naming_an_alloy_and_a_temperature_ranks_the_chunk_with_both_first():
    chunks = [
        chunk("a::0000", "Hardness of CoCrFeNiMo0.2 annealed at 900 °C was measured."),
        chunk("b::0000", "Hardness of Al0.5CoCrFeNi annealed at 700 °C was measured."),
        chunk("c::0000", "Hardness of CoCrFeNiMo0.2 annealed at 700 °C was measured."),
        chunk("d::0000", "Grain size after rolling."),
    ]
    results = BM25Retriever(chunks).search("What is the hardness of CoCrFeNiMo0.2 after annealing at 700 °C?", k=3)
    assert results[0][0].chunk_id == "c::0000"
    assert results[0][1] > results[1][1]


def test_equal_scores_are_ordered_by_chunk_id():
    twins = [chunk("z::0000", "alloy hardness"), chunk("m::0000", "alloy hardness"), chunk("a::0000", "alloy hardness")]
    retriever = BM25Retriever(twins + [chunk("q::0000", "copper wire")])
    results = retriever.search("alloy hardness", k=3)
    assert [c.chunk_id for c, _ in results] == ["a::0000", "m::0000", "z::0000"]
    assert len({score for _, score in results}) == 1
    # The same query always gives the same answer, whatever order the chunks came in.
    reversed_retriever = BM25Retriever(list(reversed(twins)) + [chunk("q::0000", "copper wire")])
    assert reversed_retriever.search("alloy hardness", k=3) == results


def test_search_returns_at_most_k_chunks():
    chunks = [chunk(f"p{n}::0000", f"alloy sample {n}") for n in range(5)]
    assert len(BM25Retriever(chunks).search("alloy", k=3)) == 3


def test_the_header_is_indexed_so_a_table_is_found_by_its_paper_title():
    table = chunk("gold::0001", "| 700 °C | 840 ± 1 |", header="[Paper: Tensile tests of CoCrFeNiMo0.2 | Section: 3]")
    other = chunk("other::0001", "| 700 °C | 512 ± 4 |", header="[Paper: Corrosion of 316L steel | Section: 3]")
    results = BM25Retriever([other, table]).search("CoCrFeNiMo0.2 tested at 700 °C", k=2)
    assert results[0][0].chunk_id == "gold::0001"


def test_queries_and_chunks_go_through_the_same_tokenizer(monkeypatch):
    seen = []

    def spy(text: str) -> list[str]:
        seen.append(text)
        return tokenize(text)

    monkeypatch.setattr(alloy_rag.retrieval, "tokenize", spy)
    retriever = BM25Retriever(TOY)
    retriever.search("alloy hardness", k=1)
    assert seen == [c.index_text for c in TOY] + ["alloy hardness"]


def test_bm25_retriever_satisfies_the_retriever_protocol():
    retriever: Retriever = BM25Retriever(TOY)
    assert isinstance(retriever, Retriever)
