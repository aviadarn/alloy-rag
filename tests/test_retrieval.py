import re
import zlib

import numpy as np
import pytest

import alloy_rag.retrieval
from alloy_rag.chunking import Chunk, chunk_paper
from alloy_rag.contextualize import with_contexts
from alloy_rag.gold_chunks import locate_gold_chunks
from alloy_rag.retrieval import (
    QUERY_PREFIX,
    RETRIEVER_NAMES,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    NullRetriever,
    OracleRetriever,
    QuestionAwareRetriever,
    RerankRetriever,
    Retriever,
    WholePaperRetriever,
    make_retriever,
    truncated_chunks,
)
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


# --- dense ---


class FakeEncoder:
    """A stand-in for a SentenceTransformer that needs no model: a hashed bag of words.

    Each word adds 1 to one of 256 slots, picked by a stable hash of the word, so texts that share words point the
    same way. The fake tokenizer gives one token per word, and max_seq_length is 8 tokens. Every call to encode is
    recorded, so a test can count them and see the exact texts.
    """

    max_seq_length = 8

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        return np.stack([bag_of_words(text) for text in texts])

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


def bag_of_words(text: str) -> np.ndarray:
    vector = np.zeros(256, dtype=np.float32)
    for word in text.lower().split():
        vector[zlib.crc32(word.encode()) % 256] += 1
    return vector


DOCS = [
    chunk("a::0000", "hardness of the annealed alloy"),
    chunk("b::0000", "corrosion rate in seawater"),
    chunk("c::0000", "grain size after cold rolling"),
]


def test_dense_ranks_the_nearest_chunk_first():
    results = DenseRetriever(DOCS, encoder=FakeEncoder()).search("corrosion rate", k=2)
    assert results[0][0].chunk_id == "b::0000"
    assert len(results) == 2
    assert results[0][1] > results[1][1]


def test_dense_scores_are_the_cosine_of_the_prefixed_query_and_the_chunk():
    results = DenseRetriever(DOCS, encoder=FakeEncoder()).search("corrosion rate", k=3)
    query = bag_of_words(QUERY_PREFIX + "corrosion rate")
    for found, score in results:
        doc = bag_of_words(found.index_text)
        cosine = float(query @ doc / (np.linalg.norm(query) * np.linalg.norm(doc)))
        assert score == pytest.approx(cosine, abs=1e-6)


def test_the_query_prefix_goes_on_queries_only():
    encoder = FakeEncoder()
    retriever = DenseRetriever(DOCS, encoder=encoder)
    assert encoder.calls == [[c.index_text for c in DOCS]]  # the chunks, with no prefix

    retriever.search("corrosion rate", k=1)
    assert encoder.calls[-1] == ["Represent this sentence for searching relevant passages: corrosion rate"]


def test_dense_orders_equal_scores_by_chunk_id():
    twins = [chunk("z::0000", "alloy hardness"), chunk("m::0000", "alloy hardness"), chunk("q::0000", "copper wire")]
    results = DenseRetriever(twins, encoder=FakeEncoder()).search("alloy hardness", k=2)
    assert [c.chunk_id for c, _ in results] == ["m::0000", "z::0000"]


def test_the_embedding_cache_is_written_once_and_reused(tmp_path):
    first = FakeEncoder()
    built = DenseRetriever(DOCS, encoder=first, cache_dir=tmp_path)
    assert len(first.calls) == 1
    files = [path.name for path in tmp_path.iterdir()]
    assert len(files) == 1  # the atomic write leaves no temporary file behind
    assert re.fullmatch(r"BAAI--bge-small-en-v1\.5-cpu-[0-9a-f]{16}\.npy", files[0])

    second = FakeEncoder()
    rebuilt = DenseRetriever(DOCS, encoder=second, cache_dir=tmp_path)
    assert second.calls == []  # every chunk vector came from the cache
    assert rebuilt.search("corrosion rate", k=3) == built.search("corrosion rate", k=3)


def test_a_failed_cache_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    def broken_save(file, array):
        file.write(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        alloy_rag.retrieval._save_atomically(np.zeros((2, 2), dtype=np.float32), tmp_path / "vectors.npy")
    assert list(tmp_path.iterdir()) == []


def test_changed_chunk_text_gets_a_new_cache_file(tmp_path):
    DenseRetriever(DOCS, encoder=FakeEncoder(), cache_dir=tmp_path)
    edited = [*DOCS[:2], chunk("c::0000", "grain size after hot rolling")]
    encoder = FakeEncoder()
    DenseRetriever(edited, encoder=encoder, cache_dir=tmp_path)
    assert len(encoder.calls) == 1
    assert len(list(tmp_path.iterdir())) == 2


def test_a_context_changes_the_index_text_and_so_the_cache_file(tmp_path):
    DenseRetriever(DOCS, encoder=FakeEncoder(), cache_dir=tmp_path)
    with_context = with_contexts(DOCS, {"a::0000": "This chunk is about CoCrFeNi."})
    encoder = FakeEncoder()
    DenseRetriever(with_context, encoder=encoder, cache_dir=tmp_path)
    assert encoder.calls == [[c.index_text for c in with_context]]  # embedded again, with the context
    assert "This chunk is about CoCrFeNi." in encoder.calls[0][0]
    assert len(list(tmp_path.iterdir())) == 2


def test_the_cache_key_includes_the_device(tmp_path):
    DenseRetriever(DOCS, encoder=FakeEncoder(), cache_dir=tmp_path, device="cpu")
    other = FakeEncoder()
    DenseRetriever(DOCS, encoder=other, cache_dir=tmp_path, device="cuda:0")
    assert len(other.calls) == 1  # the cpu vectors were not reused
    assert len(list(tmp_path.glob("*-cuda-0-*.npy"))) == 1  # ":" is not kept in a file name
    assert len(list(tmp_path.glob("*-cpu-*.npy"))) == 1


def test_dense_counts_the_chunks_longer_than_the_model_limit():
    # FakeEncoder allows 8 tokens and counts one token per word.
    lengths = [3, 8, 9, 20]
    chunks = [chunk(f"p{n}::0000", " ".join(["word"] * length)) for n, length in enumerate(lengths)]
    assert DenseRetriever(chunks, encoder=FakeEncoder()).truncated == 2  # the chunks of 9 and 20 words


def test_truncated_chunks_finds_the_dense_count_inside_hybrid_and_rerank(fake_models, tmp_path):
    chunks = [chunk(f"p{n}::0000", " ".join(["word"] * length)) for n, length in enumerate([3, 9, 20])]
    assert truncated_chunks(make_retriever("dense", chunks, cache_dir=tmp_path)) == 2
    assert truncated_chunks(make_retriever("hybrid", chunks, cache_dir=tmp_path)) == 2
    assert truncated_chunks(make_retriever("hybrid_rerank", chunks, cache_dir=tmp_path)) == 2
    assert truncated_chunks(make_retriever("bm25", chunks, cache_dir=tmp_path)) is None
    assert truncated_chunks(make_retriever("none", chunks, cache_dir=tmp_path)) is None


# --- hybrid (reciprocal rank fusion) ---


class FixedRetriever:
    """Returns the same ranked chunks for any query, and records the k it was asked for."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.asked: list[int] = []

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        self.asked.append(k)
        return [(c, 1.0) for c in self.chunks[:k]]


A, B, C, D = (chunk(f"{name}::0000", name) for name in "abcd")


def test_rrf_scores_match_the_formula_worked_by_hand():
    # List 1 ranks a, b, c. List 2 ranks b, d, a. With k_rrf = 60:
    # a = 1/61 + 1/63 = 0.032266458495967
    # b = 1/62 + 1/61 = 0.032522474881015
    # c = 1/63        = 0.015873015873016  (in list 1 only)
    # d = 1/62        = 0.016129032258065  (in list 2 only)
    hybrid = HybridRetriever([FixedRetriever([A, B, C]), FixedRetriever([B, D, A])])
    results = hybrid.search("any", k=10)

    assert [c.chunk_id for c, _ in results] == ["b::0000", "a::0000", "d::0000", "c::0000"]
    expected = [0.032522474881015, 0.032266458495967, 0.016129032258065, 0.015873015873016]
    for (_, score), value in zip(results, expected):
        assert score == pytest.approx(value, abs=1e-9)


def test_a_chunk_found_by_one_retriever_only_still_scores():
    results = HybridRetriever([FixedRetriever([A]), FixedRetriever([])]).search("any", k=10)
    assert [(c.chunk_id, score) for c, score in results] == [("a::0000", pytest.approx(1 / 61, abs=1e-12))]


def test_rrf_asks_each_retriever_for_depth_chunks_and_returns_k():
    first, second = FixedRetriever([A, B, C]), FixedRetriever([D])
    results = HybridRetriever([first, second], depth=2).search("any", k=1)
    assert first.asked == [2] and second.asked == [2]
    assert [c.chunk_id for c, _ in results] == ["a::0000"]  # a and d tie at 1/61; a comes first by chunk_id


def test_rrf_ties_are_ordered_by_chunk_id_whatever_the_input_order():
    z = chunk("z::0000", "z")
    forward = HybridRetriever([FixedRetriever([z]), FixedRetriever([A])]).search("any", k=2)
    backward = HybridRetriever([FixedRetriever([A]), FixedRetriever([z])]).search("any", k=2)
    assert [c.chunk_id for c, _ in forward] == ["a::0000", "z::0000"]
    assert forward == backward


def old_rrf(retrievers: list, query: str, k: int, depth: int = 100, k_rrf: int = 60) -> list[tuple[Chunk, float]]:
    """HybridRetriever.search as it was before weights (commit eb806a0), kept here to pin the plain hybrid."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for retriever in retrievers:
        for rank, (found, _score) in enumerate(retriever.search(query, depth), start=1):
            scores[found.chunk_id] = scores.get(found.chunk_id, 0.0) + 1 / (k_rrf + rank)
            chunks[found.chunk_id] = found
    ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in ranked[:k]]


def test_weighted_rrf_scores_match_the_formula_worked_by_hand():
    # List 1 (weight 1) ranks a, b. List 2 (weight 2) ranks d, b. With k_rrf = 60:
    # a = 1/61        = 0.016393442622951  (in list 1 only)
    # b = 1/62 + 2/62 = 0.048387096774194
    # d = 2/61        = 0.032786885245902  (in list 2 only)
    # With equal weights a and d would tie at 1/61, and a would come first by chunk_id. Weight 2 puts d ahead.
    hybrid = HybridRetriever([FixedRetriever([A, B]), FixedRetriever([D, B])], weights=[1, 2])
    results = hybrid.search("any", k=10)

    assert [c.chunk_id for c, _ in results] == ["b::0000", "d::0000", "a::0000"]
    expected = [0.048387096774194, 0.032786885245902, 0.016393442622951]
    for (_, score), value in zip(results, expected):
        assert score == pytest.approx(value, abs=1e-12)


def test_weights_of_one_give_exactly_the_old_hybrid():
    # A real BM25 and a fake dense retriever over the same chunks, so the two lists disagree on many ranks.
    chunks = [chunk(f"p{n}::0000", f"alloy sample {n} hardness {n % 3}") for n in range(30)]
    retrievers = [BM25Retriever(chunks), DenseRetriever(chunks, encoder=FakeEncoder())]
    for query in ("alloy hardness 2", "sample 7", "hardness"):
        expected = old_rrf(retrievers, query, k=20)
        assert HybridRetriever(retrievers, weights=[1.0, 1.0]).search(query, k=20) == expected
        assert HybridRetriever(retrievers).search(query, k=20) == expected  # no weights means 1 each


def test_hybrid_needs_one_weight_per_retriever():
    with pytest.raises(ValueError, match="2 retrievers and 1 weights"):
        HybridRetriever([FixedRetriever([A]), FixedRetriever([B])], weights=[1.0])


def test_make_retriever_gives_bm25_weight_1_and_dense_the_dense_weight(fake_models, tmp_path):
    assert make_retriever("hybrid", NUMBERED, cache_dir=tmp_path).weights == [1.0, 1.0]
    assert make_retriever("hybrid", NUMBERED, cache_dir=tmp_path, dense_weight=2.0).weights == [1.0, 2.0]
    assert make_retriever("hybrid_rerank", NUMBERED, cache_dir=tmp_path, dense_weight=3.0).base.weights == [1.0, 3.0]


# --- re-ranking ---


class StubScorer:
    """Scores each (query, text) pair by the number in the text, and records every pair it was given."""

    def __init__(self):
        self.pairs: list[tuple[str, str]] = []

    def __call__(self, pairs):
        self.pairs.extend(pairs)
        return [float(text.split()[-1]) for _, text in pairs]


def test_the_reranker_reorders_the_base_top_n_by_its_scores():
    ranked = [chunk(f"p{n}::0000", f"sample {n}") for n in range(10)]
    base, scorer = FixedRetriever(ranked), StubScorer()
    results = RerankRetriever(base, scorer=scorer, top_n=5).search("question", k=3)

    # Only the base's top 5 are re-scored. The stub likes higher numbers, so p4 moves from 5th to 1st.
    assert base.asked == [5]
    assert scorer.pairs == [("question", c.index_text) for c in ranked[:5]]
    assert [(c.chunk_id, score) for c, score in results] == [("p4::0000", 4.0), ("p3::0000", 3.0), ("p2::0000", 2.0)]


def test_the_reranker_orders_equal_scores_by_chunk_id():
    twins = [chunk("z::0000", "sample 1"), chunk("a::0000", "sample 1")]
    results = RerankRetriever(FixedRetriever(twins), scorer=StubScorer(), top_n=2).search("question", k=2)
    assert [c.chunk_id for c, _ in results] == ["a::0000", "z::0000"]


def test_the_reranker_does_not_call_the_model_when_the_base_finds_nothing():
    scorer = StubScorer()
    assert RerankRetriever(NullRetriever(), scorer=scorer).search("question", k=3) == []
    assert scorer.pairs == []


# --- make_retriever ---


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the two model loaders with fakes, and record which models were asked for."""
    loaded = []

    def load_encoder(model_name, device):
        loaded.append((model_name, device))
        return FakeEncoder()

    def load_scorer(model_name, device):
        loaded.append((model_name, device))
        return StubScorer()

    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", load_encoder)
    monkeypatch.setattr(alloy_rag.retrieval, "_load_cross_encoder", load_scorer)
    return loaded


NUMBERED = [chunk(f"p{n}::0000", f"alloy sample {n}") for n in range(5)]


@pytest.mark.parametrize(
    "name, kind, models",
    [
        ("bm25", BM25Retriever, []),
        ("dense", DenseRetriever, ["BAAI/bge-small-en-v1.5"]),
        ("hybrid", HybridRetriever, ["BAAI/bge-small-en-v1.5"]),
        ("hybrid_rerank", RerankRetriever, ["BAAI/bge-small-en-v1.5", "BAAI/bge-reranker-base"]),
        ("none", NullRetriever, []),
    ],
)
def test_make_retriever_builds_every_name(fake_models, tmp_path, name, kind, models):
    retriever = make_retriever(name, NUMBERED, cache_dir=tmp_path)
    assert isinstance(retriever, kind) and isinstance(retriever, Retriever)
    assert fake_models == [(model, "cpu") for model in models]
    assert len(retriever.search("alloy sample 3", k=2)) == (0 if name == "none" else 2)


def test_every_retriever_name_is_covered():
    assert RETRIEVER_NAMES == ("bm25", "dense", "hybrid", "hybrid_rerank", "none", "oracle", "whole_paper")


def test_hybrid_rerank_reranks_the_top_30_of_bm25_fused_with_dense(fake_models, tmp_path):
    retriever = make_retriever("hybrid_rerank", NUMBERED, cache_dir=tmp_path)
    assert retriever.top_n == 30
    hybrid = retriever.base
    assert (hybrid.depth, hybrid.k_rrf) == (100, 60)
    assert [type(r) for r in hybrid.retrievers] == [BM25Retriever, DenseRetriever]


def test_make_retriever_refuses_an_unknown_name(tmp_path):
    with pytest.raises(ValueError, match="splade"):
        make_retriever("splade", NUMBERED, cache_dir=tmp_path)


def test_the_null_retriever_returns_nothing():
    assert NullRetriever().search("What is the hardness of CoCrFeNi?", k=10) == []


# --- the reference rows: oracle and whole paper ---


def paper_chunk(chunk_id: str, section: str, body: str, kind: str = "text") -> Chunk:
    return Chunk(chunk_id, chunk_id.split("::")[0], section, kind, "", body)


# Two papers, given out of order, as a retriever must not rely on the input order.
GOLD_PAPER = [
    paper_chunk("gold::0000", "1. Introduction", "Alloys are studied."),
    paper_chunk("gold::0001", "3.1. Phases", "Table 2. Hardness.\n\n| Al0 | 121 |", kind="table"),
    paper_chunk("gold::0002", "3.1. Phases", "The hardness rises with Al. Table 2 lists it."),
    paper_chunk("gold::0003", "3.2. Strength", "The yield strength is 300 MPa."),
]
OTHER_PAPER = [paper_chunk("other::0000", "3.1. Phases", "Table 2. Hardness.\n\n| Al9 | 999 |", kind="table")]
SHUFFLED = [GOLD_PAPER[2], OTHER_PAPER[0], GOLD_PAPER[0], GOLD_PAPER[3], GOLD_PAPER[1]]


def gold_question(source_type: str, source: str) -> dict:
    return {
        "qid": "q1",
        "paper_id": "gold",
        "question": "What is the hardness?",
        "source_type": source_type,
        "source": source,
    }


def test_the_oracle_returns_exactly_the_located_gold_chunks():
    oracle = OracleRetriever(SHUFFLED)
    table = gold_question("table", "Table 2")
    assert [c.chunk_id for c, _ in oracle.search_for(table, k=10)] == ["gold::0001"]
    assert [c.chunk_id for c, _ in oracle.search_for(table, k=10)] == locate_gold_chunks(table, {"gold": GOLD_PAPER})


def test_the_oracle_gives_every_located_chunk_even_beyond_k():
    # A section source locates every chunk of section 3 and its subsections: three chunks here, though k is 1.
    results = OracleRetriever(SHUFFLED).search_for(gold_question("section", "3. Results"), k=1)
    assert [c.chunk_id for c, _ in results] == ["gold::0001", "gold::0002", "gold::0003"]


def test_the_oracle_gives_nothing_when_no_gold_chunk_is_located():
    oracle = OracleRetriever(SHUFFLED)
    assert oracle.search_for(gold_question("", ""), k=10) == []  # an unanswerable question
    assert oracle.search_for(gold_question("table", "Table 7"), k=10) == []  # a source that matches no chunk


def test_the_whole_paper_row_returns_every_chunk_of_the_gold_paper_in_order():
    results = WholePaperRetriever(SHUFFLED).search_for(gold_question("table", "Table 2"), k=2)
    assert [c.chunk_id for c, _ in results] == ["gold::0000", "gold::0001", "gold::0002", "gold::0003"]


def test_the_reference_rows_only_take_the_whole_question_never_the_text_alone():
    # So run_slice cannot hand them a bare query, and a real retriever never sees the gold fields.
    for reference in (OracleRetriever(SHUFFLED), WholePaperRetriever(SHUFFLED)):
        assert isinstance(reference, QuestionAwareRetriever)
        assert not isinstance(reference, Retriever)
    assert not isinstance(BM25Retriever(SHUFFLED), QuestionAwareRetriever)


@pytest.mark.parametrize("name, kind", [("oracle", OracleRetriever), ("whole_paper", WholePaperRetriever)])
def test_make_retriever_builds_the_reference_rows_without_any_model(fake_models, tmp_path, name, kind):
    assert isinstance(make_retriever(name, SHUFFLED, cache_dir=tmp_path), kind)
    assert fake_models == []


# --- the real embedding model (slow: run with `uv run pytest -m slow`) ---


@pytest.mark.slow
def test_real_bge_small_finds_the_matching_chunk_and_counts_truncation():
    chunks = [
        chunk("a::0000", "The Vickers hardness of CoCrFeNi rose to 350 HV after annealing at 700 °C."),
        chunk("b::0000", "The corrosion rate of the steel in seawater was 0.12 mm per year."),
        chunk("c::0000", " ".join(["grain"] * 600)),  # far over 512 tokens
    ]
    retriever = DenseRetriever(chunks)
    assert retriever.truncated == 1
    assert retriever.search("How hard is CoCrFeNi after annealing?", k=1)[0][0].chunk_id == "a::0000"


@pytest.mark.parametrize("name", ["bm25", "hybrid", "hybrid_rerank"])
def test_family_names_changes_only_the_bm25_part(name, tmp_path, fake_models):
    def bm25_of(retriever):
        base = getattr(retriever, "base", retriever)
        return base if isinstance(base, BM25Retriever) else base.retrievers[0]

    chunks = chunk_paper("p1", "## Hardness of AlxCoCrFeNi\n\nThe hardness is 180 HV.\n")
    off, on = (
        bm25_of(make_retriever(name, chunks, cache_dir=tmp_path, **options)) for options in ({}, {"family_names": True})
    )
    query = "hardness of Al0.3CoCrFeNi"
    assert on.search(query, 1)[0][1] != off.search(query, 1)[0][1]
    assert off.search(query, 1) == BM25Retriever(chunks).search(query, 1)
