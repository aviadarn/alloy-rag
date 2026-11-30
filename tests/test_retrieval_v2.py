import re
import zlib
from dataclasses import replace

import numpy as np
import pytest

import alloy_rag.retrieval
import alloy_rag.retrieval_v2
from alloy_rag.chunking import Chunk
from alloy_rag.contextualize import with_contexts
from alloy_rag.gold_chunks import chunks_by_paper
from alloy_rag.retrieval import QUERY_PREFIX, BM25Retriever, DenseRetriever, RerankRetriever, make_retriever
from alloy_rag.retrieval_v2 import (
    V2Retriever,
    V2Settings,
    add_neighbours,
    collapse_rows,
    interleave,
    sentence_chunks,
    split_sentences,
    table_row_chunks,
)
from alloy_rag.tokenize import tokenize

# --- fakes (no model is ever loaded) ---


class FakeEncoder:
    """A hashed bag of words, as in test_retrieval.py. It records every call, so a test can see the exact texts."""

    max_seq_length = 8

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        return np.stack([bag_of_words(text) for text in texts]) if texts else np.zeros((0, 256), dtype=np.float32)

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


def bag_of_words(text: str) -> np.ndarray:
    vector = np.zeros(256, dtype=np.float32)
    for word in text.lower().split():
        vector[zlib.crc32(word.encode()) % 256] += 1
    return vector


class StubScorer:
    """Scores a (query, text) pair by how many words of the query the text holds. It records every pair."""

    def __init__(self):
        self.pairs: list[tuple[str, str]] = []

    def __call__(self, pairs):
        self.pairs.extend(pairs)
        return [float(sum(word in text.lower().split() for word in query.lower().split())) for query, text in pairs]


class FixedList:
    """Returns the same ranked chunks for any query, and records the k it was asked for."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.asked: list[int] = []

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        self.asked.append(k)
        return [(chunk, float(len(self.chunks) - rank)) for rank, chunk in enumerate(self.chunks[:k])]


def text_chunk(chunk_id: str, body: str, context: str = "") -> Chunk:
    paper_id = chunk_id.split("::")[0]
    return Chunk(chunk_id, paper_id, "Results", "text", f"[Paper: {paper_id} | Section: Results]", body, context)


TABLE_BODY = """Table 2. Tensile properties of the annealed alloys.

| Alloy | YS (MPa) | UTS (MPa) |
| --- | --- | --- |
| CoCrFeNi | 210 | 520 |
| CoCrFeNiMo0.2 | 330 | 640 |"""


def table_chunk(chunk_id: str, body: str = TABLE_BODY, context: str = "") -> Chunk:
    paper_id = chunk_id.split("::")[0]
    return Chunk(chunk_id, paper_id, "Results", "table", f"[Paper: {paper_id} | Section: Results]", body, context)


CORPUS = [
    text_chunk("p1::0000", "cast alloy ingot melted in argon"),
    text_chunk("p1::0001", "annealed alloy hardness rose after annealing"),
    table_chunk("p1::0002"),
    text_chunk("p1::0003", "grain size after cold rolling"),
    text_chunk("p2::0000", "corrosion rate in seawater was low"),
    text_chunk("p2::0001", "pitting potential of the steel"),
    text_chunk("p3::0000", "copper wire drawing"),
]


def contexts_for(chunks: list[Chunk], word: str = "ZEBRA") -> list[Chunk]:
    """Every chunk with a context that holds `word`, so a test can tell where the context went."""
    return with_contexts(chunks, {chunk.chunk_id: f"{word} context {chunk.chunk_id}" for chunk in chunks})


def v2(chunks: list[Chunk], settings: str = "", encoder=None, scorer=None, **options) -> V2Retriever:
    return V2Retriever(
        chunks,
        V2Settings.parse(settings),
        encoder=encoder or FakeEncoder(),
        scorer=scorer if scorer is not None else StubScorer(),
        **options,
    )


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the two model loaders in retrieval.py with fakes, and record which models were asked for."""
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


# --- settings ---


def test_the_defaults_are_todays_hybrid_with_contexts():
    settings = V2Settings.parse("")
    assert settings == V2Settings()
    assert settings.as_dict() == {
        "embedder": "small",
        "context_in": "both",
        "neighbours": 0,
        "fusion": "rrf",
        "table_rows": 0,
        "query_expansion": 0,
    }


def test_settings_parse_from_a_string_in_any_order():
    settings = V2Settings.parse("neighbours=1, embedder=large")
    assert (settings.embedder, settings.neighbours) == ("large", 1)
    assert settings == V2Settings.parse("embedder=large,neighbours=1")


def test_the_settings_string_names_every_switch_in_a_fixed_order_and_parses_back():
    settings = V2Settings.parse("fusion=slots,table_rows=1")
    text = settings.as_string()
    assert text == "embedder=small,context_in=both,neighbours=0,fusion=slots,table_rows=1,query_expansion=0"
    assert V2Settings.parse(text) == settings


def test_the_label_names_only_the_switches_that_differ_from_the_defaults():
    assert V2Settings.parse("table_rows=1,embedder=base").label() == "embedder=base,table_rows=1"
    assert V2Settings().label() == "defaults"


@pytest.mark.parametrize(
    "text, message",
    [
        ("embedder=huge", "embedder"),
        ("neighbours=2", "neighbours"),
        ("fusion=max", "fusion"),
        ("depth=50", "unknown v2 switch 'depth'"),
        ("embedder", "key=value"),
        ("embedder=base,embedder=large", "twice"),
    ],
)
def test_an_unknown_switch_or_value_is_a_clear_error(text, message):
    with pytest.raises(ValueError, match=message):
        V2Settings.parse(text)


@pytest.mark.parametrize(
    "size, model",
    [("small", "BAAI/bge-small-en-v1.5"), ("base", "BAAI/bge-base-en-v1.5"), ("large", "BAAI/bge-large-en-v1.5")],
)
def test_the_embedder_size_names_the_model(size, model):
    assert V2Settings(embedder=size).model_name == model


# --- the defaults reproduce today's rows ---


def test_the_defaults_give_exactly_todays_hybrid(fake_models, tmp_path):
    chunks = contexts_for(CORPUS)
    today = make_retriever("hybrid", chunks, cache_dir=tmp_path)
    new = V2Retriever(chunks, V2Settings(), cache_dir=tmp_path)
    for query in ["annealed alloy hardness", "corrosion rate of the steel", "ZEBRA context p3::0000"]:
        assert new.search(query, 5) == today.search(query, 5)


def test_context_in_none_gives_exactly_todays_hybrid_without_contexts(fake_models, tmp_path):
    today = make_retriever("hybrid", CORPUS, cache_dir=tmp_path)
    new = V2Retriever(CORPUS, V2Settings(context_in="none"), cache_dir=tmp_path)
    assert new.search("annealed alloy hardness", 5) == today.search("annealed alloy hardness", 5)


def test_rerank_rrf_gives_exactly_todays_hybrid_rerank(fake_models, tmp_path):
    chunks = contexts_for(CORPUS)
    today = make_retriever("hybrid_rerank", chunks, cache_dir=tmp_path)
    new = V2Retriever(chunks, V2Settings(fusion="rerank_rrf"), cache_dir=tmp_path)
    assert new.search("annealed alloy hardness", 5) == today.search("annealed alloy hardness", 5)


# --- models ---


def test_the_embedding_model_follows_the_embedder_and_the_device(fake_models):
    V2Retriever(contexts_for(CORPUS), V2Settings(embedder="large"), device="mps")
    assert fake_models == [("BAAI/bge-large-en-v1.5", "mps")]


def test_only_the_rerank_fusions_load_the_cross_encoder(fake_models):
    V2Retriever(contexts_for(CORPUS), V2Settings(fusion="slots"))
    V2Retriever(contexts_for(CORPUS), V2Settings(fusion="rerank_union"))
    assert fake_models == [("BAAI/bge-small-en-v1.5", "cpu")] * 2 + [("BAAI/bge-reranker-base", "cpu")]


def test_given_models_are_used_and_never_loaded(fake_models):
    encoder, scorer = FakeEncoder(), StubScorer()
    retriever = V2Retriever(contexts_for(CORPUS), V2Settings(fusion="rerank_union"), encoder=encoder, scorer=scorer)
    assert fake_models == []
    assert retriever.encoder is encoder and retriever.scorer is scorer
    retriever.search("alloy hardness", 3)
    assert scorer.pairs  # the given scorer did the re-ranking


def test_the_retriever_counts_truncated_chunks_and_rows():
    # FakeEncoder reads 8 words. Every table row mini-chunk has its header, caption, column header and row.
    retriever = v2(CORPUS, "context_in=none,table_rows=1")
    words = [len(chunk.index_text.split()) for chunk in CORPUS]
    assert retriever.truncated == sum(n > 8 for n in words)
    assert retriever.truncated_rows == 2


# --- S2: where the context goes ---


def test_context_in_bm25_gives_bm25_the_context_and_dense_none():
    # Only the context of p3::0000 names tungsten carbide. Its body is about copper wire.
    chunks = with_contexts(contexts_for(CORPUS), {"p3::0000": "ZEBRA tungsten carbide coating"})
    encoder = FakeEncoder()
    retriever = v2(chunks, "context_in=bm25,fusion=slots", encoder=encoder)
    # Dense embedded the header and body of each chunk, with no context.
    assert encoder.calls[0] == [f"{chunk.header}\n{chunk.body}" for chunk in chunks]
    # So only BM25 can find p3::0000 from its context. With slots, BM25's first result comes first.
    results = retriever.search("tungsten carbide", 1)
    assert results[0][0].chunk_id == "p3::0000"
    # The result is the canonical chunk, with its context.
    assert results[0][0] is chunks[-1]
    assert results[0][0].context == "ZEBRA tungsten carbide coating"


def test_context_in_both_gives_dense_the_context_too():
    chunks = contexts_for(CORPUS)
    encoder = FakeEncoder()
    v2(chunks, "context_in=both", encoder=encoder)
    assert encoder.calls[0] == [chunk.index_text for chunk in chunks]


def test_context_in_none_with_contexts_loaded_is_refused():
    with pytest.raises(ValueError, match="context_in=none"):
        v2(contexts_for(CORPUS), "context_in=none")


@pytest.mark.parametrize("context_in", ["both", "bm25"])
def test_a_context_setting_without_contexts_is_refused(context_in):
    with pytest.raises(ValueError, match=f"context_in={context_in}.*no chunk has one"):
        v2(CORPUS, f"context_in={context_in}")


def test_the_reranker_sees_the_canonical_text_with_its_context():
    chunks = contexts_for(CORPUS)
    scorer = StubScorer()
    v2(chunks, "context_in=bm25,fusion=rerank_union", scorer=scorer).search("alloy hardness", 3)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    assert scorer.pairs
    assert all(text in {chunk.index_text for chunk in by_id.values()} for _, text in scorer.pairs)
    assert all("ZEBRA context" in text for _, text in scorer.pairs)


# --- S3: neighbours ---

PAPER = [text_chunk(f"a::{n:04d}", f"text {n}") for n in range(10)] + [
    text_chunk(f"b::{n:04d}", f"text {n}") for n in range(6)
]
BY_PAPER = chunks_by_paper(PAPER)
BY_ID = {chunk.chunk_id: chunk for chunk in PAPER}


def ranked(*ids: str) -> list[tuple[Chunk, float]]:
    return [(BY_ID[chunk_id], 1.0) for chunk_id in ids]


def ids(results: list[tuple[Chunk, float]]) -> list[str]:
    return [chunk.chunk_id for chunk, _ in results]


def test_neighbours_follow_the_top_k_in_the_order_they_are_found():
    results = add_neighbours(ranked("a::0004", "b::0001"), BY_PAPER)
    # The original results first, in order. Then, for each result: the chunk before it, then the chunk after it.
    assert ids(results) == ["a::0004", "b::0001", "a::0003", "a::0005", "b::0000", "b::0002"]
    assert [score for _, score in results[2:]] == [0.0] * 4  # a neighbour has no search score


def test_a_neighbour_comes_from_the_same_paper_so_the_first_and_last_chunks_have_one_side():
    # a::0000 is the first chunk of paper a, and a::0009 its last. b::0000 is not a neighbour of a::0009.
    assert ids(add_neighbours(ranked("a::0000", "a::0009"), BY_PAPER)) == ["a::0000", "a::0009", "a::0001", "a::0008"]


def test_a_neighbour_already_taken_is_not_added_again():
    # a::0003 and a::0004 are each other's neighbours. a::0003 is in the results already.
    assert ids(add_neighbours(ranked("a::0004", "a::0003"), BY_PAPER)) == ["a::0004", "a::0003", "a::0005", "a::0002"]


def test_only_the_top_5_results_get_neighbours_so_at_most_k_plus_10_chunks_come_back():
    top = ranked("a::0000", "a::0003", "b::0000", "b::0003", "b::0005", "a::0006")  # k = 6
    results = add_neighbours(top, BY_PAPER)
    # The 6th result, a::0006, is not in the top 5, so its neighbours a::0005 and a::0007 are not added.
    assert ids(results)[6:] == ["a::0001", "a::0002", "a::0004", "b::0001", "b::0002", "b::0004"]
    # Five results that are far apart add the most: 2 each, so k + 10 in all.
    spread = add_neighbours(ranked("a::0001", "a::0004", "a::0007", "b::0001", "b::0004", "a::0009"), BY_PAPER)
    assert len(spread) == 6 + 10


def test_the_retriever_builds_the_position_map_once_for_every_search(monkeypatch):
    calls = []
    real = alloy_rag.retrieval_v2.document_positions

    def counting(by_paper):
        calls.append(1)
        return real(by_paper)

    monkeypatch.setattr(alloy_rag.retrieval_v2, "document_positions", counting)
    retriever = v2(CORPUS, "context_in=none,neighbours=1")
    for query in ["annealed alloy hardness", "corrosion rate", "copper wire"]:
        retriever.search(query, 2)
    assert len(calls) == 1


def test_the_neighbours_switch_adds_neighbours_after_the_final_top_k():
    retriever = v2(CORPUS, "context_in=none,neighbours=1")
    plain = v2(CORPUS, "context_in=none")
    results = retriever.search("annealed alloy hardness", 2)
    assert ids(results)[:2] == ids(plain.search("annealed alloy hardness", 2))
    assert ids(results) == ids(add_neighbours(plain.search("annealed alloy hardness", 2), chunks_by_paper(CORPUS)))


# --- S4: fusion ---


def test_slots_interleave_the_two_lists_and_skip_a_chunk_already_taken():
    bm25 = ranked("a::0001", "a::0002", "a::0003", "a::0004")
    dense = ranked("a::0002", "a::0005", "a::0001", "a::0006")
    # bm25 #1 a1, dense #1 a2, bm25 #2 a2 (taken), dense #2 a5, bm25 #3 a3, dense #3 a1 (taken), bm25 #4 a4
    assert ids(interleave(bm25, dense, 5)) == ["a::0001", "a::0002", "a::0005", "a::0003", "a::0004"]


def test_slots_keep_going_with_the_longer_list_when_one_runs_out():
    assert ids(interleave(ranked("a::0001"), ranked("a::0001", "a::0002", "a::0003"), 3)) == [
        "a::0001",
        "a::0002",
        "a::0003",
    ]


def test_slots_scores_only_keep_the_order():
    results = interleave(ranked("a::0001", "a::0002"), ranked("a::0003"), 3)
    assert [score for _, score in results] == [1.0, 1 / 2, 1 / 3]


def test_rerank_union_scores_the_union_of_the_bm25_and_dense_top_30():
    # 80 chunks, so neither top 30 holds every chunk. The "c" chunks name tungsten in their context only, which only
    # BM25 sees (context_in=bm25). The "d" chunks name it in their body, which both lists see. So the two lists
    # disagree, and their union is not the RRF top 30, which favours the chunks that both lists found.
    c_chunks = [text_chunk(f"c{n:02d}::0000", f"filler text {n}") for n in range(40)]
    d_chunks = [text_chunk(f"d{n:02d}::0000", "tungsten " * (n % 4 + 1) + f"carbide {n}") for n in range(40)]
    contexts = {chunk.chunk_id: f"tungsten coating {chunk.chunk_id}" for chunk in c_chunks[:20]}
    contexts |= {chunk.chunk_id: f"plain context {chunk.chunk_id}" for chunk in [*c_chunks[20:], *d_chunks]}
    chunks = with_contexts([*c_chunks, *d_chunks], contexts)
    scorer = StubScorer()
    retriever = v2(chunks, "context_in=bm25,fusion=rerank_union", scorer=scorer)
    query = "tungsten carbide coating"
    retriever.search(query, 10)

    bm25_top = BM25Retriever(chunks).search(query, 30)
    stripped = [replace(chunk, context="") for chunk in chunks]
    dense_top = DenseRetriever(stripped, encoder=FakeEncoder()).search(query, 30)
    union = {chunk.chunk_id for chunk, _ in bm25_top} | {chunk.chunk_id for chunk, _ in dense_top}
    rrf_top = {chunk.chunk_id for chunk, _ in v2(chunks, "context_in=bm25").search(query, 30)}
    assert union != rrf_top  # the check below can tell the two apart

    by_text = {chunk.index_text: chunk.chunk_id for chunk in chunks}
    assert {by_text[text] for _, text in scorer.pairs} == union
    assert len(scorer.pairs) == len(union)  # each candidate is scored once
    assert {pair_query for pair_query, _ in scorer.pairs} == {query}


def test_rerank_union_returns_the_top_k_by_the_rerank_score_with_ties_by_chunk_id():
    scorer = StubScorer()
    results = v2(contexts_for(CORPUS), "fusion=rerank_union", scorer=scorer).search("annealed alloy hardness", 3)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert len(results) == 3
    keys = [(-score, chunk.chunk_id) for chunk, score in results]
    assert keys == sorted(keys)


def test_rerank_union_is_a_reranker_over_30_deep_lists():
    retriever = v2(contexts_for(CORPUS), "fusion=rerank_union")
    assert isinstance(retriever.fused, RerankRetriever)
    assert retriever.fused.top_n == 30


# --- S5: table rows ---


def test_each_data_row_of_a_table_becomes_a_mini_chunk_with_the_caption_and_column_header():
    rows = table_row_chunks([table_chunk("p1::0002", context="ZEBRA")])
    assert [row.chunk_id for row in rows] == ["p1::0002#r1", "p1::0002#r2"]
    assert rows[0].body == (
        "Table 2. Tensile properties of the annealed alloys.\n| Alloy | YS (MPa) | UTS (MPa) |\n| CoCrFeNi | 210 | 520 |"
    )
    assert rows[1].body.endswith("| CoCrFeNiMo0.2 | 330 | 640 |")
    assert all("---" not in row.body for row in rows)  # the separator line is skipped
    # Header, context and paper come from the parent.
    assert all(
        (row.header, row.context, row.paper_id, row.kind) == ("[Paper: p1 | Section: Results]", "ZEBRA", "p1", "table")
        for row in rows
    )


def test_text_chunks_and_tables_without_data_rows_give_no_mini_chunk():
    header_only = table_chunk("p1::0005", body="Table 3. Empty.\n\n| A | B |\n|:---|---:|")
    assert table_row_chunks([CORPUS[0], header_only]) == []


def test_a_caption_under_the_table_is_kept_too():
    body = "| A | B |\n| --- | --- |\n| 1 | 2 |\n\nTable 4. A caption written under the table."
    (row,) = table_row_chunks([table_chunk("p1::0006", body=body)])
    assert row.body == "Table 4. A caption written under the table.\n| A | B |\n| 1 | 2 |"


def test_a_row_hit_counts_for_its_parent_at_the_best_rank():
    table = table_chunk("p1::0002")
    by_id = {chunk.chunk_id: chunk for chunk in [*CORPUS]}
    rows = {row.chunk_id: row for row in table_row_chunks([table])}
    found = [
        (rows["p1::0002#r2"], 5.0),
        (by_id["p2::0000"], 4.0),
        (table, 3.0),
        (rows["p1::0002#r1"], 2.0),
        (by_id["p1::0000"], 1.0),
    ]
    # The table takes the rank and score of its best row, and its later entries are dropped.
    assert [(chunk.chunk_id, score) for chunk, score in collapse_rows(found, by_id)] == [
        ("p1::0002", 5.0),
        ("p2::0000", 4.0),
        ("p1::0000", 1.0),
    ]


def test_with_table_rows_no_row_id_ever_leaves_the_retriever_and_each_parent_comes_once():
    retriever = v2(contexts_for(CORPUS), "table_rows=1,fusion=slots")
    for fusion_query in ["CoCrFeNiMo0.2 330 640", "CoCrFeNi 210 520", "annealed alloy hardness"]:
        results = retriever.search(fusion_query, 6)
        assert not any("#" in chunk.chunk_id for chunk, _ in results)
        assert len(ids(results)) == len(set(ids(results)))
    top = retriever.search("CoCrFeNiMo0.2 330 640", 1)
    assert ids(top) == ["p1::0002"]
    assert top[0][0] is retriever.chunks_by_id["p1::0002"]  # the canonical chunk, with its context


def test_with_table_rows_each_list_still_gives_k_different_chunks():
    # In BM25, the table and its two rows take the top 3 entries. They collapse into one chunk, so the list must read
    # deeper than 3 entries to give 3 different chunks.
    retriever = v2(CORPUS, "context_in=none,table_rows=1")
    query = "CoCrFeNi YS UTS alloy annealed"
    assert ids(retriever.bm25.search(query, 3)) == ["p1::0002", "p1::0001", "p1::0000"]
    assert len(set(ids(retriever.dense.search(query, 3)))) == 3


def test_the_mini_chunks_are_extra_entries_in_both_indexes(monkeypatch):
    encoder = FakeEncoder()
    v2(CORPUS, "context_in=none,table_rows=1", encoder=encoder)
    rows = table_row_chunks(CORPUS)
    # Dense embeds the chunk block, then the row block, in two calls.
    assert encoder.calls[0] == [chunk.index_text for chunk in CORPUS]
    assert encoder.calls[1] == [row.index_text for row in rows]

    seen = []
    real = alloy_rag.retrieval.tokenize

    def spy(text):
        seen.append(text)
        return real(text)

    monkeypatch.setattr(alloy_rag.retrieval, "tokenize", spy)
    v2(CORPUS, "context_in=none,table_rows=1")
    assert seen == [chunk.index_text for chunk in [*CORPUS, *rows]]  # BM25 indexed both


def test_context_in_applies_to_the_mini_chunks_too():
    encoder = FakeEncoder()
    v2(contexts_for(CORPUS), "context_in=bm25,table_rows=1", encoder=encoder)
    assert all("ZEBRA" not in text for text in encoder.calls[1])
    assert len(encoder.calls[1]) == 2


# --- S6: query expansion ---


def test_query_expansion_gives_bm25_the_expanded_query_and_dense_the_original(monkeypatch):
    encoder = FakeEncoder()
    retriever = v2(CORPUS, "context_in=none,query_expansion=1", encoder=encoder)
    seen = []
    real = alloy_rag.retrieval.tokenize

    def spy(text):
        seen.append(text)
        return real(text)

    monkeypatch.setattr(alloy_rag.retrieval, "tokenize", spy)
    retriever.search("What is the UTS of CoCrFeNi?", 3)
    assert seen == ["What is the UTS of CoCrFeNi? ultimate tensile strength"]
    assert encoder.calls[-1] == [QUERY_PREFIX + "What is the UTS of CoCrFeNi?"]


def test_without_query_expansion_bm25_gets_the_original_question(monkeypatch):
    retriever = v2(CORPUS, "context_in=none")
    seen = []
    monkeypatch.setattr(alloy_rag.retrieval, "tokenize", lambda text: seen.append(text) or tokenize(text))
    retriever.search("What is the UTS of CoCrFeNi?", 3)
    assert seen == ["What is the UTS of CoCrFeNi?"]


def test_the_reranker_gets_the_original_question_with_query_expansion():
    scorer = StubScorer()
    v2(contexts_for(CORPUS), "fusion=rerank_union,query_expansion=1", scorer=scorer).search("the UTS of CoCrFeNi", 3)
    assert {query for query, _ in scorer.pairs} == {"the UTS of CoCrFeNi"}


# --- the embedding cache ---


def cache_files(path) -> list[str]:
    return sorted(file.name for file in path.iterdir())


def test_the_chunk_block_and_the_row_block_are_cached_in_separate_files(tmp_path):
    v2(CORPUS, "context_in=none,table_rows=1", cache_dir=tmp_path)
    files = cache_files(tmp_path)
    assert len(files) == 2
    assert all(re.fullmatch(r"BAAI--bge-small-en-v1\.5-cpu-[0-9a-f]{16}\.npy", name) for name in files)


def test_adding_rows_does_not_embed_the_chunks_again(tmp_path):
    v2(CORPUS, "context_in=none", cache_dir=tmp_path)
    encoder = FakeEncoder()
    v2(CORPUS, "context_in=none,table_rows=1", cache_dir=tmp_path, encoder=encoder)
    assert encoder.calls == [[row.index_text for row in table_row_chunks(CORPUS)]]  # the rows only


def test_the_chunk_block_uses_the_same_cache_file_as_todays_dense_retriever(tmp_path):
    chunks = contexts_for(CORPUS)
    DenseRetriever(chunks, encoder=FakeEncoder(), cache_dir=tmp_path)  # what the paid hybrid row wrote
    plain = [Chunk(c.chunk_id, c.paper_id, c.section, c.kind, c.header, c.body) for c in chunks]
    DenseRetriever(plain, encoder=FakeEncoder(), cache_dir=tmp_path)  # the paid row without contexts
    before = cache_files(tmp_path)

    both, bm25_only = FakeEncoder(), FakeEncoder()
    v2(chunks, "context_in=both", cache_dir=tmp_path, encoder=both)
    v2(chunks, "context_in=bm25", cache_dir=tmp_path, encoder=bm25_only)
    assert both.calls == [] and bm25_only.calls == []  # every chunk vector came from the existing files
    assert cache_files(tmp_path) == before


def test_another_embedder_gets_its_own_cache_file(tmp_path):
    v2(CORPUS, "context_in=none", cache_dir=tmp_path)
    v2(CORPUS, "context_in=none,embedder=large", cache_dir=tmp_path)
    assert [name.split("-cpu-")[0] for name in cache_files(tmp_path)] == [
        "BAAI--bge-large-en-v1.5",
        "BAAI--bge-small-en-v1.5",
    ]


# --- S7: sentence entries (2026-11-30) ---


def test_the_sentences_switch_is_off_by_default_and_leaves_old_settings_strings_as_they_were():
    old = "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1"
    assert V2Settings.parse(old).as_string() == old  # the pre-registered strings still match
    assert "sentences" not in V2Settings().as_dict()
    on = V2Settings.parse("embedder=large,sentences=1")
    assert on.as_string().endswith(",sentences=1") and V2Settings.parse(on.as_string()) == on
    assert on.label() == "embedder=large,sentences=1" and on.as_dict()["sentences"] == 1


def test_sentences_split_at_full_stops_but_not_inside_numbers_or_after_abbreviations():
    text = (
        "The yield strength was 1.5 GPa (Fig. 2). It rose after annealing, as Smith et al. 2020 found. "
        "We added e.g. Ni and Co. Then it fell! Was it 0.5 wt. % Al? Yes."
    )
    assert split_sentences(text) == [
        "The yield strength was 1.5 GPa (Fig. 2).",
        "It rose after annealing, as Smith et al. 2020 found.",
        "We added e.g. Ni and Co.",
        "Then it fell!",
        "Was it 0.5 wt. % Al?",
        "Yes.",
    ]


def test_each_sentence_with_a_number_becomes_an_entry_with_the_sentence_before_it():
    body = "Ingots were arc melted. The yield strength of CoCrFeNi reached 400 MPa. It is ductile. Hardness was 150 HV."
    chunk = text_chunk("p1::0000", body, context="ZEBRA")
    entries = sentence_chunks([chunk, table_chunk("p1::0001")])
    assert [e.chunk_id for e in entries] == ["p1::0000#s1", "p1::0000#s2"]
    assert entries[0].body == "Ingots were arc melted. The yield strength of CoCrFeNi reached 400 MPa."
    assert entries[1].body == "It is ductile. Hardness was 150 HV."
    assert all(e.header == chunk.header and e.context == "ZEBRA" and e.kind == "text" for e in entries)


def test_a_sentence_hit_counts_for_its_chunk_at_the_best_rank():
    chunks = {c.chunk_id: c for c in CORPUS}
    found = [(replace(CORPUS[1], chunk_id="p1::0001#s1"), 3.0), (CORPUS[0], 2.0), (CORPUS[1], 1.0)]
    assert [c.chunk_id for c, _ in collapse_rows(found, chunks)] == ["p1::0001", "p1::0000"]


NUMERIC_CORPUS = [
    text_chunk("p1::0000", "Ingots were cast. " * 30 + "The yield strength of the cast ingot reached 400 MPa."),
    text_chunk("p1::0001", "annealed alloy hardness rose to 150 HV after annealing at 700 C"),
    table_chunk("p1::0002"),
    text_chunk("p2::0000", "corrosion rate in seawater was 0.02 mm per year"),
]


def test_with_sentences_no_sentence_id_ever_leaves_the_retriever_and_each_chunk_comes_once():
    retriever = v2(contexts_for(NUMERIC_CORPUS), "sentences=1")
    for query in ("yield strength 400 MPa", "hardness 150 HV", "corrosion rate"):
        ids = [chunk.chunk_id for chunk, _ in retriever.search(query, 3)]
        assert all("#" not in chunk_id for chunk_id in ids) and len(ids) == len(set(ids)) == 3
    assert retriever.n_rows == len(sentence_chunks(NUMERIC_CORPUS)) > 0


def test_sentences_bm25_puts_the_sentence_entries_in_bm25_only():
    chunks = contexts_for(NUMERIC_CORPUS)
    both, bm25_only = v2(chunks, "sentences=1"), v2(chunks, "sentences=bm25")
    n = len(sentence_chunks(NUMERIC_CORPUS))
    assert both.n_rows == bm25_only.n_rows == n > 0  # BM25 indexes the entries in both
    assert both.dense.row_block is not None and bm25_only.dense.row_block is None  # dense only with sentences=1
    assert V2Settings.parse("sentences=bm25").as_string().endswith(",sentences=bm25")
    ids = [chunk.chunk_id for chunk, _ in bm25_only.search("yield strength 400 MPa", 3)]
    assert all("#" not in chunk_id for chunk_id in ids) and len(set(ids)) == 3
