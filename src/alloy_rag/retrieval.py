"""Retrievers find the chunks most likely to hold an answer.

BM25 is the keyword baseline. DenseRetriever searches by meaning with an embedding model, HybridRetriever merges
BM25 and dense with (weighted) reciprocal rank fusion, and RerankRetriever re-scores the hybrid's best chunks with a
cross-encoder. NullRetriever finds nothing, for the closed-book row.

OracleRetriever and WholePaperRetriever are reference rows, not systems: they pick chunks from what is known about
the question (see QuestionAwareRetriever). make_retriever builds any of them by name.
"""

import hashlib
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from alloy_rag.chunking import Chunk
from alloy_rag.family_names import chunk_tokens as family_chunk_tokens
from alloy_rag.family_names import question_tokens as family_question_tokens
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.tokenize import tokenize

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
# BGE models were trained with this instruction in front of each query. Chunks get no prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RETRIEVER_NAMES = ("bm25", "dense", "hybrid", "hybrid_rerank", "none", "oracle", "whole_paper")


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first."""
        ...


@runtime_checkable
class QuestionAwareRetriever(Protocol):
    """A reference row that picks chunks from what is known about the question, instead of searching with its text.

    The oracle needs the question's gold paper and source pointer, and the whole-paper row needs its gold paper. A
    real retriever must never see those fields. So the reference rows get their own method, search_for(question, k),
    which takes the whole question record, and they have no search(query, k). run_slice gives the whole record only
    to a retriever that has search_for, and every real retriever still gets the question text alone. The gold fields
    cannot reach a real row by accident, and each call site shows which kind of row it runs.
    """

    def search_for(self, question: dict, k: int) -> list[tuple[Chunk, float]]:
        """Return the (chunk, score) pairs picked for this question record."""
        ...


class BM25Retriever:
    """Okapi BM25 over each chunk's index_text (header, context and body), written out here with no dependency.

    For a query with tokens q_1 ... q_n, a chunk D scores

        score(D) = sum over i of  IDF(q_i) * f(q_i, D) * (k1 + 1) / (f(q_i, D) + k1 * (1 - b + b * |D| / avgdl))
        IDF(q)   = ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)

    f(q, D) is how often token q occurs in D, |D| is the length of D in tokens, and avgdl is the mean length.
    N is the number of chunks, and n(q) is the number of chunks that contain q. The "+ 1" inside the log keeps every
    IDF above zero (the Lucene form). k1 sets how fast repeats of a token stop adding score, and b sets how much a
    long chunk is penalised. A query token that occurs twice counts twice.
    chunk_tokens and query_tokens can replace the tokenizer, as family_names does.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        chunk_tokens: Callable[[str], list[str]] | None = None,
        query_tokens: Callable[[str], list[str]] | None = None,
    ):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._query_tokens = query_tokens
        chunk_tokens = chunk_tokens or tokenize
        counts = [Counter(chunk_tokens(chunk.index_text)) for chunk in self.chunks]
        self._lengths = [sum(count.values()) for count in counts]
        self._avg_length = sum(self._lengths) / max(len(self._lengths), 1)
        # For each token: the chunks that contain it, as (chunk index, count) pairs.
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, count in enumerate(counts):
            for token, f in count.items():
                self._postings[token].append((index, f))
        n = len(self.chunks)
        self._idf = {token: math.log((n - len(p) + 0.5) / (len(p) + 0.5) + 1) for token, p in self._postings.items()}

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The k best chunks, best first. Equal scores are ordered by chunk_id, so every run gives the same list.

        A chunk that shares no token with the query scores 0 and is never returned.
        """
        scores = self._scores(query)
        ranked = sorted(scores, key=lambda index: (-scores[index], self.chunks[index].chunk_id))
        return [(self.chunks[index], scores[index]) for index in ranked[:k]]

    def _scores(self, query: str) -> dict[int, float]:
        """The score of every chunk that shares a token with the query, keyed by chunk index."""
        scores: dict[int, float] = defaultdict(float)
        for token in (self._query_tokens or tokenize)(query):
            for index, f in self._postings.get(token, []):
                length_norm = 1 - self.b + self.b * self._lengths[index] / self._avg_length
                scores[index] += self._idf[token] * f * (self.k1 + 1) / (f + self.k1 * length_norm)
        return scores


class DenseRetriever:
    """Search by meaning: embed every chunk's index_text once, then rank chunks by cosine similarity to the query.

    Each query gets the BGE query prefix, and each chunk gets none. The vectors are normalized to length 1, so the
    dot product of two vectors is their cosine similarity.

    The encoder is any object with encode(texts, **kwargs), a tokenizer and max_seq_length, like a
    SentenceTransformer. Tests pass a fake one. With a cache_dir, the chunk vectors are saved in
    cache_dir/<model>-<device>-<hash of all chunk texts>.npy, and a later build over the same texts loads them
    instead. The device is in the name because a GPU can give slightly different vectors than the CPU.

    The model reads at most max_seq_length tokens (512 for bge-small) and silently cuts the rest. self.truncated is
    how many chunks were cut that way. The default device is the CPU, which gives the same numbers on every run.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = EMBEDDING_MODEL,
        encoder=None,
        cache_dir: Path | None = None,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.chunks = list(chunks)
        self.model_name = model_name
        self.device = device
        self.encoder = encoder if encoder is not None else _load_encoder(model_name, device)
        texts = [chunk.index_text for chunk in self.chunks]
        self.truncated = self._count_truncated(texts)
        self._vectors = self._chunk_vectors(texts, cache_dir, batch_size)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The k chunks closest to the query, best first. Equal scores are ordered by chunk_id."""
        query_vector = _normalize(self.encoder.encode([QUERY_PREFIX + query], show_progress_bar=False))[0]
        scores = self._vectors @ query_vector
        ranked = sorted(range(len(self.chunks)), key=lambda index: (-scores[index], self.chunks[index].chunk_id))
        return [(self.chunks[index], float(scores[index])) for index in ranked[:k]]

    def _count_truncated(self, texts: list[str]) -> int:
        """How many texts are longer than the model can read. The token count includes the model's special tokens."""
        token_ids = self.encoder.tokenizer(texts, verbose=False)["input_ids"]
        return sum(len(ids) > self.encoder.max_seq_length for ids in token_ids)

    def _chunk_vectors(self, texts: list[str], cache_dir: Path | None, batch_size: int) -> np.ndarray:
        """The normalized vector of every chunk, one row each, from the cache when it holds them."""
        if cache_dir is None:
            return self._embed(texts, batch_size)
        model = self.model_name.replace("/", "--")
        device = self.device.replace(":", "-")  # "cuda:0" would not be a good file name everywhere
        path = Path(cache_dir) / f"{model}-{device}-{_sha256_of(texts)[:16]}.npy"
        if path.exists():
            return np.load(path)
        vectors = self._embed(texts, batch_size)
        _save_atomically(vectors, path)
        return vectors

    def _embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        return _normalize(self.encoder.encode(texts, batch_size=batch_size, show_progress_bar=True))


class HybridRetriever:
    """Merge several ranked lists with weighted reciprocal rank fusion (RRF). Only ranks are used, never raw scores.

    Each retriever returns its top `depth` chunks for the query. A chunk d then scores

        RRF(d) = sum over the lists i that contain d of  w_i / (k_rrf + rank of d in list i)

    where the rank starts at 1 and w_i is the weight of list i (1 for every list unless weights are given, which is
    plain RRF). A list that does not contain d adds nothing, so a chunk found by one retriever still scores.
    k_rrf = 60 is the value from the original RRF paper (Cormack et al., 2009). It keeps one first place from
    outweighing several good places. BM25 and dense scores are on different scales, and fusing ranks avoids having
    to calibrate them against each other.

    Why weights: with equal weights, a chunk that only one list finds scores at most 1/61, while a chunk that both
    lists rank lower can beat it. So a chunk that dense ranks first and BM25 misses can drop out of the top k. A
    dense weight above 1 lets a strong dense-only find survive.
    """

    def __init__(
        self, retrievers: list[Retriever], depth: int = 100, k_rrf: int = 60, weights: list[float] | None = None
    ):
        self.retrievers = list(retrievers)
        self.depth = depth
        self.k_rrf = k_rrf
        self.weights = [1.0] * len(self.retrievers) if weights is None else [float(w) for w in weights]
        if len(self.weights) != len(self.retrievers):
            raise ValueError(f"{len(self.retrievers)} retrievers and {len(self.weights)} weights; give one each")

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The k chunks with the highest fused score, best first. Equal scores are ordered by chunk_id."""
        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, Chunk] = {}
        for retriever, weight in zip(self.retrievers, self.weights):
            for rank, (chunk, _score) in enumerate(retriever.search(query, self.depth), start=1):
                scores[chunk.chunk_id] += weight / (self.k_rrf + rank)
                chunks[chunk.chunk_id] = chunk
        ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
        return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in ranked[:k]]


class RerankRetriever:
    """Take the base retriever's top_n chunks and re-order them with a cross-encoder.

    A cross-encoder reads the question and one chunk together, so it judges their match more finely than an
    embedding can. It is too slow to run on every chunk, so it only re-scores the top_n that the base found.
    The scorer is any callable that takes (query, text) pairs and returns one score per pair. Tests pass a stub.
    A k larger than top_n still returns at most top_n chunks.
    """

    def __init__(
        self,
        base: Retriever,
        model_name: str = RERANK_MODEL,
        scorer: Callable[[list[tuple[str, str]]], Sequence[float]] | None = None,
        top_n: int = 30,
        device: str = "cpu",
    ):
        self.base = base
        self.scorer = scorer if scorer is not None else _load_cross_encoder(model_name, device)
        self.top_n = top_n

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The k best of the base's top_n chunks by cross-encoder score, best first. Ties are ordered by chunk_id."""
        candidates = [chunk for chunk, _score in self.base.search(query, self.top_n)]
        if not candidates:
            return []
        scores = [float(score) for score in self.scorer([(query, chunk.index_text) for chunk in candidates])]
        ranked = sorted(zip(candidates, scores), key=lambda pair: (-pair[1], pair[0].chunk_id))
        return ranked[:k]


class NullRetriever:
    """Finds nothing. It is the closed-book row: the answer model sees the question with no excerpts."""

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        return []


class OracleRetriever:
    """The ceiling of the answer step: each question gets exactly its gold chunks. It is not a real system.

    The gold chunks are located from the question's source pointer by locate_gold_chunks, the same function the
    scorer uses. A question with no located gold chunk gets nothing, and run_slice skips it: every unanswerable
    question, and an answerable one whose source matches no chunk. k is not applied, because a section source can
    locate more than k chunks, and the ceiling should see all of them. Every chunk gets the score 1.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.chunks_by_paper = chunks_by_paper(chunks)

    def search_for(self, question: dict, k: int) -> list[tuple[Chunk, float]]:
        gold_ids = locate_gold_chunks(question, self.chunks_by_paper)
        return [(self.chunks_by_id[chunk_id], 1.0) for chunk_id in gold_ids]


class WholePaperRetriever:
    """The whole-paper reference row (D17): each question gets every chunk of its own gold paper, in document order.

    Retrieval cannot miss here, but the answer model has to find the value in a whole paper instead of in 10
    chunks. k is not applied, and every chunk gets the score 1. The answer step caches the paper in the prompt, so
    the later questions about the same paper read it from the cache, at the cache-read price instead of the input
    price (answer.USD_PER_MILLION_TOKENS).
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks_by_paper = chunks_by_paper(chunks)

    def search_for(self, question: dict, k: int) -> list[tuple[Chunk, float]]:
        return [(chunk, 1.0) for chunk in self.chunks_by_paper.get(question["paper_id"], [])]


def make_retriever(
    name: str,
    chunks: list[Chunk],
    *,
    cache_dir: Path | None,
    device: str = "cpu",
    dense_weight: float = 1.0,
    family_names: bool = False,
) -> Retriever | QuestionAwareRetriever:
    """Build the retriever called `name`, one of RETRIEVER_NAMES, over the chunks.

    hybrid fuses BM25 (weight 1) and dense (weight dense_weight), top 100 of each, k_rrf = 60. A dense_weight of 1
    is plain RRF. hybrid_rerank re-ranks the hybrid's top 30. cache_dir holds the chunk embeddings of the dense
    models. oracle and whole_paper are the reference rows, and they are QuestionAwareRetrievers. family_names makes
    BM25 read alloy names with an x (family_names.py); the dense part stays the same.
    """
    if name == "bm25":
        if family_names:
            return BM25Retriever(chunks, chunk_tokens=family_chunk_tokens, query_tokens=family_question_tokens)
        return BM25Retriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, cache_dir=cache_dir, device=device)
    if name == "hybrid":
        dense = DenseRetriever(chunks, cache_dir=cache_dir, device=device)
        bm25 = make_retriever("bm25", chunks, cache_dir=None, family_names=family_names)
        return HybridRetriever([bm25, dense], weights=[1.0, dense_weight])
    if name == "hybrid_rerank":
        options = {"device": device, "dense_weight": dense_weight, "family_names": family_names}
        hybrid = make_retriever("hybrid", chunks, cache_dir=cache_dir, **options)
        return RerankRetriever(hybrid, device=device)
    if name == "none":
        return NullRetriever()
    if name == "oracle":
        return OracleRetriever(chunks)
    if name == "whole_paper":
        return WholePaperRetriever(chunks)
    raise ValueError(f"unknown retriever {name!r}; choose one of {', '.join(RETRIEVER_NAMES)}")


def truncated_chunks(retriever: Retriever) -> int | None:
    """How many chunks the embedding model cut short, or None when the retriever has no embedding model.

    For hybrid and hybrid_rerank this looks inside for the dense retriever.
    """
    if isinstance(retriever, DenseRetriever):
        return retriever.truncated
    if isinstance(retriever, RerankRetriever):
        return truncated_chunks(retriever.base)
    if isinstance(retriever, HybridRetriever):
        counts = [count for count in map(truncated_chunks, retriever.retrievers) if count is not None]
        return counts[0] if counts else None
    return None


def _load_encoder(model_name: str, device: str):
    # Imported here, not at the top: torch takes seconds to load, and BM25 runs do not need it.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def _load_cross_encoder(model_name: str, device: str) -> Callable[[list[tuple[str, str]]], Sequence[float]]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device=device)
    return lambda pairs: model.predict(pairs, show_progress_bar=False)


def _normalize(vectors) -> np.ndarray:
    """Scale each row to length 1. A row of zeros stays zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def _sha256_of(texts: list[str]) -> str:
    """One hash over all the texts in order. A NUL byte ends each text, so ["ab", "c"] and ["a", "bc"] differ."""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8") + b"\0")
    return digest.hexdigest()


def _save_atomically(vectors: np.ndarray, path: Path) -> None:
    """Write to a temporary file in the same folder, then rename it into place.

    A crash mid-write leaves no half-written .npy that a later run would load as if it were complete. When the
    write raises, the temporary file is removed before the error goes on.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        try:
            np.save(f, vectors)
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)
