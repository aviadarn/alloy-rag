"""Retrievers find the chunks most likely to hold an answer. BM25 is the first one, and the baseline for later ones."""

import math
from collections import Counter, defaultdict
from typing import Protocol, runtime_checkable

from alloy_rag.chunking import Chunk
from alloy_rag.tokenize import tokenize


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first."""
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
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        counts = [Counter(tokenize(chunk.index_text)) for chunk in self.chunks]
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
        for token in tokenize(query):
            for index, f in self._postings.get(token, []):
                length_norm = 1 - self.b + self.b * self._lengths[index] / self._avg_length
                scores[index] += self._idf[token] * f * (self.k1 + 1) / (f + self.k1 * length_norm)
        return scores
