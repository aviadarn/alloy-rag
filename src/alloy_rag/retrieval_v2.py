"""Retrieval v2: six search switches on top of today's hybrid search. Exploratory and dev-only.

analysis/EXPLORATORY-retrieval-v2.md is the plan: every v2 row is exploratory, and v2 never runs on the test split.

V2Settings holds the six switches. Their defaults give exactly today's hybrid row with contexts, and
context_in=none gives exactly today's hybrid row without them. The other values are new:

- S1 embedder: the dense model, BAAI/bge-small, -base or -large (en-v1.5), all with the same BGE query prefix.
- S2 context_in: which index sees the LLM-written chunk context. "both" (today), "bm25" (BM25 indexes header,
  context and body, but dense embeds header and body only), or "none" (both indexes see header and body only).
- S3 neighbours: with 1, the chunk just before and just after each of the top 5 results is added after the top k.
- S4 fusion: how the BM25 list and the dense list become one list (rrf, slots, rerank_union, rerank_rrf).
- S5 table_rows: with 1, each data row of a table is also indexed as its own small entry (a "mini-chunk").
- S6 query_expansion: with 1, BM25 searches with the question plus abbreviations and alloy spellings
  (query_expansion.py). Dense always gets the original question.
- S7 sentences (added 2026-11-30, analysis/EXPLORATORY-sentences.md): with 1, each prose sentence that holds a number
  is also indexed as its own small entry, with the sentence before it, so a value quoted in running text is not
  drowned out by the rest of a long chunk. With "bm25", only BM25 indexes them and dense sees the chunks alone (a
  variant added after the first dev numbers showed the entries pushing tables down). It is left out of the settings
  string while it is 0, so the strings of the earlier pre-registrations stay exactly as they were.

Every result is a canonical corpus chunk: the chunk object that was passed in, with its context, looked up by
chunk_id. The copies made inside (a chunk without its context, a table row mini-chunk) never leave the retriever. So
the reranker and the answer model always see the full index_text: header, context and body.
"""

import re
from dataclasses import asdict, dataclass, fields, replace
from itertools import zip_longest

from alloy_rag.chunking import Chunk
from alloy_rag.gold_chunks import chunks_by_paper
from alloy_rag.query_expansion import expand_query
from alloy_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever

# Every v2 entry point refuses the test split with this message. The test split stays frozen by PREREGISTRATION.md.
DEV_ONLY = "v2 is exploratory and dev-only; see analysis/EXPLORATORY-retrieval-v2.md"
# The values of each switch, in the order the switches are written in a settings string. The first is the default.
SWITCHES: dict[str, tuple] = {
    "embedder": ("small", "base", "large"),
    "context_in": ("both", "bm25", "none"),
    "neighbours": (0, 1),
    "fusion": ("rrf", "slots", "rerank_union", "rerank_rrf"),
    "table_rows": (0, 1),
    "query_expansion": (0, 1),
    "sentences": (0, 1, "bm25"),
}
# The switches that a settings string and as_dict name only when they are on, because they came after the
# pre-registrations were written: "...,query_expansion=1" stays the very string those files hold.
LATER_SWITCHES = ("sentences",)
# Today's hybrid: each list gives its top 100, and k_rrf = 60 (HybridRetriever explains RRF).
RRF_DEPTH = 100
RRF_K = 60
# Both rerank fusions re-score candidates from lists 30 deep, as today's hybrid_rerank does.
RERANK_DEPTH = 30
# S3: the top results whose neighbours are added. 5 results with at most 2 neighbours each add at most 10 chunks.
NEIGHBOUR_SOURCES = 5
# S5: a mini-chunk's id is its table's id, this mark, and the row number: "paper::0012#r3" is row 3 of paper::0012.
ROW_MARK = "#r"
# S7: a sentence entry's id is its chunk's id, this mark, and the number of the entry within the chunk.
SENTENCE_MARK = "#s"
_ENTRY_MARK = re.compile(r"#[rs]\d+$")
# A sentence ends at ".", "!" or "?" followed by a space and a capital letter or an opening bracket, so "1.5" and
# "approx. 5" never end one. A piece that ends with a common abbreviation or one capital initial is joined to the next.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_ABBREVIATION_END = re.compile(
    r"(?:\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Tab|Sec|No|ca|cf|vs|approx|resp|wt|at|vol|al)|\be\.g|\bi\.e|\b[A-Z])\.$"
)
_DIGIT = re.compile(r"\d")
# A markdown separator line, such as "| --- | --- |" or "|:---|---:|": only bars, dashes, colons and spaces.
SEPARATOR_LINE = re.compile(r"^\|[\s:|-]*-[\s:|-]*$")


@dataclass(frozen=True)
class V2Settings:
    """The six v2 switches. The defaults are today's hybrid row with contexts (dev-hybrid-ctx)."""

    embedder: str = "small"
    context_in: str = "both"
    neighbours: int = 0
    fusion: str = "rrf"
    table_rows: int = 0
    query_expansion: int = 0
    sentences: int | str = 0

    def __post_init__(self):
        for name, values in SWITCHES.items():
            if getattr(self, name) not in values:
                raise ValueError(_bad_value(name, getattr(self, name)))

    @classmethod
    def parse(cls, text: str) -> "V2Settings":
        """Settings from a string such as "embedder=large,neighbours=1". A switch left out keeps its default.

        An empty string gives the defaults. An unknown switch, an unknown value or a switch given twice is an error.
        """
        values: dict[str, object] = {}
        for part in (part.strip() for part in text.split(",")):
            if not part:
                continue
            name, equals, value = (piece.strip() for piece in part.partition("="))
            if not equals:
                raise ValueError(f"v2 setting {part!r} has no '='; write each one as key=value, such as embedder=large")
            if name not in SWITCHES:
                raise ValueError(f"unknown v2 switch {name!r}; choose from {', '.join(SWITCHES)}")
            if name in values:
                raise ValueError(f"v2 switch {name!r} is given twice")
            # The values are compared as text, so "1" from the command line becomes the number 1.
            by_text = {str(allowed): allowed for allowed in SWITCHES[name]}
            if value not in by_text:
                raise ValueError(_bad_value(name, value))
            values[name] = by_text[value]
        return cls(**values)

    def _named(self) -> list[str]:
        """The switches a string names: all of them, except a LATER_SWITCHES one while it has its default."""
        default = V2Settings()
        return [
            f.name
            for f in fields(self)
            if f.name not in LATER_SWITCHES or getattr(self, f.name) != getattr(default, f.name)
        ]

    def as_dict(self) -> dict:
        values = asdict(self)
        return {name: values[name] for name in self._named()}

    def as_string(self) -> str:
        """Every switch with its value, in the SWITCHES order, so equal settings always give the same string.

        A later switch is named only when it is on. Worked example: BEST is still
        "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1", and BEST with
        sentence entries is the same string followed by ",sentences=1".
        """
        return ",".join(f"{name}={getattr(self, name)}" for name in self._named())

    def label(self) -> str:
        """Only the switches that differ from the defaults, such as "embedder=base,table_rows=1", or "defaults"."""
        default = V2Settings()
        changed = [
            f"{f.name}={getattr(self, f.name)}"
            for f in fields(self)
            if getattr(self, f.name) != getattr(default, f.name)
        ]
        return ",".join(changed) or "defaults"

    @property
    def model_name(self) -> str:
        return f"BAAI/bge-{self.embedder}-en-v1.5"


def _bad_value(name: str, value) -> str:
    return f"unknown value {value!r} for v2 switch {name}; choose one of {', '.join(map(str, SWITCHES[name]))}"


class V2Retriever:
    """Today's hybrid search with the six v2 switches. search(query, k) returns canonical chunks, best first.

    chunks are the canonical corpus chunks, with their contexts when context_in is "both" or "bm25". encoder and
    scorer are the embedding model and the cross-encoder. When they are None, they are loaded here (on `device`), as
    DenseRetriever and RerankRetriever load them. Tests pass fakes. self.encoder and self.scorer are the models used,
    so a sweep can hand them to the next retriever and load each model only once. self.scorer is None for a fusion
    that does not re-rank, unless one was given.

    cache_dir holds the chunk embeddings, with DenseRetriever's file names. The canonical chunks and the table rows are
    embedded as two blocks, in two files, so switching table_rows on never embeds the chunks again. The chunk block
    of embedder=small with context_in=both on the CPU is the very file the paid hybrid row wrote.

    self.truncated and self.truncated_rows count the chunks and the rows that the embedding model cut short.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        settings: V2Settings,
        cache_dir=None,
        device: str = "cpu",
        encoder=None,
        scorer=None,
    ):
        self.settings = settings
        self.chunks = list(chunks)
        self.chunks_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.by_paper = chunks_by_paper(self.chunks)
        self.position = document_positions(self.by_paper)  # for neighbours: built once, used by every search
        _check_contexts(self.chunks, settings)

        # S5 and S7: the extra entries (table rows and sentences), indexed beside the chunks and collapsed back. With
        # sentences="bm25" only BM25 gets the sentence entries; dense gets the table rows alone.
        table_rows = table_row_chunks(self.chunks) if settings.table_rows else []
        sentence_rows = sentence_chunks(self.chunks) if settings.sentences else []
        rows = table_rows + sentence_rows
        dense_rows = table_rows + (sentence_rows if settings.sentences == 1 else [])
        self.n_rows = len(rows)
        # S2: the text each index sees. A copy without its context is used only inside the index.
        bm25_sees_context = settings.context_in in ("both", "bm25")
        dense_sees_context = settings.context_in == "both"

        def bm25_view(chunk: Chunk) -> Chunk:
            return chunk if bm25_sees_context else replace(chunk, context="")

        def dense_view(chunk: Chunk) -> Chunk:
            return chunk if dense_sees_context else replace(chunk, context="")

        # S5: the rows are extra entries in the one BM25 index. They change its IDF and its average chunk length, so
        # with table_rows=1 even a chunk that no row touches can get another BM25 score than with table_rows=0.
        self.bm25 = _BM25List(
            BM25Retriever([bm25_view(chunk) for chunk in [*self.chunks, *rows]]),
            self.chunks_by_id,
            has_rows=bool(rows),
            expand=bool(settings.query_expansion),
        )
        chunk_block = DenseRetriever(
            [dense_view(chunk) for chunk in self.chunks],
            model_name=settings.model_name,
            encoder=encoder,
            cache_dir=cache_dir,
            device=device,
        )
        self.encoder = chunk_block.encoder
        row_block = None
        if dense_rows:
            row_block = DenseRetriever(
                [dense_view(row) for row in dense_rows],
                model_name=settings.model_name,
                encoder=self.encoder,
                cache_dir=cache_dir,
                device=device,
            )
        self.truncated = chunk_block.truncated
        self.truncated_rows = row_block.truncated if row_block else 0
        self.dense = _DenseList(chunk_block, row_block, self.chunks_by_id)

        # S4: the fusion. Each one is a retriever with search(query, k) over canonical chunks.
        self.scorer = scorer
        hybrid = HybridRetriever([self.bm25, self.dense], depth=RRF_DEPTH, k_rrf=RRF_K)
        if settings.fusion == "rrf":
            self.fused = hybrid
        elif settings.fusion == "slots":
            self.fused = _Slots(self.bm25, self.dense)
        else:
            base = hybrid if settings.fusion == "rerank_rrf" else _Union(self.bm25, self.dense)
            self.fused = RerankRetriever(base, scorer=scorer, top_n=RERANK_DEPTH, device=device)
            self.scorer = self.fused.scorer

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The top k chunks of the fusion, best first, then (with neighbours=1) their neighbours.

        So a search returns at most k chunks, or at most k + 10 with neighbours=1.
        """
        results = [(self.chunks_by_id[chunk.chunk_id], score) for chunk, score in self.fused.search(query, k)]
        if self.settings.neighbours:
            results = add_neighbours(results, self.by_paper, self.position)
        return results


def _check_contexts(chunks: list[Chunk], settings: V2Settings) -> None:
    """Refuse chunks whose contexts do not fit the context_in switch.

    "both" and "bm25" index the contexts, so the chunks must have them. "none" stands for a row with no paid context
    at all, so the chunks must have none: the reranker and the answer model read the full index_text, and a context
    there would leak into a row that claims to have none.
    """
    with_context = sum(1 for chunk in chunks if chunk.context)
    if settings.context_in == "none" and with_context:
        raise ValueError(
            f"context_in=none uses no context, but {with_context} chunks carry one, which the reranker and the answer "
            "model would still read; load the chunks without contexts"
        )
    if settings.context_in != "none" and chunks and not with_context:
        raise ValueError(
            f"context_in={settings.context_in} indexes the chunk contexts, but no chunk has one; load them first "
            "(run_slice --contexts), or use context_in=none"
        )


# --- S3: neighbours ---


def document_positions(by_paper: dict[str, list[Chunk]]) -> dict[str, int]:
    """The place of each chunk in its own paper, counted from 0: {"p::0000": 0, "p::0001": 1, ...}."""
    return {chunk.chunk_id: index for chunks in by_paper.values() for index, chunk in enumerate(chunks)}


def add_neighbours(
    results: list[tuple[Chunk, float]], by_paper: dict[str, list[Chunk]], position: dict[str, int] | None = None
) -> list[tuple[Chunk, float]]:
    """The results, then the chunk just before and just after each of the top 5 results in its own paper.

    by_paper lists each paper's chunks in document order (gold_chunks.chunks_by_paper). The original results keep
    their order and come first. The neighbours follow in the order they are found: for result 1 the chunk before it,
    then the chunk after it, then the same for result 2, and so on. A chunk already in the list is not added again,
    and the first and last chunks of a paper have only one neighbour. A neighbour has no search score, so it gets 0.0.

    Example: results [p::0004, q::0001] give [p::0004, q::0001, p::0003, p::0005, q::0000, q::0002].
    A table is placed after the paragraph that first cites it, so the chunk before a table is usually that paragraph.
    position is document_positions(by_paper). V2Retriever builds it once and passes it in; without it, it is built here.
    """
    position = document_positions(by_paper) if position is None else position
    taken = {chunk.chunk_id for chunk, _ in results}
    added: list[tuple[Chunk, float]] = []
    for chunk, _score in results[:NEIGHBOUR_SOURCES]:
        paper = by_paper[chunk.paper_id]
        index = position[chunk.chunk_id]
        for neighbour_index in (index - 1, index + 1):
            if 0 <= neighbour_index < len(paper) and paper[neighbour_index].chunk_id not in taken:
                taken.add(paper[neighbour_index].chunk_id)
                added.append((paper[neighbour_index], 0.0))
    return results + added


# --- S4: the fusions that today's code does not have ---


def interleave(
    first: list[tuple[Chunk, float]], second: list[tuple[Chunk, float]], k: int
) -> list[tuple[Chunk, float]]:
    """The slots fusion: first #1, second #1, first #2, second #2, ..., skipping a chunk already taken, until k.

    When one list runs out, the other one goes on alone. There is no fused score, so each chunk gets 1 / its place
    (1, 1/2, 1/3, ...), which only keeps the order.
    Example: first [a, b, c] and second [b, d] with k = 3 give a, b, d (b from the first list is already taken).
    """
    taken: dict[str, Chunk] = {}
    for pair in zip_longest(first, second):
        for item in pair:
            if item is not None and item[0].chunk_id not in taken and len(taken) < k:
                taken[item[0].chunk_id] = item[0]
    return [(chunk, 1 / place) for place, chunk in enumerate(taken.values(), start=1)]


class _Slots:
    """The slots fusion over the BM25 list and the dense list (see interleave)."""

    def __init__(self, bm25, dense):
        self.bm25 = bm25
        self.dense = dense

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        # k from each list is always enough: after n turns, the first list alone has given n different chunks.
        return interleave(self.bm25.search(query, k), self.dense.search(query, k), k)


class _Union:
    """The candidates of rerank_union: the BM25 top n, then the chunks of the dense top n that BM25 did not give.

    RerankRetriever asks for its top_n (30), so the candidates are the union of the two top-30 lists: between 30 and
    60 chunks. The order does not change the re-ranked result, because each candidate is scored on its own. The
    scores here are the ones of the list that gave the chunk; the reranker ignores them.
    """

    def __init__(self, bm25, dense):
        self.bm25 = bm25
        self.dense = dense

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        union: dict[str, tuple[Chunk, float]] = {}
        for chunk, score in [*self.bm25.search(query, k), *self.dense.search(query, k)]:
            union.setdefault(chunk.chunk_id, (chunk, score))
        return list(union.values())


# --- S5: table rows ---


def table_row_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """One mini-chunk for every data row of every table chunk, in chunk order and then row order.

    A mini-chunk's id is f"{table id}#r{n}", with n counting the data rows from 1. Its header, context, paper and
    section are copied from the table. Its body is the table's caption lines (every non-blank line that is not a
    "|" line), the column-header line (the first "|" line), and that one row. Separator lines such as "| --- |" are
    skipped, and so is a table with no data row. Example, for row 1 of a table:

        Table 2. Tensile properties of the annealed alloys.
        | Alloy | YS (MPa) | UTS (MPa) |
        | CoCrFeNi | 210 | 520 |
    """
    rows: list[Chunk] = []
    for table in chunks:
        if table.kind != "table":
            continue
        lines = [line for line in table.body.splitlines() if line.strip()]
        caption = [line for line in lines if not line.startswith("|")]
        table_lines = [line for line in lines if line.startswith("|") and not SEPARATOR_LINE.match(line)]
        column_header, data_rows = table_lines[:1], table_lines[1:]
        for n, row in enumerate(data_rows, start=1):
            body = "\n".join([*caption, *column_header, row])
            rows.append(replace(table, chunk_id=f"{table.chunk_id}{ROW_MARK}{n}", body=body, oversize=False))
    return rows


def split_sentences(text: str) -> list[str]:
    """The sentences of a text, with its white space made single.

    Worked example: "It was 1.5 GPa (Fig. 2). We added e.g. Ni and Co. Yes." gives "It was 1.5 GPa (Fig. 2).",
    "We added e.g. Ni and Co." and "Yes.": a decimal point, "Fig. 2" and "e.g. Ni" never end a sentence.
    """
    sentences: list[str] = []
    for piece in _SENTENCE_END.split(" ".join(text.split())):
        if not piece:
            continue
        if sentences and _ABBREVIATION_END.search(sentences[-1]):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return sentences


def sentence_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """One entry for every sentence that holds a digit, in every prose (non-table) chunk, in chunk order.

    The entry's body is the sentence before it (when there is one) and the sentence, so the entry keeps the alloy that
    the sentence before often names. Its id is f"{chunk id}#s{n}", with n counting the chunk's entries from 1, and its
    header, context, paper and section are the chunk's. Worked example: "Ingots were arc melted. The yield strength
    reached 400 MPa." gives one entry, "paper::0003#s1", with both sentences as its body.
    """
    entries: list[Chunk] = []
    for chunk in chunks:
        if chunk.kind == "table":
            continue
        sentences = split_sentences(chunk.body)
        n = 0
        for i, sentence in enumerate(sentences):
            if not _DIGIT.search(sentence):
                continue
            n += 1
            body = " ".join(sentences[max(0, i - 1) : i + 1])
            entries.append(replace(chunk, chunk_id=f"{chunk.chunk_id}{SENTENCE_MARK}{n}", body=body, oversize=False))
    return entries


def collapse_rows(found: list[tuple[Chunk, float]], chunks_by_id: dict[str, Chunk]) -> list[tuple[Chunk, float]]:
    """A ranked list of index entries turned into canonical chunks: a row counts as its table, at the row's rank.

    Each table keeps its best rank (and the score at that rank), and its later entries are dropped. Example: [table
    T row 2, chunk A, table T, T row 1] gives [T, A]. Without rows, this only swaps each entry for its canonical chunk.
    """
    collapsed: dict[str, tuple[Chunk, float]] = {}
    for entry, score in found:
        parent_id = _ENTRY_MARK.sub("", entry.chunk_id)
        if parent_id not in collapsed:
            collapsed[parent_id] = (chunks_by_id[parent_id], score)
    return list(collapsed.values())


class _BM25List:
    """The BM25 list of v2: search(query, k) gives the top k canonical chunks.

    With query expansion, BM25 searches with the expanded question. With table rows, the whole ranking is read, so
    that k different tables and chunks remain after the rows are collapsed into their tables.
    """

    def __init__(self, index: BM25Retriever, chunks_by_id: dict[str, Chunk], has_rows: bool, expand: bool):
        self.index = index
        self.chunks_by_id = chunks_by_id
        self.has_rows = has_rows
        self.expand = expand

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        bm25_query = expand_query(query) if self.expand else query
        depth = len(self.index.chunks) if self.has_rows else k
        return collapse_rows(self.index.search(bm25_query, depth), self.chunks_by_id)[:k]


class _DenseList:
    """The dense list of v2: search(query, k) gives the top k canonical chunks, from the chunk and row blocks.

    With rows, both blocks are ranked in full and merged by score (ties by id), then the rows are collapsed. The
    query is then embedded once per block. Without rows, this is exactly DenseRetriever.search over the chunks.
    """

    def __init__(self, chunk_block: DenseRetriever, row_block: DenseRetriever | None, chunks_by_id: dict[str, Chunk]):
        self.chunk_block = chunk_block
        self.row_block = row_block
        self.chunks_by_id = chunks_by_id

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self.row_block is None:
            return collapse_rows(self.chunk_block.search(query, k), self.chunks_by_id)
        found = [
            *self.chunk_block.search(query, len(self.chunk_block.chunks)),
            *self.row_block.search(query, len(self.row_block.chunks)),
        ]
        found.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return collapse_rows(found, self.chunks_by_id)[:k]
