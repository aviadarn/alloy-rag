"""Find the gold chunks of a question: the chunks of its gold paper that hold its value.

The annotator's source pointer says where the value is: a quote, a table, a figure or a section. The scorer uses
these chunks for hit@k, and the oracle row gives exactly these chunks to the answer model. Both import
locate_gold_chunks from here, so they always agree.
"""

import re
from itertools import pairwise

from rapidfuzz import fuzz

from alloy_rag.chunking import TABLE_CAPTION, Chunk

# D9: the lowest rapidfuzz partial_ratio (0 to 100) at which a chunk counts as holding a quoted source.
QUOTE_MIN_SCORE = 90
# A section number at the start of a title: "3.2" in "3.2. Mechanical Properties" and in "3.2 Phase Identification".
SECTION_NUMBER = re.compile(r"\d+(?:\.\d+)*")


def chunks_by_paper(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    """Each paper's chunks in document order, which is chunk_id order, as locate_gold_chunks expects them."""
    grouped: dict[str, list[Chunk]] = {}
    for chunk in sorted(chunks, key=lambda chunk: chunk.chunk_id):
        grouped.setdefault(chunk.paper_id, []).append(chunk)
    return grouped


def locate_gold_chunks(question: dict, chunks_by_paper: dict[str, list[Chunk]]) -> list[str]:
    """The ids of the gold paper's chunks that hold the question's value, found from its source pointer.

    chunks_by_paper lists each paper's chunks in document order. Only the gold paper is searched. An empty list
    means the value could not be located: the source type is "none", the question is unanswerable, or no chunk
    matched.
    """
    chunks = chunks_by_paper.get(question["paper_id"], [])
    source = question["source"]
    match question["source_type"]:
        case "quote":
            found = _quote_chunks(source, chunks)
        case "table":
            found = _table_chunks(source, chunks)
        case "figure":
            found = _figure_chunks(source, chunks)
        case "section":
            found = _section_chunks(source, chunks)
        case _:
            found = []
    return [chunk.chunk_id for chunk in found]


def _quote_chunks(source: str, chunks: list[Chunk]) -> list[Chunk]:
    """Chunks whose body holds the quote, allowing small differences.

    Most quotes are not word for word: the annotator adds a prefix such as "3.4: ", or a note. So the match is fuzzy:
    partial_ratio scores the best-matching stretch of the body against the quote, after case and spacing are made
    the same.
    """
    quote = _plain(source)
    return [chunk for chunk in chunks if fuzz.partial_ratio(quote, _plain(chunk.body)) >= QUOTE_MIN_SCORE]


def _table_chunks(source: str, chunks: list[Chunk]) -> list[Chunk]:
    """The table chunk of table N, where N is the first number in the source ("Table 2" gives table 2).

    The chunker joins a "Table N." caption to the table below it, so the table chunk starts with the caption. Some
    papers put the caption under the table instead. The caption then starts the next text chunk, and the table is
    the chunk just before it. That second rule is used only when no table chunk starts with the caption, and only
    for a table chunk without a caption of its own.
    """
    number = _first_number(source)
    if number is None:
        return []
    caption = f"Table {number}."
    caption_above = [chunk for chunk in chunks if chunk.kind == "table" and chunk.body.startswith(caption)]
    if caption_above:
        return caption_above
    return [
        table
        for table, after in pairwise(chunks)
        if table.kind == "table"
        and not TABLE_CAPTION.match(table.body)
        and after.kind == "text"
        and after.body.startswith(caption)
    ]


def _figure_chunks(source: str, chunks: list[Chunk]) -> list[Chunk]:
    """Chunks with a caption line for figure N, where N is the first number in the source.

    Journals write captions in three ways: "Figure 3. SEM image ...", "Figure 3 | SEM image ..." (Nature) and
    "Fig. 3 SEM image ..." (Springer). A line such as "Figure 3 shows ..." only mentions the figure, so it does not
    count: the number must be followed by a dot, a bar, or a word with a capital letter or a bracket.
    """
    number = _first_number(source)
    if number is None:
        return []
    caption = re.compile(rf"^(?:Figure|Fig\.)\s*{number}(?:\.|\s*\||\s+[A-Z(])", re.MULTILINE)
    return [chunk for chunk in chunks if caption.search(chunk.body)]


def _section_chunks(source: str, chunks: list[Chunk]) -> list[Chunk]:
    """Every chunk of the source's section and of its subsections.

    "3.2. Mechanical Properties" takes the chunks of the sections numbered 3.2, 3.2.1, 3.2.2 and so on. A source
    without a number must equal the section title.
    """
    number = _section_number(source)
    if number is None:
        return [chunk for chunk in chunks if chunk.section == source.strip()]
    return [chunk for chunk in chunks if _in_section(_section_number(chunk.section), number)]


def _in_section(number: str | None, section: str) -> bool:
    return number is not None and (number == section or number.startswith(section + "."))


def _section_number(title: str) -> str | None:
    match = SECTION_NUMBER.match(title.strip())
    return match.group() if match else None


def _first_number(text: str) -> int | None:
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None


def _plain(text: str) -> str:
    return " ".join(text.split()).lower()
