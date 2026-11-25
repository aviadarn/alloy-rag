"""Cut each paper into chunks for retrieval: one chunk per table, and paragraphs packed up to about 400 tokens.

Most answers in this evaluation sit in tables, so a table is never split. Its caption and all its rows stay in one
chunk, even when that chunk is larger than the limit. Text is cut only between paragraphs, and never across a
"## " section heading.

Every chunk gets a free header that names its paper and section, such as
"[Paper: Microstructure of CoCrFeNi | Section: 3. Results]". The header is indexed and shown to the answer model,
so a table that never names its alloy can still be found through the alloy in the paper title.

chunk_paper_fixed is the comparison row (D16): fixed windows of about 300 tokens that ignore the structure, so they
can cut a table in two.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MAX_TOKENS = 400
# D16: the fixed windows hold about 300 tokens, and each one repeats the last 50 tokens of the window before it.
FIXED_WINDOW_TOKENS = 300
FIXED_OVERLAP_TOKENS = 50
CHUNKING_STRATEGIES = ("section", "fixed")
# A rough token count with no tokenizer dependency: English runs at about 1.3 tokens per word.
TOKENS_PER_WORD = 1.3
HEADING = "## "
FRONT_SECTION = "(front)"
# The first line of a table caption, such as "Table 2. Ultimate tensile strength ...", "Table1.", "TABLE 1:" or
# "Table 1 The ...". Some text must follow the number, so a sentence like "Tables 2 and 3 show" does not match.
TABLE_CAPTION = re.compile(r"^table\s*\d+\s*[.:]?\s", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a paper.

    header: "[Paper: <title> | Section: <section>]", built from the markdown for free.
    context: a sentence an LLM writes to place the chunk in its paper (Anthropic's "contextual retrieval").
        It is "" unless run_slice --contexts fills it in, for the contextual retrieval row (contextualize.py).
    oversize: the body is over the token limit. Only a table or a single long paragraph can be, because
        neither is ever split.
    """

    chunk_id: str
    paper_id: str
    section: str
    kind: Literal["text", "table"]
    header: str
    body: str
    context: str = ""
    oversize: bool = False

    @property
    def index_text(self) -> str:
        """The text that is indexed and shown to the answer model: the header, the context if any, then the body."""
        return "\n".join(part for part in (self.header, self.context, self.body) if part)


@dataclass(frozen=True)
class _Block:
    """A piece that is never split: a text paragraph, or a table with its caption."""

    kind: Literal["text", "table"]
    text: str


def estimate_tokens(text: str) -> float:
    return len(text.split()) * TOKENS_PER_WORD


def load_corpus(data_dir: Path, strategy: str = "section") -> list[Chunk]:
    """Chunk every gold and distractor paper in data_dir/papers. The paper id is the file name without ".md".

    strategy is "section" (chunk_paper, the default) or "fixed" (chunk_paper_fixed). The chunks are returned sorted
    by chunk_id, so every run sees them in the same order.
    """
    if strategy == "section":
        chunker = chunk_paper
    elif strategy == "fixed":
        chunker = chunk_paper_fixed
    else:
        raise ValueError(f"unknown chunking {strategy!r}; choose one of {', '.join(CHUNKING_STRATEGIES)}")
    papers = data_dir / "papers"
    paths = [*(papers / "gold").glob("*.md"), *(papers / "distractors").glob("*.md")]
    chunks = [chunk for path in paths for chunk in chunker(path.stem, path.read_text(encoding="utf-8"))]
    return sorted(chunks, key=lambda chunk: chunk.chunk_id)


def corpus_hash(chunks: list[Chunk]) -> str:
    """A short hash of every chunk id and body, in order. Chunks with the same ids but other text give another hash.

    The context is left out, so a run with contexts and the scorer, which loads the corpus without them, agree.
    """
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(json.dumps([chunk.chunk_id, chunk.body]).encode("utf-8"))
    return digest.hexdigest()[:16]


def chunk_paper(paper_id: str, markdown: str, max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    """Cut one paper into chunks, numbered f"{paper_id}::0000" upward in document order.

    The token limit counts the body only. The header adds about 20 to 40 tokens on top.
    """
    lines = markdown.splitlines()
    title = _title(lines)
    chunks: list[Chunk] = []
    for section, section_lines in _sections(lines):
        for kind, body in _pack(_blocks(section_lines), max_tokens):
            chunks.append(
                Chunk(
                    chunk_id=f"{paper_id}::{len(chunks):04d}",
                    paper_id=paper_id,
                    section=section,
                    kind=kind,
                    header=f"[Paper: {title} | Section: {section}]",
                    body=body,
                    oversize=estimate_tokens(body) > max_tokens,
                )
            )
    return chunks


def chunk_paper_fixed(
    paper_id: str,
    markdown: str,
    window_tokens: float = FIXED_WINDOW_TOKENS,
    overlap_tokens: float = FIXED_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Cut one paper into fixed windows of words that ignore the structure (D16), numbered like chunk_paper's.

    Tokens are estimated as words * 1.3, so 300 tokens are 230 words and 50 tokens are 38 words (rounded down).
    Each window holds 230 words, and starts 192 words after the one before it, so two windows in a row share 38
    words. The last window may be shorter. A window can start or end in the middle of a line, a table or a section.

    The windows run over the same text that chunk_paper uses: the paper without its "## " heading lines. So only
    where the cuts fall differs between the two. Each window keeps the paper's own line breaks, and gets the same
    kind of header as a section chunk, with the section where the window starts. A window is a "table" when one of
    its lines is a table row ("| ... |").
    """
    window = int(window_tokens / TOKENS_PER_WORD)
    step = window - int(overlap_tokens / TOKENS_PER_WORD)
    lines = markdown.splitlines()
    title = _title(lines)
    text, words = _text_and_words(lines)
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        end = min(start + window, len(words))
        section = words[start].section
        body = text[words[start].start : words[end - 1].end]
        chunks.append(
            Chunk(
                chunk_id=f"{paper_id}::{len(chunks):04d}",
                paper_id=paper_id,
                section=section,
                kind="table" if any(_is_table_line(line) for line in body.splitlines()) else "text",
                header=f"[Paper: {title} | Section: {section}]",
                body=body,
            )
        )
        if end == len(words):
            break
    return chunks


@dataclass(frozen=True)
class _Word:
    """Where one word sits in the text (start and end positions), and the section it belongs to."""

    start: int
    end: int
    section: str


def _text_and_words(lines: list[str]) -> tuple[str, list[_Word]]:
    """The paper's text without its "## " heading lines, and every word of that text, in order.

    A word is any run of characters without a space or a line break. A heading line is left out of the text, and
    the words after it belong to its section. Words before the first heading are in the "(front)" section.
    """
    kept: list[str] = []
    words: list[_Word] = []
    offset = 0  # where the current line starts in the text
    section = FRONT_SECTION
    for line in lines:
        if line.startswith(HEADING):
            section = line.removeprefix(HEADING).strip()
            continue
        words += [_Word(offset + m.start(), offset + m.end(), section) for m in re.finditer(r"\S+", line)]
        kept.append(line)
        offset += len(line) + 1  # the line and the "\n" that joins it to the next one
    return "\n".join(kept), words


def _title(lines: list[str]) -> str:
    """The paper's first "## " heading, or "" when it has none."""
    return next((line.removeprefix(HEADING).strip() for line in lines if line.startswith(HEADING)), "")


def _sections(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Split the lines at every "## " heading. Lines before the first heading form the "(front)" section.

    The heading line itself is dropped, because the chunk header already names the section.
    """
    sections: list[tuple[str, list[str]]] = [(FRONT_SECTION, [])]
    for line in lines:
        if line.startswith(HEADING):
            sections.append((line.removeprefix(HEADING).strip(), []))
        else:
            sections[-1][1].append(line)
    return sections


def _blocks(lines: list[str]) -> list[_Block]:
    """Turn a section's lines into text paragraphs and tables, each table with its caption first.

    A caption right above a table joins it. Failing that, a caption right below a table joins it, unless that
    caption is followed by another table, because then it belongs to that table.
    """
    paragraphs = ["\n".join(paragraph) for paragraph in _paragraphs(lines)]
    blocks: list[_Block] = []
    for index, text in enumerate(paragraphs):
        previous = blocks[-1] if blocks else None
        next_text = paragraphs[index + 1] if index + 1 < len(paragraphs) else ""
        if _is_table_text(text):
            if previous and previous.kind == "text" and TABLE_CAPTION.match(previous.text):
                blocks[-1] = _Block("table", previous.text + "\n\n" + text)
            else:
                blocks.append(_Block("table", text))
        elif (
            previous
            and previous.kind == "table"
            and _is_table_text(previous.text)  # the table has no caption above it yet
            and TABLE_CAPTION.match(text)
            and not _is_table_text(next_text)
        ):
            blocks[-1] = _Block("table", text + "\n\n" + previous.text)
        else:
            blocks.append(_Block("text", text))
    return blocks


def _is_table_text(text: str) -> bool:
    """A paragraph of table rows. A table block that already has a caption starts with the caption, so it is not."""
    return _is_table_line(text)


def _paragraphs(lines: list[str]) -> list[list[str]]:
    """Group the non-blank lines into paragraphs.

    A paragraph starts after a blank line, at a "Table N." caption, and wherever table lines ("| ... |") meet
    other lines. So a table never shares a paragraph with prose, even when no blank line separates them.
    """
    paragraphs: list[list[str]] = []
    previous = ""
    for line in lines:
        if line.strip():
            if _starts_paragraph(line, previous):
                paragraphs.append([line])
            else:
                paragraphs[-1].append(line)
        previous = line
    return paragraphs


def _starts_paragraph(line: str, previous: str) -> bool:
    after_blank = not previous.strip()
    table_edge = _is_table_line(line) != _is_table_line(previous)
    return after_blank or table_edge or bool(TABLE_CAPTION.match(line))


def _is_table_line(line: str) -> bool:
    return line.startswith("|")


def _pack(blocks: list[_Block], max_tokens: int) -> list[tuple[str, str]]:
    """Group a section's blocks into chunk bodies, as (kind, body) pairs, in document order.

    Each table becomes a chunk of its own. Text paragraphs are packed greedily: a paragraph joins the current chunk
    while the chunk stays within max_tokens. A paragraph that is too large on its own becomes one oversize chunk.
    """
    bodies: list[tuple[str, str]] = []
    pending: list[str] = []  # the paragraphs of the text chunk being filled
    for block in blocks:
        if block.kind == "text" and estimate_tokens("\n\n".join([*pending, block.text])) <= max_tokens:
            pending.append(block.text)
            continue
        if pending:
            bodies.append(("text", "\n\n".join(pending)))
        if block.kind == "table":
            bodies.append(("table", block.text))
            pending = []
        else:
            pending = [block.text]
    if pending:
        bodies.append(("text", "\n\n".join(pending)))
    return bodies
