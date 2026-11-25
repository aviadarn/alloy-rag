import json
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

import pytest

from alloy_rag.chunking import Chunk, chunk_paper, chunk_paper_fixed, corpus_hash, estimate_tokens, load_corpus

FIXTURES = Path(__file__).parent / "fixtures"

TITLE = "Tensile Properties of CoCrFeNiMo0.2"
CAPTION = "Table 2. Ultimate tensile strength (UTS) at different temperatures."
TABLE = "| Temperature | UTS in MPa |\n| --- | --- |\n| 600 °C | 1006 ± 16 |\n| 700 °C | 840 ± 1 |"


def words(n: int, word: str = "grain") -> str:
    """A paragraph of n words, so its token estimate is n * 1.3."""
    return " ".join([word] * n)


def paper(*sections: str) -> str:
    return "\n\n".join(sections) + "\n"


# --- tables ---


def test_a_table_larger_than_the_limit_stays_one_chunk_and_is_flagged_oversize():
    rows = "\n".join(f"| Al | {n}.9 | 11.4 | 24.4 |" for n in range(60))
    big_table = "| Element | Matrix | Particles | Phase |\n| --- | --- | --- | --- |\n" + rows
    chunks = chunk_paper("p", paper(f"## {TITLE}", "Some text.", "Table 1. Phase compositions.", big_table))

    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert estimate_tokens(tables[0].body) > 600
    assert tables[0].oversize
    assert "| Al | 0.9 |" in tables[0].body and "| Al | 59.9 |" in tables[0].body


def test_a_table_caption_and_its_rows_land_in_the_same_chunk():
    chunks = chunk_paper("p", paper(f"## {TITLE}", "## 3. Results", "UTS rises with DS.", CAPTION, TABLE))

    with_caption = [c for c in chunks if CAPTION in c.body]
    assert len(with_caption) == 1
    table = with_caption[0]
    assert table.kind == "table"
    assert table.body == CAPTION + "\n\n" + TABLE
    assert not table.oversize


def test_a_table_without_a_caption_is_still_a_table_chunk():
    chunks = chunk_paper("p", paper(f"## {TITLE}", "Text before.", TABLE, "Text after."))
    assert [c.kind for c in chunks] == ["text", "table", "text"]
    assert chunks[1].body == TABLE


def test_a_caption_with_no_table_after_it_is_ordinary_text():
    figure = "Figure 3. Stress-strain curves at 700 °C."
    lonely_caption = "Table 9. A table that the converter could not read."
    chunks = chunk_paper("p", paper(f"## {TITLE}", figure, lonely_caption))
    assert [c.kind for c in chunks] == ["text"]
    assert figure in chunks[0].body and lonely_caption in chunks[0].body


def test_a_table_glued_to_text_without_a_blank_line_is_still_split_from_it():
    chunks = chunk_paper("p", paper(f"## {TITLE}", "A sentence right above the table.\n" + TABLE))
    assert [c.kind for c in chunks] == ["text", "table"]
    assert chunks[1].body == TABLE


def test_a_caption_below_the_table_joins_it_and_comes_first():
    chunks = chunk_paper("p", paper(f"## {TITLE}", "Before.", TABLE, CAPTION, "After."))
    assert [c.kind for c in chunks] == ["text", "table", "text"]
    assert chunks[1].body == CAPTION + "\n\n" + TABLE
    assert "After." == chunks[2].body and CAPTION not in chunks[2].body


def test_other_caption_forms_are_recognised_above_and_below_the_table():
    for caption in ("Table1. Hardness values.", "TABLE 1: Hardness values.", "Table 1 The hardness values."):
        above = chunk_paper("p", paper(f"## {TITLE}", caption, TABLE))
        below = chunk_paper("p", paper(f"## {TITLE}", TABLE, caption))
        assert [c.body for c in above] == [caption + "\n\n" + TABLE]
        assert [c.body for c in below] == [caption + "\n\n" + TABLE]


def test_a_caption_between_two_tables_goes_to_the_table_below_it():
    second = "Table 3. Hardness at room temperature."
    chunks = chunk_paper("p", paper(f"## {TITLE}", CAPTION, TABLE, second, TABLE))
    assert [c.body for c in chunks] == [CAPTION + "\n\n" + TABLE, second + "\n\n" + TABLE]


def test_a_sentence_that_only_starts_with_table_is_not_a_caption():
    chunks = chunk_paper("p", paper(f"## {TITLE}", TABLE, "Tables 2 and 3 list the results."))
    assert [c.kind for c in chunks] == ["table", "text"]
    assert chunks[0].body == TABLE


# --- packing text ---


def test_text_packs_greedily_up_to_the_limit_and_not_past_it():
    # Each paragraph is 100 words, about 130 tokens, so 3 fit under 400 and a 4th would not.
    paragraphs = [words(100, f"w{n}") for n in range(7)]
    chunks = chunk_paper("p", paper(f"## {TITLE}", *paragraphs), max_tokens=400)

    assert [c.body.count("\n\n") + 1 for c in chunks] == [3, 3, 1]
    assert all(estimate_tokens(c.body) <= 400 for c in chunks)
    assert not any(c.oversize for c in chunks)
    # Paragraphs keep their order and are never cut.
    assert "\n\n".join(c.body for c in chunks) == "\n\n".join(paragraphs)


def test_a_single_paragraph_larger_than_the_limit_stays_whole():
    big = words(400, "big")  # about 520 tokens
    chunks = chunk_paper("p", paper(f"## {TITLE}", "Short one.", big, "Short two."), max_tokens=400)

    assert [c.body for c in chunks] == ["Short one.", big, "Short two."]
    assert estimate_tokens(chunks[1].body) > 400
    assert [c.oversize for c in chunks] == [False, True, False]


def test_a_table_ends_the_text_chunk_before_it_so_order_is_kept():
    chunks = chunk_paper("p", paper(f"## {TITLE}", "Before.", CAPTION, TABLE, "After."))
    assert [(c.kind, c.body.split()[0]) for c in chunks] == [
        ("text", "Before."),
        ("table", "Table"),
        ("text", "After."),
    ]


# --- headers and sections ---


def test_headers_name_the_paper_title_and_the_section():
    markdown = paper(
        "entropy\n\nMDPI",
        f"## {TITLE}",
        "Abstract: we test an alloy.",
        "## 2. Materials and Methods",
        "## 2.1. Alloy Preparation",
        "Arc melting under argon.",
    )
    chunks = chunk_paper("p", markdown)

    assert [(c.section, c.header) for c in chunks] == [
        ("(front)", f"[Paper: {TITLE} | Section: (front)]"),
        (TITLE, f"[Paper: {TITLE} | Section: {TITLE}]"),
        ("2.1. Alloy Preparation", f"[Paper: {TITLE} | Section: 2.1. Alloy Preparation]"),
    ]
    # The heading lines themselves are not repeated in the body: the header carries them.
    assert not any("##" in c.body for c in chunks)
    assert chunks[0].body == "entropy\n\nMDPI"


def test_a_paper_with_no_headings_gets_an_empty_title_and_the_front_section():
    chunks = chunk_paper("p", paper("Just some text.", "More text."))
    assert len(chunks) == 1
    assert chunks[0].section == "(front)"
    assert chunks[0].header == "[Paper:  | Section: (front)]"


def test_index_text_is_header_then_context_then_body():
    chunk = chunk_paper("p", paper(f"## {TITLE}", "Body text."))[0]
    assert chunk.context == ""
    assert chunk.index_text == f"{chunk.header}\nBody text."

    with_context = replace(chunk, context="This chunk is about tensile tests.")
    assert with_context.index_text == f"{chunk.header}\nThis chunk is about tensile tests.\nBody text."


# --- ids and the corpus ---


def test_chunk_ids_are_numbered_in_document_order_and_stable():
    markdown = paper(f"## {TITLE}", "One.", CAPTION, TABLE, "Between.", "## Next", "Two.")
    first = chunk_paper("doi_x", markdown)
    assert [c.chunk_id for c in first] == ["doi_x::0000", "doi_x::0001", "doi_x::0002", "doi_x::0003"]
    assert all(c.paper_id == "doi_x" for c in first)
    assert chunk_paper("doi_x", markdown) == first


def test_load_corpus_reads_gold_and_distractors_with_sorted_ids(tmp_path):
    gold = tmp_path / "papers" / "gold"
    distractors = tmp_path / "papers" / "distractors"
    gold.mkdir(parents=True)
    distractors.mkdir(parents=True)
    (gold / "doi_b.md").write_text(paper("## Gold B", "Text.", CAPTION, TABLE), encoding="utf-8")
    (gold / "doi_a.md").write_text(paper("## Gold A", "Text."), encoding="utf-8")
    (distractors / "PMC1.md").write_text(paper("## Distractor", "Text."), encoding="utf-8")

    chunks = load_corpus(tmp_path)

    ids = [c.chunk_id for c in chunks]
    assert ids == sorted(ids)
    assert ids == ["PMC1::0000", "doi_a::0000", "doi_b::0000", "doi_b::0001"]
    assert load_corpus(tmp_path) == chunks
    assert all(isinstance(c, Chunk) for c in chunks)


def test_section_chunking_of_the_fixture_paper_matches_the_saved_snapshot():
    # The snapshot was written by chunk_paper at commit eb806a0, before fixed windows existed. Section chunking must
    # not change: the paid runs, their scores and the embedding cache all depend on its chunk ids and bodies.
    # The fixture paper has front matter, a caption above, below and glued to a table, packing and an oversize
    # paragraph.
    markdown = (FIXTURES / "chunking_paper.md").read_text(encoding="utf-8")
    snapshot = json.loads((FIXTURES / "chunking_paper_sections.json").read_text(encoding="utf-8"))
    assert [asdict(chunk) for chunk in chunk_paper("fixture_paper", markdown)] == snapshot


# --- fixed windows (D16) ---


def numbered_words(first: int, count: int) -> list[str]:
    """Distinct words w<first> ... w<first + count - 1>, so a test can tell exactly where a window starts and ends."""
    return [f"w{n}" for n in range(first, first + count)]


def test_fixed_windows_hold_230_words_and_overlap_by_38():
    # 300 tokens / 1.3 tokens per word = 230 words, and 50 / 1.3 = 38 words. So each window starts 192 words after
    # the one before it. 1000 words give windows at 0, 192, 384, 576, 768 and 960; the last one is shorter.
    all_words = numbered_words(0, 1000)
    chunks = chunk_paper_fixed("p", paper(f"## {TITLE}", " ".join(all_words)))

    windows = [chunk.body.split() for chunk in chunks]
    assert windows == [all_words[start : start + 230] for start in (0, 192, 384, 576, 768, 960)]
    assert all(len(window) <= 230 for window in windows)
    assert all(before[-38:] == after[:38] for before, after in pairwise(windows))
    assert all(estimate_tokens(chunk.body) <= 300 and not chunk.oversize for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [f"p::{n:04d}" for n in range(6)]


def test_a_short_paper_is_one_window_and_an_empty_one_has_none():
    assert [c.body for c in chunk_paper_fixed("p", paper(f"## {TITLE}", "Only a few words."))] == ["Only a few words."]
    assert chunk_paper_fixed("p", "") == []


def test_the_window_sizes_can_be_changed():
    # 14 tokens are 10 words (10.8, rounded down) and 3 tokens are 2 words (2.3), so the windows start 8 words apart.
    all_words = numbered_words(0, 20)
    chunks = chunk_paper_fixed("p", " ".join(all_words), window_tokens=14, overlap_tokens=3)
    assert [c.body.split() for c in chunks] == [all_words[0:10], all_words[8:18], all_words[16:20]]


def test_the_header_names_the_section_where_the_window_starts():
    # Section A has 200 words and section B 300. The window at word 192 starts in A, though most of it is in B.
    markdown = paper(
        f"## {TITLE}",
        "## 2. Methods",
        " ".join(numbered_words(0, 200)),
        "## 3. Results",
        " ".join(numbered_words(200, 300)),
    )
    chunks = chunk_paper_fixed("p", markdown)

    assert [(c.body.split()[0], c.section) for c in chunks] == [
        ("w0", "2. Methods"),
        ("w192", "2. Methods"),
        ("w384", "3. Results"),
    ]
    assert chunks[1].header == f"[Paper: {TITLE} | Section: 2. Methods]"
    assert chunks[2].header == f"[Paper: {TITLE} | Section: 3. Results]"


def test_heading_lines_are_left_out_so_the_text_is_the_same_as_in_section_chunks():
    markdown = paper(f"## {TITLE}", "Intro text.", "## 2. Methods", "Arc melting.", CAPTION, TABLE)
    fixed = chunk_paper_fixed("p", markdown)
    sections = chunk_paper("p", markdown)

    assert not any("##" in chunk.body for chunk in fixed)
    assert " ".join(c.body for c in fixed).split() == " ".join(c.body for c in sections).split()


def test_a_window_keeps_the_line_breaks_so_a_table_stays_readable():
    chunks = chunk_paper_fixed("p", paper(f"## {TITLE}", "Text above.", CAPTION, TABLE))
    assert len(chunks) == 1
    assert chunks[0].body == "Text above.\n\n" + CAPTION + "\n\n" + TABLE


def test_a_window_is_a_table_when_it_holds_a_pipe_line_and_a_table_can_be_cut():
    # 300 words of text, then the table: window 0 is all text, window 1 holds the end of the text and the table.
    rows = "\n".join(f"| Al{n} | {100 + n} |" for n in range(40))  # 40 rows of 5 words
    markdown = paper(f"## {TITLE}", " ".join(numbered_words(0, 300)), "| Alloy | HV |\n| --- | --- |\n" + rows)
    chunks = chunk_paper_fixed("p", markdown)

    assert [c.kind for c in chunks] == ["text", "table", "table"]
    # The table's 40 rows do not fit in one window, so the cut falls inside the table.
    assert "| Al0 | 100 |" in chunks[1].body and "| Al39 | 139 |" not in chunks[1].body
    assert "| Al39 | 139 |" in chunks[2].body


def test_the_corpus_hash_changes_with_any_chunk_id_or_body():
    chunks = chunk_paper("doi_a", "## Results\n\nFirst text.\n\n## Discussion\n\nSecond text.")
    assert len(corpus_hash(chunks)) == 16
    assert corpus_hash(chunks) == corpus_hash(list(chunks))
    assert corpus_hash([chunks[0], replace(chunks[1], body="Third text.")]) != corpus_hash(chunks)
    assert corpus_hash([chunks[0], replace(chunks[1], chunk_id="doi_a::0009")]) != corpus_hash(chunks)
    # A context is not part of the corpus: a run with contexts and its scorer, which loads none, agree.
    assert corpus_hash([replace(chunks[0], context="About CoCrFeNi."), chunks[1]]) == corpus_hash(chunks)


def test_load_corpus_can_cut_fixed_windows(tmp_path):
    gold = tmp_path / "papers" / "gold"
    gold.mkdir(parents=True)
    (tmp_path / "papers" / "distractors").mkdir(parents=True)
    markdown = paper("## Gold A", " ".join(numbered_words(0, 500)))
    (gold / "doi_a.md").write_text(markdown, encoding="utf-8")

    assert load_corpus(tmp_path, strategy="fixed") == chunk_paper_fixed("doi_a", markdown)
    assert load_corpus(tmp_path) == load_corpus(tmp_path, strategy="section") == chunk_paper("doi_a", markdown)
    with pytest.raises(ValueError, match="section, fixed"):
        load_corpus(tmp_path, strategy="sentences")
