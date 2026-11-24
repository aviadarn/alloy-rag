import json
from dataclasses import asdict, replace
from pathlib import Path

from alloy_rag.chunking import Chunk, chunk_paper, estimate_tokens, load_corpus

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
