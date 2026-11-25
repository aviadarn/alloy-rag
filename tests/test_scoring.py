import pytest

from alloy_rag.chunking import Chunk
from alloy_rag.scoring import (
    WRITTEN_NUMBER,
    is_match,
    locate_gold_chunks,
    numbers_in,
    read_number,
    score_answer,
    summarize,
    summarize_by_source_type,
)

GOLD = "gold_p"
OTHER = "other_p"


def chunk(paper_id: str, n: int, section: str, body: str, kind: str = "text") -> Chunk:
    return Chunk(f"{paper_id}::{n:04d}", paper_id, section, kind, f"[Paper: T | Section: {section}]", body)


# A gold paper in document order, and a distractor that repeats some of its text.
GOLD_CHUNKS = [
    chunk(GOLD, 0, "3. Results", "Table 1. Composition.\n\n| Alloy | Al |\n| --- | --- |\n| A | 10 |", "table"),
    chunk(GOLD, 1, "3. Results", "Figure 2 shows the stress-strain curves. Table 2 lists the strengths."),
    chunk(GOLD, 2, "3.1. Microstructure", "The grains are equiaxed.\n\nFigure 3. SEM image of the annealed alloy."),
    chunk(GOLD, 3, "3.2. Mechanical Properties", "Table 2. Strength.\n\n| Alloy | UTS |\n| A | 840 |", "table"),
    chunk(GOLD, 4, "3.2. Mechanical Properties", "The alloy reaches the highest ultimate tensile strength at 25 °C."),
    chunk(GOLD, 5, "3.2.1. Hardness", "Figure 4 | Hardness of the alloy after annealing."),
    chunk(GOLD, 6, "3.3. Wear", "Fig. 5 Wear tracks of the coatings.\n\nFig. 6 (a) Wear rate."),
]
OTHER_CHUNKS = [
    chunk(OTHER, 0, "3.2. Mechanical Properties", "The alloy reaches the highest ultimate tensile strength at 25 °C."),
    chunk(OTHER, 1, "Results", "Table 2. Strength.\n\n| Alloy | UTS |\n| B | 500 |", "table"),
]
CHUNKS_BY_PAPER = {GOLD: GOLD_CHUNKS, OTHER: OTHER_CHUNKS}
CHUNKS_BY_ID = {c.chunk_id: c for c in GOLD_CHUNKS + OTHER_CHUNKS}


def locate(source_type: str, source: str) -> list[str]:
    return locate_gold_chunks({"paper_id": GOLD, "source_type": source_type, "source": source}, CHUNKS_BY_PAPER)


# --- locating the gold chunk ---


def test_a_quote_is_found_by_fuzzy_match_and_only_in_the_gold_paper():
    # The annotator's prefix, the case and the spacing differ from the paper.
    source = "3.2: the alloy reaches  the highest Ultimate Tensile Strength at 25 °C"
    assert locate("quote", source) == [f"{GOLD}::0004"]


def test_a_quote_that_is_mostly_the_annotators_own_words_is_not_found():
    assert locate("quote", "See the second figure: strength is roughly constant for all three alloys") == []


def test_a_table_source_finds_the_table_chunk_that_starts_with_its_caption():
    # Chunk 1 mentions "Table 2" in prose, and the distractor has its own Table 2: neither counts.
    assert locate("table", "Table 2") == [f"{GOLD}::0003"]
    assert locate("table", "Table 1. also: the lattice parameter") == [f"{GOLD}::0000"]


def test_a_table_whose_caption_sits_below_it_is_the_table_chunk_before_the_caption():
    paper = [
        chunk(GOLD, 0, "Results", "| Alloy | UTS |\n| --- | --- |\n| A | 840 |", "table"),
        chunk(GOLD, 1, "Results", "Table 3. Strength of the alloys.\n\nThe strength rises with Al."),
    ]
    question = {"paper_id": GOLD, "source_type": "table", "source": "Table 3"}
    assert locate_gold_chunks(question, {GOLD: paper}) == [f"{GOLD}::0000"]


def test_the_caption_below_rule_is_not_used_when_a_table_starts_with_the_caption():
    # Table 2 has its caption above it, and a later text chunk happens to start with "Table 2." as well.
    paper = [
        chunk(GOLD, 0, "Results", "Table 2. Strength.\n\n| Alloy | UTS |\n| A | 840 |", "table"),
        chunk(GOLD, 1, "Results", "| Alloy | Al |\n| A | 10 |", "table"),
        chunk(GOLD, 2, "Results", "Table 2. Strength, repeated in the text."),
    ]
    question = {"paper_id": GOLD, "source_type": "table", "source": "Table 2"}
    assert locate_gold_chunks(question, {GOLD: paper}) == [f"{GOLD}::0000"]


def test_the_caption_below_rule_never_takes_a_table_that_has_its_own_caption():
    # Table 1 has its caption above it. The caption of table 2 was not joined to its table, so it starts a text
    # chunk right after table 1. Table 1 is not table 2.
    paper = [
        chunk(GOLD, 0, "Results", "Table 1. Composition.\n\n| Alloy | Al |\n| A | 10 |", "table"),
        chunk(GOLD, 1, "Results", "Table 2. Strength of the alloys.\n\nThe strength rises with Al."),
    ]
    question = {"paper_id": GOLD, "source_type": "table", "source": "Table 2"}
    assert locate_gold_chunks(question, {GOLD: paper}) == []


def test_a_figure_source_finds_the_chunk_with_the_caption_line_not_a_mention():
    assert locate("figure", "Figure 3b caption") == [f"{GOLD}::0002"]
    # Chunk 1 starts with "Figure 2 shows", which is a mention, and no chunk holds the Figure 2 caption.
    assert locate("figure", "Figure 2a caption") == []


def test_nature_and_springer_figure_captions_are_found_too():
    assert locate("figure", "Figure 4 caption: hardness rises") == [f"{GOLD}::0005"]
    assert locate("figure", "Fig. 5 caption: wear tracks") == [f"{GOLD}::0006"]
    assert locate("figure", "Fig. 6 caption") == [f"{GOLD}::0006"]


def test_a_section_source_finds_every_chunk_of_that_section_and_its_subsections():
    expected = [f"{GOLD}::0003", f"{GOLD}::0004", f"{GOLD}::0005"]
    assert locate("section", "3.2. Mechanical Properties") == expected
    # Some sources leave out the dot after the number.
    assert locate("section", "3.2 Mechanical Properties") == expected


def test_a_section_source_without_a_number_must_equal_the_section_title():
    paper = [chunk(GOLD, 0, "Results", "Text."), chunk(GOLD, 1, "Discussion", "Text.")]
    question = {"paper_id": GOLD, "source_type": "section", "source": "Discussion"}
    assert locate_gold_chunks(question, {GOLD: paper}) == [f"{GOLD}::0001"]


def test_no_source_finds_nothing():
    assert locate("none", "") == []
    assert locate("", "") == []  # an unanswerable question


# --- the number tolerance (D10) ---


def test_an_exact_gold_value_allows_half_a_percent():
    assert is_match(410.0, 410.0, "EXACT")
    assert is_match(412.0, 410.0, "EXACT")  # 0.49 %, inside the 0.5 % tolerance
    assert not is_match(413.0, 410.0, "EXACT")  # 0.73 %
    assert not is_match(407.0, 410.0, "EXACT")  # 0.73 % below


def test_an_approximate_gold_value_allows_two_percent():
    assert is_match(405.0, 400.0, "APPROXIMATE")  # 1.25 %
    assert not is_match(405.0, 400.0, "EXACT")
    assert not is_match(409.0, 400.0, "APPROXIMATE")  # 2.25 %


def test_a_gold_value_of_zero_uses_an_absolute_tolerance():
    assert is_match(0.0, 0.0, "EXACT")
    assert is_match(1e-7, 0.0, "EXACT")
    assert not is_match(0.001, 0.0, "APPROXIMATE")


# --- scoring one answer ---


def question(**overrides) -> dict:
    record = {
        "qid": "q1",
        "split": "dev",
        "paper_id": GOLD,
        "answerable": True,
        "gold_value": 840.0,
        "gold_unit": "megapascal",
        "qualifier": "EXACT",
        "sibling_values": [{"value": 1006.0, "unit": "megapascal", "process_text": "", "conditions": "at 600 °C"}],
        "source": "Table 2",
        "source_type": "table",
        "figure_only": False,
    }
    return record | overrides


def answer(**overrides) -> dict:
    row = {
        "qid": "q1",
        "retrieved_chunk_ids": [f"{OTHER}::0000", f"{OTHER}::0001", f"{GOLD}::0003", f"{GOLD}::0004"],
        "value": 840.0,
        "unit": "MPa",
        "cited_chunk_ids": [f"{GOLD}::0003"],
        "not_found": False,
        "stop_reason": "end_turn",
        "error": None,
    }
    return row | overrides


def score(q: dict | None = None, a: dict | None = None, gold_ids: list[str] | None = None) -> dict:
    gold_ids = [f"{GOLD}::0003"] if gold_ids is None else gold_ids
    return score_answer(q or question(), a or answer(), CHUNKS_BY_ID, gold_ids)


def test_a_right_answer_with_a_good_citation():
    result = score()
    assert result["qid"] == "q1" and result["split"] == "dev" and result["answerable"] is True
    assert result["correct"] is True
    assert result["wrong_state"] is False
    assert result["citation_ok"] is True
    assert result["other_paper"] is False
    assert (result["abstained"], result["false_abstain"], result["refusal"], result["error"]) == (False,) * 4
    assert (result["unit_assumed"], result["unit_error"]) == (False, False)


def test_each_score_says_whether_its_question_is_figure_only():
    assert score()["figure_only"] is False
    figure = question(source="Figure 3b caption", source_type="figure", figure_only=True)
    assert score(q=figure, gold_ids=[f"{GOLD}::0002"])["figure_only"] is True


def test_hit_at_k_uses_the_rank_of_the_first_gold_chunk():
    result = score()  # the gold chunk is third
    assert result["gold_chunk_found"] is True
    assert (result["hit1"], result["hit5"], result["hit10"]) == (False, True, True)


def test_hit_at_k_is_null_when_the_gold_chunk_was_not_located():
    result = score(gold_ids=[])
    assert result["gold_chunk_found"] is False
    assert (result["hit1"], result["hit5"], result["hit10"]) == (None, None, None)


def test_hit_at_k_is_null_for_a_k_above_what_the_run_retrieved():
    result = score_answer(question(), answer(), CHUNKS_BY_ID, [f"{GOLD}::0003"], run_k=5)
    assert (result["hit1"], result["hit5"], result["hit10"]) == (False, True, None)


def test_hit_at_k_is_null_for_a_closed_book_run():
    result = score_answer(question(), answer(retrieved_chunk_ids=[]), CHUNKS_BY_ID, [f"{GOLD}::0003"], run_k=0)
    assert (result["hit1"], result["hit5"], result["hit10"]) == (None, None, None)
    assert result["gold_chunk_found"] is True


# --- value@k: does a top-k chunk from the gold paper write the gold value? ---


def test_value_at_k_counts_a_chunk_of_the_gold_paper_that_writes_the_gold_value():
    result = score()  # other_p, other_p, then gold_p::0003, which writes 840
    assert (result["value1"], result["value5"], result["value10"]) == (False, True, True)


def test_value_at_k_ignores_a_chunk_from_another_paper_even_when_it_writes_the_value():
    # other_p::0001 is second and writes 500, but it is not the gold paper.
    result = score(q=question(gold_value=500.0))
    assert (result["value1"], result["value5"], result["value10"]) == (False, False, False)


def test_value_at_k_does_not_need_a_located_gold_chunk():
    # It reads the numbers in the chunks, so it works the same for section chunks and fixed windows.
    result = score(gold_ids=[])
    assert result["hit10"] is None and result["value10"] is True


@pytest.mark.parametrize(
    "gold_value, qualifier, held",
    [
        (838.0, "EXACT", True),  # 840 is 0.24 % away, within the 0.5 % tolerance
        (830.0, "EXACT", False),  # 1.2 % away
        (830.0, "APPROXIMATE", True),  # within 2 %
        (-840.0, "EXACT", True),  # the sign is ignored, as papers write minus signs in several ways
    ],
)
def test_value_at_k_uses_the_d10_tolerance_and_ignores_the_sign(gold_value, qualifier, held):
    assert score(q=question(gold_value=gold_value, qualifier=qualifier))["value10"] is held


def value_held(body: str, gold: float) -> bool:
    """value@1 when the only retrieved chunk is a chunk of the gold paper with this body."""
    one = chunk(GOLD, 9, "Results", body)
    row = answer(retrieved_chunk_ids=[one.chunk_id])
    return score_answer(question(gold_value=gold), row, {one.chunk_id: one}, [])["value1"]


@pytest.mark.parametrize(
    "body, label",
    [
        ("The strength rises with Al [17].", 17.0),
        ("As shown before [3,4].", 3.0),
        ("As shown before [3,4].", 4.0),
        ("As shown before [3, 4].", 4.0),
        ("And in later work [5–7].", 5.0),
    ],
)
def test_value_at_k_does_not_count_a_citation_number(body, label):
    assert value_held(body, label) is False


@pytest.mark.parametrize(
    "body, label",
    [
        ("Figure 6 shows the grains.", 6.0),
        ("The grains (Fig. 7b) are equiaxed.", 7.0),
        ("Figs. 8 and 9 show the curves.", 8.0),
        ("Table 2. Strength of the alloys.", 2.0),
        ("TABLE 3: Hardness.", 3.0),
    ],
)
def test_value_at_k_does_not_count_the_number_of_a_figure_or_a_table(body, label):
    assert value_held(body, label) is False


def test_value_at_k_does_not_count_a_list_or_section_number_at_the_start_of_a_line():
    assert value_held("Results.\n6. The alloy was annealed.", 6.0) is False
    assert value_held("3.2. Mechanical properties.", 3.2) is False
    # A number at the start of a line that is not followed by ". " is a value.
    assert value_held("0.5 mm thick sheets were rolled.", 0.5) is True


def test_a_value_next_to_a_label_still_counts():
    body = "The yield strength reached 512 MPa [12] (Fig. 3), see Table 4.\n2. 840 MPa after annealing."
    assert value_held(body, 512.0) is True
    assert value_held(body, 840.0) is True
    assert [value_held(body, label) for label in (12.0, 3.0, 4.0, 2.0)] == [False] * 4


def test_the_citation_check_still_reads_every_number():
    # Only value@k skips labels. The citation check asks whether the answer's own number is written in the chunk.
    cited = chunk(GOLD, 9, "Results", "See Table 2.")
    row = answer(value=2.0, unit="MPa", cited_chunk_ids=[cited.chunk_id], retrieved_chunk_ids=[cited.chunk_id])
    assert score_answer(question(), row, {cited.chunk_id: cited}, [])["citation_ok"] is True


def test_value_at_k_is_null_for_unanswerable_and_figure_only_questions():
    unanswerable = question(answerable=False, gold_value=None, source="", source_type="")
    assert score(q=unanswerable, gold_ids=[])["value10"] is None
    figure = question(source="Figure 3b caption", source_type="figure", figure_only=True)
    assert score(q=figure, gold_ids=[f"{GOLD}::0002"])["value10"] is None


def test_value_at_k_is_null_above_the_run_k_and_for_a_closed_book_run():
    result = score_answer(question(), answer(), CHUNKS_BY_ID, [f"{GOLD}::0003"], run_k=5)
    assert (result["value1"], result["value5"], result["value10"]) == (False, True, None)
    closed = score_answer(question(), answer(retrieved_chunk_ids=[]), CHUNKS_BY_ID, [f"{GOLD}::0003"], run_k=0)
    assert (closed["value1"], closed["value5"], closed["value10"]) == (None, None, None)


def test_a_retrieval_only_row_gets_value_at_k():
    assert score(a={"qid": "q1", "retrieved_chunk_ids": [f"{GOLD}::0003"]})["value1"] is True


def test_the_summary_takes_value_at_k_over_the_rows_where_it_is_set():
    rows = [
        scored("a") | {"value1": False, "value5": True, "value10": True},
        scored("b") | {"value1": False, "value5": False, "value10": False},
        scored("u", answerable=False, found=False) | {"value1": None, "value5": None, "value10": None},
    ]
    summary = summarize(rows)["dev"]
    assert (summary["value@1"], summary["value@5"], summary["value@10"]) == (0.0, 0.5, 0.5)


def test_an_answer_in_another_unit_is_converted_before_it_is_compared():
    assert score(a=answer(value=0.84, unit="GPa"))["correct"] is True


def test_an_answer_with_no_unit_is_read_in_the_gold_unit_and_flagged():
    result = score(a=answer(unit=None))
    assert result["correct"] is True
    assert result["unit_assumed"] is True


def test_an_answer_whose_unit_cannot_be_converted_is_wrong_and_flagged():
    result = score(a=answer(unit="furlongs"))
    assert result["correct"] is False
    assert result["unit_error"] is True


def test_the_value_of_a_sibling_state_is_a_wrong_state_error():
    result = score(a=answer(value=1.006, unit="GPa"))
    assert result["correct"] is False
    assert result["wrong_state"] is True


def test_a_right_answer_is_never_a_wrong_state_even_when_a_sibling_has_the_same_value():
    same = [{"value": 840.0, "unit": "megapascal", "process_text": "", "conditions": "at 25 °C"}]
    result = score(q=question(sibling_values=same))
    assert (result["correct"], result["wrong_state"]) == (True, False)


def test_a_sibling_value_is_compared_in_the_gold_unit_even_without_an_answer_unit():
    # The answer has no unit, so it is read in the gold unit (MPa). The sibling is stored in GPa.
    in_gpa = [{"value": 1.006, "unit": "gigapascal", "process_text": "", "conditions": "at 600 °C"}]
    result = score(q=question(sibling_values=in_gpa), a=answer(value=1006.0, unit=None))
    assert (result["correct"], result["wrong_state"], result["unit_assumed"]) == (False, True, True)


def test_a_wrong_value_that_is_no_sibling_is_not_a_wrong_state():
    result = score(a=answer(value=777.0))
    assert (result["correct"], result["wrong_state"]) == (False, False)


def cites(body: str, value: float) -> bool:
    """The citation check for an answer that cites one chunk with this body."""
    cited = Chunk("x::0000", "x", "S", "text", "[Paper: T | Section: S]", body)
    return score_answer(question(), answer(value=value, cited_chunk_ids=["x::0000"]), {"x::0000": cited}, [])[
        "citation_ok"
    ]


def test_the_citation_check_finds_the_number_as_the_chunk_writes_it():
    assert cites("| A | 840 |", 840.0)
    assert cites("| A | 0.40 |", 0.4)  # a trailing zero
    assert cites("sUTS of 1,311 MPa at 77 K", 1311.0)  # a thousands comma
    assert cites("a potential of −0.25 V", -0.25)  # a unicode minus sign
    assert not cites("| A | 412 |", 41.0)  # 41 is not a number in "412"
    assert not cites("| A | 0.412 |", 412.0)


@pytest.mark.parametrize("written", ["2.26 × 10-5", "2.26 × 10−5", "2.26×10^-5", "2.26E-5", "2.26e-5"])
def test_the_citation_check_reads_scientific_notation(written):
    assert cites(f"| icorr (A·cm-2) | {written} |", 2.26e-5)


def test_the_citation_check_reads_no_part_of_a_number_or_a_formula_on_its_own():
    # "1,311" is one number, so neither 1 nor 311 is in it.
    assert not cites("sUTS of 1,311 MPa", 311.0)
    assert not cites("sUTS of 1,311 MPa", 1.0)
    # A number straight after a letter belongs to a formula or a name.
    assert not cites("the Al0.5CoCrFeNi alloy", 0.5)
    assert not cites("Al10Co25Cr8Fe15Ni36Ti6", 25.0)
    assert not cites("tested with HV0.2", 0.2)
    # Scientific notation is one number too, so its mantissa and power are not read alone.
    assert not cites("icorr of 2.26 × 10-5 A/cm2", 2.26)


def test_numbers_in_reads_every_number_of_a_text_and_read_number_reads_one():
    # numbers_in is public because inspect.py marks the same numbers, and read_number because errors.py needs where
    # each number is. Label numbers such as [17] are read here; value@k takes them out before it calls numbers_in.
    assert numbers_in("1,311 MPa, 0.40, 2.26 × 10-5 and [17]") == {1311.0, 0.4, 2.26e-5, 17.0}
    assert numbers_in("the Al0.5CoCrFeNi alloy") == set()
    assert [read_number(match) for match in WRITTEN_NUMBER.finditer("2.26×10^-5 and 1,311")] == [2.26e-5, 1311.0]


def test_the_citation_check_fails_without_a_matching_citation_and_is_null_without_a_value():
    assert score(a=answer(cited_chunk_ids=[f"{GOLD}::0004"]))["citation_ok"] is False
    assert score(a=answer(cited_chunk_ids=[]))["citation_ok"] is False
    assert score(a=answer(value=None, unit=None, cited_chunk_ids=[], not_found=True))["citation_ok"] is None


def test_an_answer_that_cites_only_another_paper_is_flagged_other_paper():
    assert score(a=answer(cited_chunk_ids=[f"{OTHER}::0001"]))["other_paper"] is True
    assert score(a=answer(cited_chunk_ids=[f"{OTHER}::0001", f"{GOLD}::0003"]))["other_paper"] is False
    assert score(a=answer(cited_chunk_ids=[]))["other_paper"] is False


def test_a_wrong_answer_from_another_paper_is_counted_apart_and_is_still_wrong():
    # The distractor's table gives 500 MPa. Accuracy is still measured against the gold paper.
    from_other = score(a=answer(value=500.0, cited_chunk_ids=[f"{OTHER}::0001"]))
    assert (from_other["correct"], from_other["other_paper"], from_other["wrong_other_paper"]) == (False, True, True)
    # A right value that cites only another paper is right, so it is not a wrong other-paper answer.
    right = score(a=answer(cited_chunk_ids=[f"{OTHER}::0001"]))
    assert (right["correct"], right["other_paper"], right["wrong_other_paper"]) == (True, True, False)
    # A wrong value from the gold paper is wrong, but not from another paper.
    assert score(a=answer(value=777.0))["wrong_other_paper"] is False


def test_other_paper_is_null_when_the_answer_gave_no_value():
    result = score(a=answer(value=None, unit=None, cited_chunk_ids=[], not_found=True))
    assert (result["other_paper"], result["wrong_other_paper"]) == (None, None)


def test_saying_not_found_to_an_answerable_question_is_a_false_abstain():
    result = score(a=answer(value=None, unit=None, cited_chunk_ids=[], not_found=True))
    assert (result["correct"], result["abstained"], result["false_abstain"]) == (False, True, True)
    assert result["wrong_state"] is False


def test_a_right_value_with_not_found_set_is_an_abstention_and_not_correct():
    result = score(a=answer(not_found=True))  # the value is 840 MPa, the gold value
    assert (result["correct"], result["abstained"], result["false_abstain"]) == (False, True, True)


def test_saying_not_found_to_an_unanswerable_question_is_correct():
    unanswerable = question(answerable=False, gold_value=None, qualifier="", source="", source_type="")
    result = score(q=unanswerable, a=answer(value=None, unit=None, cited_chunk_ids=[], not_found=True), gold_ids=[])
    assert (result["correct"], result["abstained"], result["false_abstain"]) == (True, True, False)
    # Giving a value instead is wrong.
    assert score(q=unanswerable, gold_ids=[])["correct"] is False


def test_a_refusal_is_counted_and_scored_as_wrong():
    refused = answer(value=None, unit=None, cited_chunk_ids=[], not_found=None, stop_reason="refusal")
    result = score(a=refused)
    assert (result["refusal"], result["correct"], result["abstained"], result["error"]) == (True, False, False, False)


def test_an_answer_step_error_is_counted_and_scored_as_wrong():
    failed = answer(value=None, unit=None, cited_chunk_ids=[], not_found=None, stop_reason=None, error="Boom")
    result = score(a=failed)
    assert (result["error"], result["correct"], result["refusal"]) == (True, False, False)


def test_a_retrieval_only_row_gets_only_the_retrieval_scores():
    retrieval_only = {"qid": "q1", "retrieved_chunk_ids": [f"{GOLD}::0003"]}
    result = score(a=retrieval_only)
    assert result["hit1"] is True
    assert "correct" not in result and "citation_ok" not in result


# --- the summary ---


def scored(qid: str, split: str = "dev", answerable: bool = True, found: bool = True, hit: bool = True, **answer):
    hits = {"hit1": hit, "hit5": hit, "hit10": hit} if found else {"hit1": None, "hit5": None, "hit10": None}
    row = {"qid": qid, "split": split, "source_type": "table", "answerable": answerable, "gold_chunk_found": found}
    return row | hits | answer


def test_the_summary_takes_hit_at_k_over_located_questions_only():
    rows = [scored("a", hit=True), scored("b", hit=False), scored("c", found=False)]
    summary = summarize(rows)["dev"]
    assert summary["hit@1"] == 0.5 and summary["hit@10"] == 0.5
    assert summary["gold_chunk_found_rate"] == pytest.approx(2 / 3)
    assert summary["n"] == 3 and summary["n_answerable"] == 3 and summary["n_unanswerable"] == 0


def test_the_summary_of_a_retrieval_only_run_has_no_answer_metrics():
    summary = summarize([scored("a"), scored("b", hit=False)])["dev"]
    assert summary["accuracy"] is None and summary["citation_ok_rate"] is None and summary["refusals"] is None


def answered(qid: str, answerable: bool = True, split: str = "dev", **fields) -> dict:
    defaults = {
        "correct": False,
        "wrong_state": False,
        "citation_ok": None,
        "other_paper": None,
        "wrong_other_paper": None,
        "abstained": False,
        "false_abstain": False,
        "refusal": False,
        "error": False,
        "unit_assumed": False,
        "unit_error": False,
    }
    return scored(qid, split=split, answerable=answerable, found=answerable) | defaults | fields


def test_the_summary_splits_answer_metrics_by_answerable_and_by_split():
    with_value = {"citation_ok": True, "other_paper": False, "wrong_other_paper": False}
    rows = [
        answered("a", **with_value, correct=True),
        answered("b", **with_value | {"other_paper": True, "wrong_other_paper": True}, wrong_state=True),
        answered("c", abstained=True, false_abstain=True),
        answered("d", refusal=True),
        answered("u1", answerable=False, correct=True, abstained=True),
        answered("u2", answerable=False, error=True),
        answered("u3", answerable=False, **with_value | {"other_paper": True}),
        answered("t", split="test", correct=True),
    ]
    summary = summarize(rows)
    dev = summary["dev"]
    assert (dev["n"], dev["n_answerable"], dev["n_unanswerable"]) == (7, 4, 3)
    assert dev["accuracy"] == 0.25
    assert dev["wrong_state_rate"] == 0.25
    assert dev["false_abstain_rate"] == 0.25
    assert dev["abstention_accuracy"] == pytest.approx(1 / 3)
    assert dev["citation_ok_rate"] == 1.0  # over the three answers that gave a value
    # Other paper: over the answerable questions that got a value (a and b), so u3 does not count.
    assert dev["other_paper_rate"] == 0.5
    assert dev["wrong_other_paper_rate"] == 0.5
    assert (dev["refusals"], dev["errors"]) == (1, 1)
    assert summary["test"]["accuracy"] == 1.0


def test_the_source_type_summary_groups_each_split_by_source_type():
    rows = [
        scored("a") | {"source_type": "table"},
        scored("b", hit=False) | {"source_type": "quote"},
        scored("c", hit=False) | {"source_type": "quote"},
        scored("u", answerable=False, found=False) | {"source_type": ""},
    ]
    groups = summarize_by_source_type(rows)["dev"]
    assert list(groups) == ["quote", "table", "unanswerable"]
    assert (groups["quote"]["n"], groups["quote"]["hit@1"]) == (2, 0.0)
    assert groups["table"]["hit@1"] == 1.0
    assert groups["unanswerable"]["n_unanswerable"] == 1
