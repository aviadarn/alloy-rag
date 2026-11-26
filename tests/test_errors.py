import json
import random
import re
from pathlib import Path

import pytest

from alloy_rag import errors, scoring
from alloy_rag.chunking import Chunk, chunk_paper, chunk_paper_fixed
from alloy_rag.errors import (
    RULES,
    RunContext,
    classify,
    excerpt,
    excerpt_line,
    explain,
    main,
    pick_examples,
    read_number,
)
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import main as score_main
from alloy_rag.scoring import WRITTEN_NUMBER, score_answer
from alloy_rag.splits import SILVER_NOTE

GOLD_A = """## Annealing of CoCrFeNiMo0.2

CoCrFeNiMo0.2 was annealed at 700 °C for 72 h. After annealing, the yield strength was 512 MPa.

Table 1. Vickers hardness of the alloy.

| State | Hardness (HV) |
| --- | --- |
| as cast | 300 |
| annealed | 350 |
"""
DISTRACTOR = """## Wear of CoCrFeNi coatings

The laser-clad CoCrFeNi coating reached 160 HV.
"""
# The section chunk ids of these papers.
GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT = "gold_a::0000", "gold_a::0001", "dist_x::0000"


def long_table_paper() -> str:
    """A paper whose table is cut by the fixed windows (230 words, a new window every 192 words).

    The 180 filler words are words 0 to 179, and the caption "Table 1. ..." is words 180 to 186. The table rows
    start at word 197, and each row has 5 words ("| A20 | 300 |"). Row i writes 100 + 10 * i. So window 0 (words 0
    to 229) holds the caption and rows 1 to 6, and window 1 (words 192 to 421) holds rows 1 to 45 but not the
    caption. Row 20 (300 HV) is only in window 1.
    """
    rows = "\n".join(f"| A{i:02d} | {100 + 10 * i} |" for i in range(1, 41))
    filler = " ".join(["alloys"] * 180)
    return f"## Hardness of CoCrFeNi alloys\n\n{filler}\n\nTable 1. Vickers hardness of the alloys.\n\n" + (
        f"| Alloy | HV |\n| --- | --- |\n{rows}\n"
    )


# Table 2 writes the diffusion coefficient as "2.26 × 10-5", in cm2/s.
GOLD_D = """## Diffusion in CoCrFeNi

The diffusion of Ni in CoCrFeNi was measured at 1100 °C.

Table 2. Diffusion coefficient of Ni in CoCrFeNi.

| Element | D (cm2/s) |
| --- | --- |
| Ni | 2.26 × 10-5 |
"""
DIFFUSION_TEXT, DIFFUSION_TABLE = "gold_d::0000", "gold_d::0001"

PAPERS = {"gold_a": GOLD_A, "dist_x": DISTRACTOR, "gold_f": long_table_paper(), "gold_d": GOLD_D}

HARDNESS = {
    "qid": "q1",
    "paper_id": "gold_a",
    "question": "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 350.0,
    "gold_unit": "HV",
    "qualifier": "EXACT",
    "sibling_values": [{"value": 300.0, "unit": "HV", "process_text": "casting", "conditions": ""}],
    "process_text": "annealing at 700 °C for 72 h",
    "conditions": "",
    "source": "Table 1",
    "source_type": "table",
    "answerable": True,
    "split": "dev",
    "figure_only": False,
}
YIELD = HARDNESS | {
    "qid": "q2",
    "question": "What is the yield strength of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 512.0,
    "gold_unit": "megapascal",
    "sibling_values": [],
    "source": "After annealing, the yield strength was 512 MPa.",
    "source_type": "quote",
}
SWAPPED = HARDNESS | {
    "qid": "q3",
    "question": "What is the elongation of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": None,
    "gold_unit": "percent",
    "qualifier": "",
    "sibling_values": [],
    "source": "",
    "source_type": "",
    "answerable": False,
}
FROM_A_PLOT = HARDNESS | {
    "qid": "q4",
    "question": "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 800 °C for 72 h?",
    "gold_value": 340.0,
    "sibling_values": [],
    "source": "Figure 1 caption",
    "source_type": "figure",
    "figure_only": True,
}
# An answerable question whose source points nowhere, so the scorer cannot locate a gold chunk.
NO_SOURCE = YIELD | {
    "qid": "q5",
    "question": "What is the ultimate tensile strength of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
    "gold_value": 640.0,
    "source": "",
    "source_type": "none",
}
# The located gold chunk is the table, which does not write 72. The text chunk does ("for 72 h"), but there 72 is a
# time, not a hardness: a number that only looks like the gold value.
HOURS = HARDNESS | {"qid": "q6", "gold_value": 72.0, "sibling_values": []}
# The yield strength with no source pointer: the scorer locates no gold chunk, though the text chunk writes 512.
UNLOCATED_YIELD = YIELD | {"source": "", "source_type": "none"}
# The gold value is the coefficient of Table 2 in m2/s: 2.26e-9. The value check compares numbers without converting
# units, so it does not find the gold value in the table, though the table is the located gold chunk.
DIFFUSION = HARDNESS | {
    "qid": "q8",
    "paper_id": "gold_d",
    "question": "What is the diffusion coefficient of Ni in CoCrFeNi at 1100 °C?",
    "gold_value": 2.26e-9,
    "gold_unit": "m**2/s",
    "sibling_values": [],
    "source": "Table 2",
}
# The table that fixed windows cut: row 20 holds the gold value 300 HV.
CUT = HARDNESS | {
    "qid": "q7",
    "paper_id": "gold_f",
    "question": "What is the Vickers hardness of alloy A20?",
    "gold_value": 300.0,
    "sibling_values": [],
}


def answer(qid: str, retrieved: list[str], value=None, unit=None, cited=(), not_found=False, **extra) -> dict:
    return {
        "qid": qid,
        "retrieved_chunk_ids": retrieved,
        "value": value,
        "unit": unit,
        "cited_chunk_ids": list(cited),
        "not_found": not_found,
        "stop_reason": "end_turn",
        "error": None,
    } | extra


def scored(
    question: dict, answer_row: dict, chunking: str = "section", retriever: str = "bm25"
) -> tuple[dict, RunContext]:
    """The score row of one answer, scored exactly as score.py scores it, and the context of its run."""
    chunker = chunk_paper if chunking == "section" else chunk_paper_fixed
    chunks = [chunk for paper_id, markdown in PAPERS.items() for chunk in chunker(paper_id, markdown)]
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    gold_chunk_ids = locate_gold_chunks(question, chunks_by_paper(chunks))
    run_k = 0 if retriever in ("none", "oracle", "whole_paper") else 10
    score_row = score_answer(question, answer_row, chunks_by_id, gold_chunk_ids, run_k)
    config = {"args": {"retriever": retriever, "chunking": chunking, "k": 0 if retriever == "none" else 10}}
    return score_row, RunContext(config, chunks_by_id)


def explain_one(
    question: dict, answer_row: dict, chunking: str = "section", retriever: str = "bm25"
) -> tuple[str, str | None]:
    """The type of one answer and its "why"."""
    score_row, ctx = scored(question, answer_row, chunking, retriever)
    kind = classify(question, answer_row, score_row, ctx)
    return kind, explain(kind, question, answer_row, score_row, ctx)


def excerpt_of(question: dict, answer_row: dict, retriever: str = "bm25") -> str:
    """The "- Excerpt" line that errors.md prints for one answer."""
    score_row, ctx = scored(question, answer_row, retriever=retriever)
    return excerpt_line(question, answer_row, score_row, ctx)


def classify_one(question: dict, answer_row: dict, chunking: str = "section", retriever: str = "bm25") -> str:
    return explain_one(question, answer_row, chunking, retriever)[0]


# --- The rules, one fixture each, and their order ---


def test_the_rules_are_one_ordered_list_in_the_order_of_the_brief():
    assert [rule.name for rule in RULES] == [
        "no_answer",
        "made_up_answer",
        "gave_up_answer_retrieved",
        "gave_up_answer_not_retrieved",
        "wrong_state",
        "unit_problem",
        "other_paper",
        "near_miss",
        "table_cut",
        "read_wrong",
        "search_missed_located",
        "search_missed_unlocated",
        "other",
    ]
    assert all(rule.description for rule in RULES)


def test_a_refusal_or_an_error_is_no_answer():
    refused = answer("q1", [GOLD_TABLE], stop_reason="refusal")
    failed = answer("q1", [GOLD_TABLE], error="APIStatusError: overloaded")
    assert classify_one(HARDNESS, refused) == "no_answer"
    assert classify_one(HARDNESS, failed) == "no_answer"


def test_no_answer_comes_before_made_up_answer():
    # An unanswerable question with a value and an error: the error wins, because no_answer is first.
    row = answer("q3", [GOLD_TEXT], 20.0, "%", [GOLD_TEXT], error="timeout")
    assert classify_one(SWAPPED, row) == "no_answer"


def test_a_value_for_an_unanswerable_question_is_made_up():
    assert classify_one(SWAPPED, answer("q3", [GOLD_TEXT], 20.0, "%", [GOLD_TEXT])) == "made_up_answer"


def test_giving_up_is_split_by_whether_the_gold_value_was_retrieved():
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], not_found=True)) == "gave_up_answer_retrieved"
    assert classify_one(HARDNESS, answer("q1", [DISTRACTOR_TEXT], not_found=True)) == "gave_up_answer_not_retrieved"


def test_giving_up_with_a_value_is_still_giving_up():
    # not_found makes it an abstention, even with a value, as in the scorer.
    row = answer("q1", [GOLD_TABLE], 300.0, "HV", [GOLD_TABLE], not_found=True)
    assert classify_one(HARDNESS, row) == "gave_up_answer_retrieved"


def test_a_sibling_value_is_wrong_state():
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], 300.0, "HV", [GOLD_TABLE])) == "wrong_state"


def test_wrong_state_comes_before_other_paper():
    # 300 HV is the as-cast sibling, and the only cited chunk is from another paper: both flags are set.
    row = answer("q1", [DISTRACTOR_TEXT, GOLD_TABLE], 300.0, "HV", [DISTRACTOR_TEXT])
    assert classify_one(HARDNESS, row) == "wrong_state"


def test_a_unit_that_cannot_be_converted_is_a_unit_problem():
    row = answer("q1", [DISTRACTOR_TEXT, GOLD_TABLE], 350.0, "mm", [DISTRACTOR_TEXT])
    assert classify_one(HARDNESS, row) == "unit_problem"  # before other_paper


def test_a_wrong_answer_from_another_paper_is_other_paper():
    row = answer("q1", [DISTRACTOR_TEXT, GOLD_TABLE], 160.0, "HV", [DISTRACTOR_TEXT])
    assert classify_one(HARDNESS, row) == "other_paper"  # before read_wrong, though the table was retrieved


def test_an_answer_within_5_percent_but_outside_the_tolerance_is_a_near_miss():
    # 360 is 2.9 % above 350: outside the 0.5 % tolerance (D10), inside 5 %. The table was retrieved, so this also
    # matches read_wrong, which comes later.
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], 360.0, "HV", [GOLD_TABLE])) == "near_miss"
    # The conversion counts: 0.36 GPa is 36.7 HV, far from 350 HV.
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], 0.36, "GPa", [GOLD_TABLE])) == "read_wrong"


def test_a_fixed_window_that_holds_the_value_but_not_the_caption_is_table_cut():
    window_with_caption, window_with_value = "gold_f::0000", "gold_f::0001"
    row = answer("q7", [window_with_value], 250.0, "HV", [window_with_value])
    assert classify_one(CUT, row, chunking="fixed") == "table_cut"
    # The caption window was retrieved too, but it does not hold the value, so the value is still cut from it.
    both = answer("q7", [window_with_caption, window_with_value], 250.0, "HV", [window_with_value])
    assert classify_one(CUT, both, chunking="fixed") == "table_cut"


def test_table_cut_needs_fixed_windows_a_table_and_a_value_window_without_the_caption():
    # Section chunks keep the caption with the table, so the same answer is read_wrong.
    assert classify_one(CUT, answer("q7", ["gold_f::0001"], 250.0, "HV")) == "read_wrong"
    # Row 3 (130 HV) is in the window that holds the caption.
    row_3 = CUT | {"gold_value": 130.0}
    assert classify_one(row_3, answer("q7", ["gold_f::0000"], 250.0, "HV"), chunking="fixed") == "read_wrong"
    # A quote question is never table_cut.
    as_quote = CUT | {"source_type": "quote", "source": "| A20 | 300 |"}
    assert classify_one(as_quote, answer("q7", ["gold_f::0001"], 250.0, "HV"), chunking="fixed") == "read_wrong"


def test_a_wrong_answer_with_the_gold_value_retrieved_is_read_wrong():
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], 200.0, "HV", [GOLD_TABLE])) == "read_wrong"
    # An answer with no value, not marked "not found", is wrong too.
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE])) == "read_wrong"


def test_search_missed_is_split_by_whether_the_scorer_located_a_gold_chunk():
    row = answer("q1", [DISTRACTOR_TEXT], 200.0, "HV", [GOLD_TEXT])
    assert classify_one(HARDNESS, row) == "search_missed_located"
    unlocated = answer("q5", [GOLD_TEXT], 700.0, "MPa", [GOLD_TEXT])
    assert classify_one(NO_SOURCE, unlocated) == "search_missed_unlocated"


def test_anything_left_is_other():
    # An unanswerable question, not marked "not found", but with no value either.
    assert classify_one(SWAPPED, answer("q3", [GOLD_TEXT])) == "other"


def test_successes_are_not_failures():
    assert classify_one(HARDNESS, answer("q1", [GOLD_TABLE], 350.0, "HV", [GOLD_TABLE])) == "correct"
    assert classify_one(SWAPPED, answer("q3", [GOLD_TEXT], not_found=True)) == "correct_abstention"


def test_a_closed_book_run_never_has_the_value_in_its_chunks():
    closed = answer("q1", [], not_found=True)
    assert classify_one(HARDNESS, closed, retriever="none") == "gave_up_answer_not_retrieved"
    wrong = answer("q5", [], 700.0, "MPa")
    assert classify_one(NO_SOURCE, wrong, retriever="none") == "search_missed_unlocated"
    # The brief: a wrong closed-book answer that no earlier rule explains is search_missed_unlocated, even when the
    # scorer can locate a gold chunk in the corpus (here the table). A closed-book run retrieved nothing to locate.
    assert classify_one(HARDNESS, answer("q1", [], 200.0, "HV"), retriever="none") == "search_missed_unlocated"
    # The earlier rules still come first.
    assert classify_one(HARDNESS, answer("q1", [], 300.0, "HV"), retriever="none") == "wrong_state"


def test_a_number_in_a_chunk_that_is_not_the_located_gold_chunk_does_not_count_as_retrieved():
    # Regression (review of 9be54a2): all 11 gave_up_answer_retrieved rows on dev were of this kind. The located
    # gold chunk (the table) was not retrieved, and another chunk of the same paper wrote the same number.
    kind, why = explain_one(HOURS, answer("q6", [GOLD_TEXT], not_found=True))
    assert kind == "gave_up_answer_not_retrieved"
    assert f"retrieved chunk {GOLD_TEXT} (rank 1) writes the same number, but it is not a located gold chunk" in why
    # The same holds for a wrong value: not read_wrong, but a search miss.
    assert classify_one(HOURS, answer("q6", [GOLD_TEXT], 1.0, "HV", [GOLD_TEXT])) == "search_missed_located"
    # When the located gold chunk is retrieved and writes the value, it counts, and the why adds nothing.
    kind, why = explain_one(HARDNESS, answer("q1", [GOLD_TABLE], not_found=True))
    assert kind == "gave_up_answer_retrieved"
    assert why == f'the gold value 350 is in retrieved chunk {GOLD_TABLE} (rank 1), but the model answered "not found"'


def test_a_retrieved_gold_chunk_holds_the_gold_value_even_when_the_value_check_misses_it():
    # Regression (re-review of 10223bf). The located gold chunk was retrieved, so the search did not miss. The model
    # read "2.26 × 10-5" as 2.26 and dropped the power of ten: that is a reading failure.
    kind, why = explain_one(DIFFUSION, answer("q8", [DIFFUSION_TABLE], 2.26, "cm2/s", [DIFFUSION_TABLE]))
    assert kind == "read_wrong"
    assert why == (
        f"the gold value 2.26e-09 is in retrieved chunk {DIFFUSION_TABLE} (rank 1), but the model answered 2.26 cm2/s; "
        "this located gold chunk does not write 2.26e-09 as a number, so it may give the value in another unit or form"
    )
    # Rule 3 reads the same check: "not found" with the gold chunk retrieved is giving up on a retrieved value.
    assert classify_one(DIFFUSION, answer("q8", [DIFFUSION_TABLE], not_found=True)) == "gave_up_answer_retrieved"
    # Without the gold chunk, it is still a search miss.
    missed = answer("q8", [DIFFUSION_TEXT], 2.26, "cm2/s", [DIFFUSION_TEXT])
    assert classify_one(DIFFUSION, missed) == "search_missed_located"


def test_with_no_located_gold_chunk_any_retrieved_chunk_of_the_gold_paper_counts():
    kind, why = explain_one(UNLOCATED_YIELD, answer("q2", [DISTRACTOR_TEXT, GOLD_TEXT], not_found=True))
    assert kind == "gave_up_answer_retrieved"
    assert why.endswith("no gold chunk was located, so this is any chunk of the gold paper that writes the number")
    assert classify_one(UNLOCATED_YIELD, answer("q2", [GOLD_TEXT], 400.0, "MPa", [GOLD_TEXT])) == "read_wrong"


def test_the_why_of_wrong_state_names_the_state_that_differs():
    kind, why = explain_one(HARDNESS, answer("q1", [GOLD_TABLE], 300.0, "HV", [GOLD_TABLE]))
    assert kind == "wrong_state"
    assert why == 'the "casting" sibling value 300 was answered instead of the "annealing at 700 °C for 72 h" one'
    hot = HARDNESS | {
        "process_text": "casting",
        "conditions": "tested at 700 °C",
        "sibling_values": [{"value": 300.0, "unit": "HV", "process_text": "casting", "conditions": "tested at 800 °C"}],
    }
    assert explain_one(hot, answer("q1", [GOLD_TABLE], 300.0, "HV"))[1] == (
        'the "tested at 800 °C" sibling value 300 was answered instead of the "tested at 700 °C" one'
    )


def test_an_oracle_run_reads_its_oracle_chunks_as_the_retrieved_ones():
    # The scorer leaves value@k null for the oracle (it ranks nothing), but the error rules still read the chunks.
    row = answer("q1", [GOLD_TABLE], 200.0, "HV", [GOLD_TABLE])
    assert classify_one(HARDNESS, row, retriever="oracle") == "read_wrong"


# --- Examples and excerpts ---


def test_examples_are_sorted_by_qid_then_evenly_spaced():
    rows = [{"qid": f"q{i:02d}"} for i in range(10)]
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert [row["qid"] for row in pick_examples(shuffled, 3)] == ["q00", "q04", "q09"]
    assert pick_examples(shuffled, 3) == pick_examples(list(reversed(rows)), 3)
    assert [row["qid"] for row in pick_examples(rows[:2], 3)] == ["q00", "q01"]
    assert pick_examples(rows, 0) == []
    assert [row["qid"] for row in pick_examples(rows, 1)] == ["q00"]


def test_an_excerpt_is_at_most_25_words_around_the_gold_value():
    words = [f"word{i}" for i in range(100)]
    words[60] = "512"
    text = " ".join(words)
    short = excerpt(text, YIELD)
    assert len(short.split()) <= 25
    assert "512" in short and short.startswith("…") and short.endswith("…")


def test_an_excerpt_from_a_table_keeps_to_the_row_of_the_gold_value():
    table = chunk_paper("gold_a", GOLD_A)[1].body
    assert excerpt(table, HARDNESS) == "…| annealed | 350 |"


def test_an_excerpt_centres_on_the_exact_gold_value_before_a_value_within_the_tolerance():
    # 561 is within 0.5 % of 560, so value@k counts it, but the exact 560 is the one to show.
    table = "| 600 °C | 561 |\n| 700 °C | 560 |"
    assert excerpt(table, HARDNESS | {"gold_value": 560.0}) == "…| 700 °C | 560 |"
    # With no exact match, the first number within the tolerance is shown.
    assert excerpt(table, HARDNESS | {"gold_value": 561.5}) == "| 600 °C | 561 |…"


def test_read_number_reads_each_number_exactly_as_the_scorer_does():
    # The citation check of score_answer is true only when the answered value equals a number it reads in the cited
    # chunk, so each number read_number gives must pass it, down to the last bit of the float.
    texts = {
        "1,311": [1311.0],
        "2.26 × 10-5": [2.26e-5],
        "2.26 × 10−5": [2.26e-5],
        "2.26×10^-5": [2.26e-5],
        "2.26E-5": [2.26e-5],
        "0.40 and 840 ± 27": [0.4, 840.0, 27.0],
    }
    for text, expected in texts.items():
        chunk = Chunk("p::0000", "p", "s", "text", "", text)
        numbers = [read_number(match) for match in WRITTEN_NUMBER.finditer(text)]
        assert numbers == expected
        for number in numbers:
            row = score_answer(HARDNESS, answer("q1", [], number, "HV", ["p::0000"]), {"p::0000": chunk}, [])
            assert row["citation_ok"] is True, (text, number)


def test_errors_reads_numbers_with_the_scorers_own_reader():
    # errors.py had its own copy of the number reader, because scoring's was private. Now there is one.
    assert errors.read_number is scoring.read_number


def test_an_answer_with_a_value_is_excerpted_from_its_first_cited_chunk():
    # The answer 300 is written in the cited table, so the excerpt centres on the answer.
    line = excerpt_of(HARDNESS, answer("q1", [GOLD_TEXT, GOLD_TABLE], 300.0, "HV", [GOLD_TABLE, GOLD_TEXT]))
    assert (
        line
        == f'- Excerpt from {GOLD_TABLE} (first cited chunk, rank 2, around the answer value): "…| as cast | 300 |…"'
    )
    # The answer 200 is not written there, so the excerpt centres on the gold value.
    line = excerpt_of(HARDNESS, answer("q1", [GOLD_TABLE], 200.0, "HV", [GOLD_TABLE]))
    assert (
        line == f'- Excerpt from {GOLD_TABLE} (first cited chunk, rank 1, around the gold value): "…| annealed | 350 |"'
    )
    # A cited chunk of another paper is shown too: it is where the wrong answer came from.
    line = excerpt_of(HARDNESS, answer("q1", [DISTRACTOR_TEXT], 160.0, "HV", [DISTRACTOR_TEXT]))
    assert line == (
        f"- Excerpt from {DISTRACTOR_TEXT} (first cited chunk, rank 1, around the answer value): "
        '"The laser-clad CoCrFeNi coating reached 160 HV."'
    )


def test_a_not_found_answer_is_excerpted_from_the_located_gold_chunk():
    line = excerpt_of(HARDNESS, answer("q1", [DISTRACTOR_TEXT], not_found=True))
    assert line == (
        f'- Excerpt from {GOLD_TABLE} (located gold chunk, not retrieved, around the gold value): "…| annealed | 350 |"'
    )
    line = excerpt_of(HARDNESS, answer("q1", [DISTRACTOR_TEXT, GOLD_TABLE], not_found=True))
    assert line.startswith(f"- Excerpt from {GOLD_TABLE} (located gold chunk, retrieved at rank 2, around the gold")
    # An answer with no citation, as in a closed-book run, gets the same excerpt.
    line = excerpt_of(HARDNESS, answer("q1", [], 200.0, "HV"), retriever="none")
    assert line.startswith(f"- Excerpt from {GOLD_TABLE} (located gold chunk, not retrieved, around the gold value)")


def test_with_no_located_gold_chunk_the_excerpt_is_the_value_chunk_or_else_the_top_chunk():
    line = excerpt_of(UNLOCATED_YIELD, answer("q2", [DISTRACTOR_TEXT, GOLD_TEXT], not_found=True))
    assert line.startswith(
        f"- Excerpt from {GOLD_TEXT} (gold-paper chunk at rank 2, no gold chunk was located, around the gold value)"
    )
    line = excerpt_of(NO_SOURCE, answer("q5", [GOLD_TEXT], not_found=True))
    assert line.startswith(
        f'- Excerpt from {GOLD_TEXT} (top retrieved chunk, no gold chunk was located, from the start): "CoCrFeNiMo0.2'
    )
    assert excerpt_of(NO_SOURCE, answer("q5", [], not_found=True), retriever="none") == (
        "- Excerpt: none, nothing was retrieved and no gold chunk was located"
    )


def test_an_excerpt_without_the_gold_value_is_the_start_of_the_chunk():
    words = " ".join(f"word{i}" for i in range(40))
    assert excerpt(words, SWAPPED) == " ".join(f"word{i}" for i in range(25)) + "…"
    assert excerpt("Short text.", SWAPPED) == "Short text."


# --- The run report, end to end ---


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir(parents=True)
    (data / "papers" / "gold" / "gold_a.md").write_text(GOLD_A, encoding="utf-8")
    (data / "papers" / "distractors" / "dist_x.md").write_text(DISTRACTOR, encoding="utf-8")
    questions = [HARDNESS, YIELD, SWAPPED, FROM_A_PLOT, NO_SOURCE, HOURS, *MANY_QUESTIONS]
    (data / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    return data


def make_run(
    data_dir: Path, run_id: str, lines: list[dict], retriever: str = "bm25", k: int = 3, split: str = "dev"
) -> Path:
    """A run folder as run_slice writes it, scored by score.py."""
    run_dir = data_dir.parent / "runs" / run_id
    run_dir.mkdir(parents=True)
    args = {"run_id": run_id, "split": split, "k": k, "retriever": retriever, "chunking": "section"}
    config = {"args": args, "data_sha256": data_fingerprint(data_dir), "model": "claude-opus-5-5"}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    score_main(["--run", str(run_dir), "--data", str(data_dir)])
    return run_dir


def small_run_lines() -> list[dict]:
    return [
        answer("q1", [GOLD_TABLE, GOLD_TEXT, DISTRACTOR_TEXT], 300.0, "HV", [GOLD_TABLE]),  # wrong_state
        answer("q2", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], 512.0, "MPa", [GOLD_TEXT]),  # correct
        answer("q3", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], not_found=True),  # correct abstention
        answer("q4", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], 200.0, "HV", [GOLD_TABLE]),  # figure-only, wrong
        answer("q5", [GOLD_TEXT, GOLD_TABLE, DISTRACTOR_TEXT], not_found=True),  # gave up, not retrieved
    ]


def run_errors(run_dir: Path, data_dir: Path, *extra: str) -> tuple[dict, str]:
    main(["--run", str(run_dir), "--data", str(data_dir), *extra])
    report = json.loads((run_dir / "errors.json").read_text(encoding="utf-8"))
    return report, (run_dir / "errors.md").read_text(encoding="utf-8")


def test_a_test2_report_is_labelled_silver_in_all_three_outputs(data_dir, capsys):
    path = data_dir / "questions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r | {"split": "test2"}) + "\n" for r in records), encoding="utf-8")
    run_dir = make_run(data_dir, "silver", small_run_lines(), split="test2")
    capsys.readouterr()
    report, markdown = run_errors(run_dir, data_dir)
    assert report["labels"] == "silver" and SILVER_NOTE in markdown and SILVER_NOTE in capsys.readouterr().out


def test_a_dev_report_is_labelled_litxbench_and_has_no_silver_note(data_dir, capsys):
    run_dir = make_run(data_dir, "small", small_run_lines())
    capsys.readouterr()
    report, markdown = run_errors(run_dir, data_dir)
    assert report["labels"] == "litxbench" and SILVER_NOTE not in markdown + capsys.readouterr().out


def test_a_run_report_counts_each_headline_failure_once(data_dir, capsys):
    run_dir = make_run(data_dir, "small", small_run_lines())
    capsys.readouterr()
    report, _ = run_errors(run_dir, data_dir)

    assert (report["n_headline"], report["n_failures"]) == (4, 2)
    assert {name: n for name, n in report["totals"].items() if n} == {
        "wrong_state": 1,
        "gave_up_answer_not_retrieved": 1,
    }
    assert list(report["totals"]) == [rule.name for rule in RULES]
    assert report["by_source_type"] == {"wrong_state": {"table": 1}, "gave_up_answer_not_retrieved": {"none": 1}}
    types = {qid: entry["type"] for qid, entry in report["questions"].items()}
    assert types == {
        "q1": "wrong_state",
        "q2": "correct",
        "q3": "correct_abstention",
        "q5": "gave_up_answer_not_retrieved",
    }
    # The figure-only question is kept apart and never counted in the headline.
    assert report["figure_only"]["n"] == 1
    # The paper never writes 340 and has no Figure 1 caption, so the value was not retrieved and not located.
    assert report["figure_only"]["questions"]["q4"]["type"] == "search_missed_unlocated"

    out = capsys.readouterr().out
    assert "wrong_state" in out and "50.0%" in out  # 1 of 2 failures
    assert "errors.md" in out


def test_the_markdown_report_names_the_run_and_shows_examples(data_dir):
    run_dir = make_run(data_dir, "small", small_run_lines())
    _, markdown = run_errors(run_dir, data_dir)

    title = markdown.splitlines()[0]
    assert title.startswith("# ") and "small" in title
    assert all(part in title for part in ("bm25", "section", "k 3", "claude-opus-5-5"))
    wrong_state = markdown.split("### wrong_state")[1].split("\n### ")[0]
    assert "q1" in wrong_state and "What is the Vickers hardness" in wrong_state
    assert "350 HV" in wrong_state and "300 HV" in wrong_state  # gold and answer
    assert '- Sibling it matched: 300 HV, with "casting" where the question has "annealing at 700 °C for 72 h"' in (
        wrong_state
    )
    assert "All 1:" in wrong_state  # a type with fewer rows than examples shows them all
    assert GOLD_TABLE in wrong_state  # cited and excerpted
    assert '"casting" sibling value 300 was answered instead of the "annealing at 700 °C for 72 h" one' in wrong_state
    # The figure-only failure has its own section, after the headline ones.
    figure = markdown.split("## Figure-only questions")[1]
    assert "q4" in figure and "search_missed_unlocated" in figure


def test_figure_only_questions_never_enter_the_headline_tables(data_dir):
    run_dir = make_run(data_dir, "small", small_run_lines())
    _, markdown = run_errors(run_dir, data_dir)
    headline = markdown.split("## Figure-only questions")[0]
    assert "q4" not in headline
    assert "| search_missed_unlocated | 0 |" in headline


# A run where every type but table_cut has a count. Each question is a copy of a fixture question with a new qid.
MANY = [
    (HARDNESS, answer("", [GOLD_TABLE], stop_reason="refusal"), "no_answer"),
    (SWAPPED, answer("", [GOLD_TEXT], 20.0, "%", [GOLD_TEXT]), "made_up_answer"),
    (HARDNESS, answer("", [GOLD_TABLE], not_found=True), "gave_up_answer_retrieved"),
    (HARDNESS, answer("", [DISTRACTOR_TEXT], 300.0, "HV", [DISTRACTOR_TEXT]), "wrong_state"),
    (HARDNESS, answer("", [GOLD_TABLE], 350.0, "mm", [GOLD_TABLE]), "unit_problem"),
    (HARDNESS, answer("", [DISTRACTOR_TEXT, GOLD_TABLE], 160.0, "HV", [DISTRACTOR_TEXT]), "other_paper"),
    (HARDNESS, answer("", [GOLD_TABLE], 360.0, "HV", [GOLD_TABLE]), "near_miss"),
    (HARDNESS, answer("", [GOLD_TABLE], 200.0, "HV", [GOLD_TABLE]), "read_wrong"),
    (HARDNESS, answer("", [DISTRACTOR_TEXT], 200.0, "HV", [GOLD_TEXT]), "search_missed_located"),
    (NO_SOURCE, answer("", [GOLD_TEXT], 700.0, "MPa", [GOLD_TEXT]), "search_missed_unlocated"),
    (SWAPPED, answer("", [GOLD_TEXT]), "other"),
    (SWAPPED, answer("", [GOLD_TEXT, GOLD_TABLE]), "other"),
] + [(HARDNESS, answer("", [DISTRACTOR_TEXT], not_found=True), "gave_up_answer_not_retrieved")] * 5
MANY_QUESTIONS = [question | {"qid": f"q{20 + i}"} for i, (question, _, _) in enumerate(MANY)]


def many_run_lines() -> list[dict]:
    return [row | {"qid": f"q{20 + i}"} for i, (_, row, _) in enumerate(MANY)]


def test_the_markdown_report_has_a_section_for_every_type_with_a_count(data_dir):
    run_dir = make_run(data_dir, "many", many_run_lines())
    report, markdown = run_errors(run_dir, data_dir)

    expected = {f"q{20 + i}": name for i, (_, _, name) in enumerate(MANY)}
    assert {qid: entry["type"] for qid, entry in report["questions"].items()} == expected
    counted = [name for name, n in report["totals"].items() if n]
    assert set(counted) == {rule.name for rule in RULES} - {"table_cut"}
    for name in counted:
        assert f"### {name} ({report['totals'][name]})" in markdown
        assert f"| {name} | {report['totals'][name]} |" in markdown
    assert "### table_cut" not in markdown
    # other lists every row, not only examples.
    other = markdown.split("### other (2)")[1]
    assert "q30" in other and "q31" in other
    # 5 gave-up rows, q32 to q36: the examples are the first, the middle and the last.
    gave_up = markdown.split("### gave_up_answer_not_retrieved (5)")[1].split("\n### ")[0]
    assert re.findall(r"^#### (q\d+)", gave_up, re.MULTILINE) == ["q32", "q34", "q36"]


def test_every_excerpt_in_the_report_is_at_most_25_words(data_dir):
    run_dir = make_run(data_dir, "many", many_run_lines())
    _, markdown = run_errors(run_dir, data_dir, "--examples", "5")
    excerpts = [line for line in markdown.splitlines() if line.startswith("- Excerpt")]
    assert excerpts
    for line in excerpts:
        quoted = line.split('"', 1)[1].rsplit('"', 1)[0]
        assert len(quoted.split()) <= 25


def test_the_example_count_can_be_changed(data_dir):
    run_dir = make_run(data_dir, "many", many_run_lines())
    _, markdown = run_errors(run_dir, data_dir, "--examples", "1")
    gave_up = markdown.split("### gave_up_answer_not_retrieved (5)")[1].split("\n### ")[0]
    assert re.findall(r"^#### (q\d+)", gave_up, re.MULTILINE) == ["q32"]


def test_a_closed_book_report_says_the_value_rules_cannot_apply(data_dir):
    lines = [answer(line["qid"], [], line["value"], line["unit"], [], line["not_found"]) for line in small_run_lines()]
    run_dir = make_run(data_dir, "closed", lines, retriever="none", k=0)
    report, markdown = run_errors(run_dir, data_dir)
    assert report["closed_book"] is True
    assert report["questions"]["q1"]["type"] == "wrong_state"
    assert "Closed-book run" in markdown and "cannot apply" in markdown
    assert markdown.splitlines()[0] == "# Errors of closed: closed book (no retrieval), claude-opus-5-5"


def test_a_failure_records_when_a_non_gold_chunk_writes_the_same_number(data_dir):
    lines = [answer("q6", [GOLD_TEXT], not_found=True), answer("q5", [GOLD_TEXT], not_found=True)]
    report, _ = run_errors(make_run(data_dir, "elsewhere", lines), data_dir)
    assert report["questions"]["q6"] == report["questions"]["q6"] | {
        "type": "gave_up_answer_not_retrieved",
        "value_elsewhere_in_retrieved": True,
    }
    # q5 has no located gold chunk, so "elsewhere" has no meaning for it.
    assert report["questions"]["q5"]["value_elsewhere_in_retrieved"] is False


def test_an_unscored_run_is_refused(data_dir, tmp_path):
    run_dir = make_run(data_dir, "small", small_run_lines())
    (run_dir / "scores.jsonl").unlink()
    with pytest.raises(SystemExit, match="score it first"):
        main(["--run", str(run_dir), "--data", str(data_dir)])


# --- Compare mode ---


def test_compare_prints_the_counts_of_each_type_and_the_questions_that_moved(data_dir, capsys):
    run_a = make_run(data_dir, "dense", small_run_lines())
    lines_b = [
        answer("q1", [GOLD_TABLE], 350.0, "HV", [GOLD_TABLE]),  # wrong_state -> correct
        answer("q2", [GOLD_TEXT], not_found=True),  # correct -> gave_up_answer_retrieved
        answer("q3", [GOLD_TEXT], 20.0, "%", [GOLD_TEXT]),  # correct_abstention -> made_up_answer
        answer("q4", [GOLD_TABLE], 340.0, "HV", [GOLD_TABLE]),  # figure-only: not compared
        # q5 is missing, so it is dropped from the comparison.
    ]
    run_b = make_run(data_dir, "hybrid", lines_b)
    capsys.readouterr()

    main(["--compare", str(run_a), str(run_b), "--data", str(data_dir)])
    out = capsys.readouterr().out
    assert "3 shared headline questions" in out and "1 dropped" in out
    cells = [line.split() for line in out.splitlines()]
    rows = {row[0]: row[1:] for row in cells if len(row) == 4 and re.fullmatch(r"[+-]\d+", row[3])}
    assert rows["correct"] == ["1", "1", "+0"]
    assert rows["correct_abstention"] == ["1", "0", "-1"]
    assert rows["wrong_state"] == ["1", "0", "-1"]
    assert rows["made_up_answer"] == ["0", "1", "+1"]
    assert rows["gave_up_answer_retrieved"] == ["0", "1", "+1"]
    # q5 is in A only, so its gave-up row is not counted.
    assert rows["gave_up_answer_not_retrieved"] == ["0", "0", "+0"]
    assert "wrong_state -> correct (1): q1" in out
    assert "correct -> gave_up_answer_retrieved (1): q2" in out
    assert "correct_abstention -> made_up_answer (1): q3" in out
    assert "q4" not in out and "q5" not in out
