"""Score a run, question by question: did retrieval find the gold chunk, and is the answer right?

Every check here is a plain rule, with no LLM judge, so each score can be traced back to its cause.

- Retrieval: the gold chunks are found from the annotator's source pointer (a quote, a table, a figure or a
  section). hit@k says whether one of them is among the first k retrieved chunks. When no gold chunk can be
  located, or when k is above the run's own k (0 for a closed-book run), hit@k is null for that question. It is
  left out of the means, never counted as a miss.
- Answer: the value is converted into the gold unit and compared with a tolerance (D10). A wrong value that equals
  the value of the same alloy in another state is a "wrong state" error, the failure LitXBench is built around.
"""

import re
from itertools import pairwise

from rapidfuzz import fuzz

from alloy_rag.chunking import TABLE_CAPTION, Chunk
from alloy_rag.units import to_gold_unit

# D10: a value is right within 0.5 % of an exact gold value, or 2 % of an approximate one such as "~400".
EXACT_TOLERANCE = 0.005
APPROXIMATE_TOLERANCE = 0.02
# A gold value of 0 has no relative tolerance, so it gets an absolute one.
ZERO_TOLERANCE = 1e-6
# D9: the lowest rapidfuzz partial_ratio (0 to 100) at which a chunk counts as holding a quoted source.
QUOTE_MIN_SCORE = 90
HIT_KS = (1, 5, 10)

# A section number at the start of a title: "3.2" in "3.2. Mechanical Properties" and in "3.2 Phase Identification".
SECTION_NUMBER = re.compile(r"\d+(?:\.\d+)*")
# A number as papers write it. The text is read from left to right, and each number is read whole, so "1,311"
# gives 1311 only, never 1 or 311. A number straight after a letter, a digit, a dot or a comma is skipped, because it
# belongs to a formula or a name, such as "Al0.5" or "HV0.2".
WRITTEN_NUMBER = re.compile(
    r"""
    (?<![\w.,])
    (?:
        (?P<mantissa>\d+(?:\.\d+)?) \s*×\s* 10 \^? (?P<power>[-−]?\d+)   # 2.26 × 10-5, 2.26 × 10−5, 2.26×10^-5
      | (?P<e_form>\d+(?:\.\d+)?[eE][-+]?\d+)                           # 2.26E-5
      | (?P<grouped>\d{1,3}(?:,\d{3})+(?:\.\d+)?)                       # 1,311
      | (?P<plain>\d+(?:\.\d+)?)                                        # 840, 0.40
    )
    """,
    re.VERBOSE,
)


# --- Where is the gold value? ---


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


# --- Is the value right? ---


def is_match(value: float, gold: float, qualifier: str) -> bool:
    """D10: is the value within 0.5 % of an exact gold value, or 2 % of an approximate one?

    The tolerance is relative to the gold value. For a gold value of 0, the value must be within 1e-6 of it.
    """
    if gold == 0:
        return abs(value) <= ZERO_TOLERANCE
    tolerance = APPROXIMATE_TOLERANCE if qualifier == "APPROXIMATE" else EXACT_TOLERANCE
    return abs(value - gold) <= tolerance * abs(gold)


# --- Scoring one question ---


def score_answer(
    question: dict,
    answer_row: dict,
    chunks_by_id: dict[str, Chunk],
    gold_chunk_ids: list[str],
    run_k: int | None = None,
) -> dict:
    """Score one line of answers.jsonl against its question.

    run_k is how many chunks the run retrieved for each question: its k, or 0 for a closed-book run. hit@k is null
    for every k above run_k, because a run that retrieved 5 chunks says nothing about its top 10. None means no
    limit. A retrieval-only run has no answer fields, so its rows get the retrieval scores only.
    """
    found = bool(gold_chunk_ids)
    retrieved = answer_row["retrieved_chunk_ids"]
    scores = {
        "qid": question["qid"],
        "split": question["split"],
        "source_type": question["source_type"],
        "answerable": question["answerable"],
        "figure_only": question["figure_only"],
        "gold_chunk_ids": gold_chunk_ids,
        "gold_chunk_found": found,
    }
    for k in HIT_KS:
        measurable = found and (run_k is None or k <= run_k)
        scores[f"hit{k}"] = any(cid in gold_chunk_ids for cid in retrieved[:k]) if measurable else None
    if "not_found" not in answer_row:
        return scores
    return scores | _answer_scores(question, answer_row, chunks_by_id)


def _answer_scores(question: dict, answer: dict, chunks_by_id: dict[str, Chunk]) -> dict:
    """The answer checks. A refusal or a failed answer step has no value, so it is wrong and never abstains.

    An answer that sets not_found is an abstention, even if it also gives a value, so it is never correct on an
    answerable question.
    """
    value = answer["value"]
    answerable = question["answerable"]
    abstained = answer["not_found"] is True
    if value is None:
        converted, unit_flags = None, {"unit_assumed": False, "unit_error": False}
    else:
        converted, unit_flags = to_gold_unit(value, answer["unit"], question["gold_unit"])

    if answerable:
        correct = (
            not abstained
            and converted is not None
            and is_match(converted, question["gold_value"], question["qualifier"])
        )
    else:
        correct = abstained
    cited_ids = answer["cited_chunk_ids"]
    cited = [chunks_by_id[cid] for cid in cited_ids if cid in chunks_by_id]
    other_paper = None if value is None else _cites_only_other_papers(cited_ids, question["paper_id"])
    return {
        "correct": correct,
        "wrong_state": answerable and not correct and _is_sibling_value(converted, question),
        "citation_ok": None if value is None else any(_holds_number(chunk.body, value) for chunk in cited),
        "other_paper": other_paper,
        # A wrong answer taken from another paper, such as a distractor that reports the same alloy.
        "wrong_other_paper": None if value is None else answerable and not correct and other_paper,
        "abstained": abstained,
        "false_abstain": answerable and abstained,
        "refusal": answer.get("stop_reason") == "refusal",
        "error": answer.get("error") is not None,
        **unit_flags,
    }


def _is_sibling_value(converted: float | None, question: dict) -> bool:
    """Does the answer equal a sibling's value: the same alloy and property in the same paper, in another state?

    converted is the answer already in the gold unit, exactly as the correct check reads it. Each sibling is
    converted into the gold unit too. Siblings carry no qualifier of their own, so the question's tolerance is used.
    """
    if converted is None:
        return False
    for sibling in question["sibling_values"]:
        sibling_value, _ = to_gold_unit(sibling["value"], sibling["unit"], question["gold_unit"])
        if sibling_value is not None and is_match(converted, sibling_value, question["qualifier"]):
            return True
    return False


def _holds_number(text: str, value: float) -> bool:
    """Is the value one of the numbers written in the text, exactly as answered (before any unit conversion)?

    The numbers are compared as numbers, so "0.40" holds 0.4, "1,311" holds 1311 and "2.26 × 10-5" holds 2.26e-5,
    but "412" does not hold 41. The sign is ignored, because papers write minus signs in several ways ("-", "−", "–").
    """
    return abs(value) in _numbers_in(text)


def _numbers_in(text: str) -> set[float]:
    """Every number written in the text, read as WRITTEN_NUMBER describes."""
    numbers = set()
    for match in WRITTEN_NUMBER.finditer(text):
        if match["mantissa"]:
            # Parsing "2.26e-5" as one float gives exactly the float the answer holds; 2.26 * 10**-5 may not.
            numbers.add(float(f"{match['mantissa']}e{match['power'].replace('−', '-')}"))
        else:
            numbers.add(float((match["e_form"] or match["grouped"] or match["plain"]).replace(",", "")))
    return numbers


def _cites_only_other_papers(cited_ids: list[str], gold_paper_id: str) -> bool:
    """True when the answer cites at least one chunk, and every cited chunk comes from a paper other than the gold one."""
    return bool(cited_ids) and all(_paper_of(cid) != gold_paper_id for cid in cited_ids)


def _paper_of(chunk_id: str) -> str:
    """The paper id in a chunk id, which chunking writes as "<paper_id>::<number>"."""
    return chunk_id.rsplit("::", 1)[0]


# --- The summary ---


def summarize(scored: list[dict]) -> dict:
    """Point estimates for each split, as {split: {metric: value}}. Confidence intervals come later (Evening 8)."""
    return {split: summary_metrics(rows) for split, rows in _group(scored, "split").items()}


def summarize_by_source_type(scored: list[dict]) -> dict:
    """The same metrics for each split and source type, as {split: {source_type: {metric: value}}}.

    An unanswerable question has no source, so those questions form the group "unanswerable".
    """
    labelled = [row | {"source_type": row["source_type"] or "unanswerable"} for row in scored]
    return {
        split: {source_type: summary_metrics(group) for source_type, group in _group(rows, "source_type").items()}
        for split, rows in _group(labelled, "split").items()
    }


def _group(rows: list[dict], field: str) -> dict[str, list[dict]]:
    """The rows grouped by one field, with the groups in sorted order."""
    return {value: [row for row in rows if row[field] == value] for value in sorted({row[field] for row in rows})}


def summary_metrics(rows: list[dict]) -> dict:
    """Every metric for one group of scored rows. A metric is None when no row in the group has its field.

    Retrieval: gold_chunk_found_rate is over answerable questions (an unanswerable one has no gold chunk), and
    hit@k is over the questions where it could be measured: the gold chunk was located, and k is within the run's k.
    Answers: accuracy, wrong_state_rate and false_abstain_rate are over answerable questions.
    abstention_accuracy is the share of unanswerable questions answered "not found". citation_ok_rate is over the
    answers that gave a value. other_paper_rate and wrong_other_paper_rate are over the answerable questions whose
    answer gave a value (their fields are null without one).
    """
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    return {
        "n": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "gold_chunk_found_rate": _rate(answerable, "gold_chunk_found"),
        **{f"hit@{k}": _rate(rows, f"hit{k}") for k in HIT_KS},
        "accuracy": _rate(answerable, "correct"),
        "wrong_state_rate": _rate(answerable, "wrong_state"),
        "citation_ok_rate": _rate(rows, "citation_ok"),
        "other_paper_rate": _rate(answerable, "other_paper"),
        "wrong_other_paper_rate": _rate(answerable, "wrong_other_paper"),
        "abstention_accuracy": _rate(unanswerable, "correct"),
        "false_abstain_rate": _rate(answerable, "false_abstain"),
        "refusals": _count(rows, "refusal"),
        "errors": _count(rows, "error"),
        "unit_assumed": _count(rows, "unit_assumed"),
        "unit_errors": _count(rows, "unit_error"),
    }


def _rate(rows: list[dict], field: str) -> float | None:
    """The share of rows where the field is true, over the rows where it is set (present and not None)."""
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def _count(rows: list[dict], field: str) -> int | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) if values else None
