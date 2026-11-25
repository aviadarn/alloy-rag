"""Score a run, question by question: did retrieval find the gold chunk, and is the answer right?

Every check here is a plain rule, with no LLM judge, so each score can be traced back to its cause.

- Retrieval: the gold chunks are found from the annotator's source pointer (a quote, a table, a figure or a
  section). hit@k says whether one of them is among the first k retrieved chunks. When no gold chunk can be
  located, or when k is above the run's own k (0 for a closed-book run), hit@k is null for that question. It is
  left out of the means, never counted as a miss.
- value@k is a second retrieval metric that needs no located gold chunk, so it works the same for every chunking:
  does one of the first k retrieved chunks that come from the gold paper write the gold value as a number?
- Answer: the value is converted into the gold unit and compared with a tolerance (D10). A wrong value that equals
  the value of the same alloy in another state is a "wrong state" error, the failure LitXBench is built around.
"""

import re

from alloy_rag.chunking import Chunk

# The gold chunk locator lives in gold_chunks.py, because the oracle row uses it too. score.py and the tests import
# it from here, as before the move, and the scorer and the oracle always agree on which chunks are gold.
from alloy_rag.gold_chunks import locate_gold_chunks  # noqa: F401
from alloy_rag.units import to_gold_unit

# D10: a value is right within 0.5 % of an exact gold value, or 2 % of an approximate one such as "~400".
EXACT_TOLERANCE = 0.005
APPROXIMATE_TOLERANCE = 0.02
# A gold value of 0 has no relative tolerance, so it gets an absolute one.
ZERO_TOLERANCE = 1e-6
HIT_KS = (1, 5, 10)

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
# Numbers that label something instead of measuring it. value@k skips them, so a citation "[17]" never counts as a
# gold value of 17. They are: a citation in brackets ([17], [3,4], [5–7]); the number of a figure or a table
# (Figure 6, Fig. 7b, Figs. 8, Table 2); and a list or section number at the start of a line ("6. ", "3.2. ").
LABEL = re.compile(
    r"""
      \[ [\d\s,–-]+ \]                         # [17], [3,4], [3, 4], [5–7]
    | \b (?:figures?|figs?\.|tables?) \s* \d+  # Figure 6, Fig. 7b, Figs. 8, Table 2, TABLE 3
    | ^ \s* \d+ (?:\.\d+)* \. (?=\s)           # 6. or 3.2. at the start of a line
    """,
    re.VERBOSE | re.IGNORECASE | re.MULTILINE,
)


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

    run_k is how many chunks the run retrieved for each question: its k, or 0 for a closed-book run. hit@k and
    value@k are null for every k above run_k, because a run that retrieved 5 chunks says nothing about its top 10.
    None means no limit. value@k is also null for an unanswerable or figure-only question. A retrieval-only run has
    no answer fields, so its rows get the retrieval scores only.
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
    # value@k needs a gold value that the text can show: an answerable question that is not figure-only.
    text_value = question["answerable"] and not question["figure_only"]
    for k in HIT_KS:
        top_k = retrieved[:k]
        measurable = run_k is None or k <= run_k
        scores[f"hit{k}"] = any(cid in gold_chunk_ids for cid in top_k) if found and measurable else None
        scores[f"value{k}"] = _value_in_chunks(question, top_k, chunks_by_id) if text_value and measurable else None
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


def _value_in_chunks(question: dict, chunk_ids: list[str], chunks_by_id: dict[str, Chunk]) -> bool:
    """value@k for one question: does one of these chunks come from the gold paper and write the gold value?

    The chunk body is read with the same number reader as the citation check (numbers_in), after the LABEL numbers
    (citations, figure and table numbers, list numbers) are taken out. Each number is compared with the D10
    tolerance of the question. The sign is ignored, as in the citation check. The check is a proxy, with three known
    errors. It counts a hit when the gold paper writes the same number for something else.
    It misses a value that the paper writes in another unit than the gold unit. And a larger chunk holds more
    numbers, so it has more chances to hold the value by accident.
    """
    gold = abs(question["gold_value"])
    for chunk_id in chunk_ids:
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None or chunk.paper_id != question["paper_id"]:
            continue
        numbers = numbers_in(LABEL.sub(" ", chunk.body))
        if any(is_match(number, gold, question["qualifier"]) for number in numbers):
            return True
    return False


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
    return abs(value) in numbers_in(text)


def numbers_in(text: str) -> set[float]:
    """Every number written in the text, read as WRITTEN_NUMBER describes."""
    return {read_number(match) for match in WRITTEN_NUMBER.finditer(text)}


def read_number(match: re.Match) -> float:
    """The value of one WRITTEN_NUMBER match: "1,311" gives 1311.0, and "2.26 × 10-5" gives 2.26e-5."""
    if match["mantissa"]:
        # Parsing "2.26e-5" as one float gives exactly the float the answer holds; 2.26 * 10**-5 may not.
        return float(f"{match['mantissa']}e{match['power'].replace('−', '-')}")
    return float((match["e_form"] or match["grouped"] or match["plain"]).replace(",", ""))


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
    value@k is over the answerable questions that are not figure-only, with k within the run's k.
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
        **{f"value@{k}": _rate(rows, f"value{k}") for k in HIT_KS},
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
