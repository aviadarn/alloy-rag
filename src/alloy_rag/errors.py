"""Put every failed headline question of a scored run into exactly one failure type, and write a readable report.

    uv run python -m alloy_rag.errors --run runs/<run_id> --data data [--examples 3]
    uv run python -m alloy_rag.errors --compare runs/a runs/b --data data

--run reads the run's config.json, answers.jsonl and scores.jsonl (written by score.py, so score the run first), the
questions in data/questions.jsonl, and the corpus, chunked as the run chunked it. It writes errors.json (the type of
each question, the totals and a type by source type table) and errors.md (the same tables, the rules, and a few real
examples of each type) into the run folder, and prints the totals.
--compare reads two scored runs and prints, for each type, how many questions each run has in it and the
difference B minus A, on the headline questions both runs contain. Then it lists the questions that moved between
types, such as "wrong_state -> correct (6): q0012, ...".

How a question gets its type: a correct answer and a correct "not found" are successes. Every other headline
question gets the type of the first rule in RULES that matches it, so each failure is counted once. The rules are
plain checks on the scorer's fields and on the chunks the run retrieved. No LLM is involved, so every type can be
traced back to its cause.

Figure-only questions are never in the headline (spec §7.2). They get their types too, but in a section of their own.
"""

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from alloy_rag.chunking import TABLE_CAPTION, Chunk, corpus_hash, load_corpus
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import run_retriever
from alloy_rag.scoring import (
    APPROXIMATE_TOLERANCE,
    EXACT_TOLERANCE,
    LABEL,
    WRITTEN_NUMBER,
    is_match,
    read_number,
    score_answer,
)
from alloy_rag.splits import silver_lines, split_labels
from alloy_rag.units import to_gold_unit

# An answer within 5 % of the gold value, but outside the D10 tolerance, is a near miss.
NEAR_MISS_TOLERANCE = 0.05
# An excerpt from a paper holds at most this many words. The papers are copyrighted, so excerpts stay short.
EXCERPT_WORDS = 25
DEFAULT_EXAMPLES = 3
# The two kinds of success. They are not failures, so no rule is asked about them.
SUCCESS_TYPES = ("correct", "correct_abstention")
# The paragraph under the title of errors.md: how the types are given, and what "holds the gold value" means.
METHOD_NOTE = (
    "Each failed headline question gets exactly one type: the first rule below that matches it. A correct answer "
    'and a correct "not found" are successes. The types come from scores.jsonl and the retrieved chunks, with no '
    'LLM. A retrieved chunk "holds the gold value" when it is a located gold chunk (found by the scorer from the '
    "source pointer), even when it writes the value in another unit or form. When the scorer located no gold chunk, "
    "any retrieved chunk of the gold paper that writes the gold value as a number counts, by the scorer's value@k "
    "check. That check reads numbers, so it misses a value written in another unit. A non-gold chunk that writes the "
    "same number is only noted, as value_elsewhere_in_retrieved in errors.json."
)


# --- The run's chunks, as the rules see them ---


@dataclass
class RunContext:
    """What the rules know about the run: its config.json and its own corpus, by chunk id.

    The corpus must be chunked as the run chunked it, without contexts, exactly as score.py loads it.
    """

    config: dict
    chunks_by_id: dict[str, Chunk]
    _value_chunks: dict = field(default_factory=dict, repr=False)

    @property
    def retriever(self) -> str:
        """The run's retriever, or "none" for a closed-book run (k = 0), as score.py reads it."""
        return run_retriever(self.config)

    @property
    def chunking(self) -> str:
        """The run's chunking. Runs made before --chunking existed all used section chunks."""
        return self.config["args"].get("chunking", "section")

    @property
    def closed_book(self) -> bool:
        return self.retriever == "none"

    def value_chunks(self, question: dict, answer_row: dict, score_row: dict) -> list[str]:
        """The retrieved chunks, in rank order, that hold the gold value. Rules 3, 9 and 10 and their opposites read it.

        When the scorer located gold chunks (score_row's gold_chunk_ids), these are the located gold chunks that were
        retrieved, whatever numbers their text holds. The source pointer says the value is there, so a retrieved gold
        chunk means the search did not miss. The chunk may write the value in another unit or form than the gold
        value, such as "2.26 × 10-5" in cm2/s for a gold value of 2.26e-9 m2/s. Then a wrong answer is a reading or
        unit failure, not a search miss. Any other chunk that writes the same number is not counted, because on dev
        every such chunk wrote the number for something else, such as "about 1,200 MPa" for a serration stress when
        the gold value was a yield strength of 1200 MPa. value_elsewhere lists those chunks.
        When the scorer located no gold chunk, there is nothing better to go by, so any retrieved chunk of the gold
        paper that writes the value counts.
        """
        gold_ids = score_row["gold_chunk_ids"]
        if gold_ids:
            return [chunk_id for chunk_id in answer_row["retrieved_chunk_ids"] if chunk_id in gold_ids]
        return self.value_chunks_anywhere(question, answer_row)

    def value_elsewhere(self, question: dict, answer_row: dict, score_row: dict) -> list[str]:
        """Retrieved chunks of the gold paper that write the gold value but are not located gold chunks.

        It is always empty when no gold chunk was located, because then every such chunk counts in value_chunks.
        """
        gold_ids = score_row["gold_chunk_ids"]
        if not gold_ids:
            return []
        return [chunk_id for chunk_id in self.value_chunks_anywhere(question, answer_row) if chunk_id not in gold_ids]

    def value_chunks_anywhere(self, question: dict, answer_row: dict) -> list[str]:
        """The retrieved chunks, in rank order, that come from the gold paper and write the gold value.

        This is the scorer's value@k check, run on each retrieved chunk alone, so it covers every chunk the run
        retrieved: all k of them, every oracle chunk, or the whole paper. (The scorer's own value@k stops at 10, and
        it is null for the oracle and whole-paper rows, which rank nothing.) An unanswerable question has no gold
        value, so it gets an empty list. A figure-only question is checked like any other.
        """
        retrieved = answer_row["retrieved_chunk_ids"]
        key = (question["qid"], tuple(retrieved))
        if key not in self._value_chunks:
            self._value_chunks[key] = [
                chunk_id for chunk_id in retrieved if holds_gold_value(question, chunk_id, self.chunks_by_id)
            ]
        return self._value_chunks[key]


def holds_gold_value(question: dict, chunk_id: str, chunks_by_id: dict[str, Chunk]) -> bool:
    """Does this one chunk come from the gold paper and write the gold value? It is value@1 with only this chunk.

    It goes through the public score_answer, so the check is exactly the scorer's, labels skipped and all. The
    scorer gives no value@k for a figure-only question, so the question is passed on as if it were not one.
    Example: for a hardness question with gold 350 HV, the table chunk "| annealed | 350 |" holds the value.
    """
    text_question = question | {"figure_only": False}
    scores = score_answer(text_question, {"retrieved_chunk_ids": [chunk_id]}, chunks_by_id, [], run_k=None)
    return bool(scores["value1"])


# --- The rules: each one is a small check, and the first one that matches gives the type ---


def no_answer(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The model refused (stop_reason "refusal"), or the answer step failed (error is set)."""
    return bool(score_row["refusal"] or score_row["error"])


def made_up_answer(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The paper does not report the value, but the model gave one instead of "not found"."""
    return not question["answerable"] and not score_row["abstained"] and answer_row["value"] is not None


def gave_up_answer_retrieved(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The model said "not found", but a retrieved chunk holds the gold value."""
    return question["answerable"] and score_row["abstained"] and bool(ctx.value_chunks(question, answer_row, score_row))


def gave_up_answer_not_retrieved(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The model said "not found", and no retrieved chunk holds the gold value."""
    return question["answerable"] and score_row["abstained"] and not ctx.value_chunks(question, answer_row, score_row)


def wrong_state(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The answer is the value of the same alloy and property in another state (the scorer's wrong_state)."""
    return bool(score_row["wrong_state"])


def unit_problem(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The answer's unit cannot be converted into the gold unit (the scorer's unit_error)."""
    return bool(score_row["unit_error"])


def other_paper(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The wrong answer cites only chunks of other papers (the scorer's other_paper)."""
    return bool(score_row["other_paper"]) and not score_row["correct"]


def near_miss(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """The answer, in the gold unit, is within 5 % of the gold value, but outside the D10 tolerance."""
    gold = question["gold_value"]
    converted = converted_answer(question, answer_row)
    if not question["answerable"] or not gold or converted is None:
        return False
    within = abs(converted - gold) <= NEAR_MISS_TOLERANCE * abs(gold)
    return within and not is_match(converted, gold, question["qualifier"])


def table_cut(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """Fixed windows only: a retrieved window holds the gold value, but lacks the table's "Table N." caption line.

    When several retrieved windows hold the value, all of them must lack the caption. If one of them holds the
    caption, the cut did not hide which table the value is from, and the question goes on to read_wrong.
    """
    if ctx.chunking != "fixed" or question["source_type"] != "table":
        return False
    number = first_number(question["source"])
    windows = ctx.value_chunks(question, answer_row, score_row)
    if number is None or not windows:
        return False
    return not any(holds_caption(ctx.chunks_by_id[chunk_id].body, number) for chunk_id in windows)


def read_wrong(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """A retrieved chunk holds the gold value, but the answer is wrong."""
    return question["answerable"] and bool(ctx.value_chunks(question, answer_row, score_row))


def search_missed_located(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """No retrieved chunk holds the gold value, and the scorer located a gold chunk in the corpus."""
    missed = question["answerable"] and not ctx.value_chunks(question, answer_row, score_row)
    return missed and score_row["gold_chunk_found"] and not ctx.closed_book


def search_missed_unlocated(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """No retrieved chunk holds the gold value, and the scorer located no gold chunk, or the run is closed-book.

    A closed-book run retrieved nothing to locate the value in, so the brief puts all its search misses here, even
    when the scorer can locate a gold chunk in the corpus.
    """
    missed = question["answerable"] and not ctx.value_chunks(question, answer_row, score_row)
    return missed and (not score_row["gold_chunk_found"] or ctx.closed_book)


def other(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> bool:
    """Anything left. This should be rare, so the report lists every one."""
    return True


# --- Why: one line for each type, built from the same fields the rule read ---


def why_no_answer(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    if score_row["refusal"]:
        return 'the model refused to answer (stop_reason "refusal")'
    return f"the answer step failed: {str(answer_row.get('error'))[:100]}"


def why_made_up_answer(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    return (
        f'the paper does not report this value, but the model answered {show_answer(answer_row)} instead of "not found"'
    )


def why_gave_up_answer_retrieved(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    holder = ctx.value_chunks(question, answer_row, score_row)[0]
    return (
        f"the gold value {show_number(question['gold_value'])} is in retrieved chunk {holder} "
        f'(rank {rank(answer_row, holder)}), but the model answered "not found"'
    ) + holder_note(question, holder, score_row, ctx)


def why_gave_up_answer_not_retrieved(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    if ctx.closed_book:
        return 'a closed-book run shows the model no chunks, and the model answered "not found"'
    return f'the model answered "not found", and {search_note(question, answer_row, score_row, ctx)}'


def why_wrong_state(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    sibling = matched_sibling(question, answer_row)
    if sibling is None:  # cannot happen while the scorer and this module agree, but the line must not crash
        return f"the scorer marks {show_answer(answer_row)} as another state's value"
    theirs, ours = state_difference(question, sibling)
    return f'the "{theirs}" sibling value {show_number(sibling["value"])} was answered instead of the "{ours}" one'


def why_unit_problem(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    return f'the answer unit "{answer_row["unit"]}" cannot be converted into the gold unit "{question["gold_unit"]}"'


def why_other_paper(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    cited = show_ids(answer_row["cited_chunk_ids"])
    return f"the answer {show_answer(answer_row)} cites only chunks of other papers: {cited}"


def why_near_miss(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    gold, converted = question["gold_value"], converted_answer(question, answer_row)
    tolerance = APPROXIMATE_TOLERANCE if question["qualifier"] == "APPROXIMATE" else EXACT_TOLERANCE
    off = abs(converted - gold) / abs(gold)
    return (
        f"the answer is {show_number(converted)} {question['gold_unit']}, {off:.1%} from the gold "
        f"{show_number(gold)}: outside the {tolerance:.1%} tolerance (D10), but within {NEAR_MISS_TOLERANCE:.0%}"
    )


def why_table_cut(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    window = ctx.value_chunks(question, answer_row, score_row)[0]
    return (
        f"the gold value {show_number(question['gold_value'])} is in window {window} (rank {rank(answer_row, window)}), "
        f'which does not hold the "Table {first_number(question["source"])}." caption line, so it does not show '
        f"which table the value is from; the model answered {show_answer(answer_row)}"
    )


def why_read_wrong(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    holder = ctx.value_chunks(question, answer_row, score_row)[0]
    return (
        f"the gold value {show_number(question['gold_value'])} is in retrieved chunk {holder} "
        f"(rank {rank(answer_row, holder)}), but the model answered {show_answer(answer_row)}"
    ) + holder_note(question, holder, score_row, ctx)


def holder_note(question: dict, holder: str, score_row: dict, ctx: RunContext) -> str:
    """A note for the why of a rule that found the gold value in a retrieved chunk, when the match is not plain.

    - No gold chunk was located. Then any chunk of the gold paper that writes the number counts, and that number may
      stand for something else.
    - The holder is a located gold chunk, but it does not write the gold value as a number. The paper may give the
      value in another unit or form.
    Otherwise there is nothing to add.
    """
    if not score_row["gold_chunk_ids"]:
        return "; no gold chunk was located, so this is any chunk of the gold paper that writes the number"
    if not holds_gold_value(question, holder, ctx.chunks_by_id):
        return (
            f"; this located gold chunk does not write {show_number(question['gold_value'])} as a number, so it may "
            "give the value in another unit or form"
        )
    return ""


def why_search_missed(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    if ctx.closed_book:
        return f"a closed-book run shows the model no chunks; the model answered {show_answer(answer_row)}"
    return f"the model answered {show_answer(answer_row)}, and {search_note(question, answer_row, score_row, ctx)}"


def why_other(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    return (
        f"no rule matched: answerable {question['answerable']}, abstained {score_row['abstained']}, "
        f"answer {show_answer(answer_row)}"
    )


def search_note(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    """Why no retrieved chunk holds the gold value: was a gold chunk located? If so, it was not retrieved.

    Example: "no retrieved chunk holds the gold value 17; the located gold chunk p::0014 is not in the top 10".
    When a retrieved chunk that is not a located gold chunk writes the same number, the note says that too, so the
    weak match stays visible.
    """
    gold = show_number(question["gold_value"])
    retrieved = answer_row["retrieved_chunk_ids"]
    gold_ids = score_row["gold_chunk_ids"]
    if not gold_ids:
        note = (
            f"no retrieved chunk writes the gold value {gold}; the scorer could not locate a gold chunk "
            f'(source type "{question["source_type"]}")'
        )
    else:
        note = (
            f"no retrieved chunk holds the gold value {gold}; the located gold chunk {show_ids(gold_ids)} is not "
            f"in the top {len(retrieved)}"
        )
    elsewhere = ctx.value_elsewhere(question, answer_row, score_row)
    if elsewhere:
        note += (
            f"; retrieved chunk {elsewhere[0]} (rank {rank(answer_row, elsewhere[0])}) writes the same number, but it "
            "is not a located gold chunk"
        )
    return note


# --- The ordered list ---


@dataclass(frozen=True)
class Rule:
    """One failure type: the check that decides it, and the function that writes its one-line "why"."""

    matches: Callable[[dict, dict, dict, RunContext], bool]
    why: Callable[[dict, dict, dict, RunContext], str]

    @property
    def name(self) -> str:
        return self.matches.__name__

    @property
    def description(self) -> str:
        """The first line of the check's docstring. errors.md prints it, so the docstring is the rule's definition."""
        return (self.matches.__doc__ or "").strip().splitlines()[0]


# The first rule that matches a failed question gives its type. Edit this list to change the taxonomy.
RULES = [
    Rule(no_answer, why_no_answer),
    Rule(made_up_answer, why_made_up_answer),
    Rule(gave_up_answer_retrieved, why_gave_up_answer_retrieved),
    Rule(gave_up_answer_not_retrieved, why_gave_up_answer_not_retrieved),
    Rule(wrong_state, why_wrong_state),
    Rule(unit_problem, why_unit_problem),
    Rule(other_paper, why_other_paper),
    Rule(near_miss, why_near_miss),
    Rule(table_cut, why_table_cut),
    Rule(read_wrong, why_read_wrong),
    Rule(search_missed_located, why_search_missed),
    Rule(search_missed_unlocated, why_search_missed),
    Rule(other, why_other),
]
FAILURE_TYPES = [rule.name for rule in RULES]
ALL_TYPES = [*SUCCESS_TYPES, *FAILURE_TYPES]
# The rules that need the gold value in a retrieved chunk. A closed-book run retrieves nothing, so they never match it.
VALUE_RULES = ("gave_up_answer_retrieved", "table_cut", "read_wrong")


def classify(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    """The type of one answer: "correct" or "correct_abstention" for a success, else the first matching rule's name."""
    if score_row["correct"]:
        return "correct" if question["answerable"] else "correct_abstention"
    return next(rule.name for rule in RULES if rule.matches(question, answer_row, score_row, ctx))


def explain(kind: str, question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str | None:
    """The one-line "why" of a failure type, or None for a success."""
    rule = next((rule for rule in RULES if rule.name == kind), None)
    return None if rule is None else rule.why(question, answer_row, score_row, ctx)


# --- Small helpers the rules and the report share ---


def converted_answer(question: dict, answer_row: dict) -> float | None:
    """The answer in the gold unit, as the scorer converts it, or None when it has no value or no usable unit."""
    if answer_row["value"] is None:
        return None
    converted, _ = to_gold_unit(answer_row["value"], answer_row["unit"], question["gold_unit"])
    return converted


def matched_sibling(question: dict, answer_row: dict) -> dict | None:
    """The first sibling whose value the answer equals, compared as the scorer's wrong_state check compares them.

    The scorer only says that some sibling matched. This finds which one, with the same public pieces: each value
    goes into the gold unit, and the question's tolerance applies.
    """
    converted = converted_answer(question, answer_row)
    if converted is None:
        return None
    for sibling in question["sibling_values"]:
        value, _ = to_gold_unit(sibling["value"], sibling["unit"], question["gold_unit"])
        if value is not None and is_match(converted, value, question["qualifier"]):
            return sibling
    return None


def state_difference(question: dict, sibling: dict) -> tuple[str, str]:
    """How the sibling's state differs from the question's, as two short labels: (the sibling's, the question's).

    The process steps that only one of them has come first, then the test conditions when they differ.
    Example: the question is "casting, then annealing", tested at 700 °C, and the sibling is "casting", tested at
    800 °C. The labels are ("without annealing; tested at 800 °C", "annealing; tested at 700 °C").
    """
    ours, theirs = _steps(question.get("process_text", "")), _steps(sibling.get("process_text", ""))
    only_ours = [step for step in ours if step not in theirs]
    only_theirs = [step for step in theirs if step not in ours]
    sibling_parts, question_parts = [], []
    if only_ours or only_theirs:
        sibling_parts.append(", then ".join(only_theirs) if only_theirs else "without " + ", then ".join(only_ours))
        question_parts.append(", then ".join(only_ours) if only_ours else "without " + ", then ".join(only_theirs))
    our_conditions, their_conditions = question.get("conditions", ""), sibling.get("conditions", "")
    if our_conditions != their_conditions:
        sibling_parts.append(their_conditions or "no test condition")
        question_parts.append(our_conditions or "no test condition")
    if not sibling_parts:
        return "same described state", "same described state"
    return "; ".join(sibling_parts), "; ".join(question_parts)


def _steps(process_text: str) -> list[str]:
    return [step.strip() for step in process_text.split(", then ") if step.strip()]


def first_number(text: str) -> int | None:
    """The first number in a source pointer: "Table 2" gives 2. The same reading as gold_chunks uses."""
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None


def holds_caption(body: str, number: int) -> bool:
    """Does the text have a caption line for table N, such as "Table 2. Hardness ..." or "TABLE 2: ..."?

    A line counts when chunking's TABLE_CAPTION reads it as a caption and its first number is N.
    """
    return any(TABLE_CAPTION.match(line) and first_number(line) == number for line in body.splitlines())


def rank(answer_row: dict, chunk_id: str) -> int:
    """The 1-based place of a chunk in the run's retrieved list."""
    return answer_row["retrieved_chunk_ids"].index(chunk_id) + 1


def show_number(value: float | None) -> str:
    """A number without a needless ".0": 17.0 gives "17", 0.45 gives "0.45"."""
    return "none" if value is None else f"{value:g}"


def show_answer(answer_row: dict) -> str:
    """The answer as written: "300 HV", "300 (no unit)" or "no value"."""
    if answer_row["value"] is None:
        return "no value"
    unit = answer_row["unit"]
    return (
        f"{show_number(answer_row['value'])} {unit}"
        if unit and unit.strip()
        else f"{show_number(answer_row['value'])} (no unit)"
    )


def show_ids(chunk_ids: list[str], most: int = 3) -> str:
    """A list of chunk ids, cut after `most`: "a::0001, a::0002, a::0003 and 4 more"."""
    if not chunk_ids:
        return "none"
    shown = ", ".join(chunk_ids[:most])
    return shown if len(chunk_ids) <= most else f"{shown} and {len(chunk_ids) - most} more"


# --- Examples and excerpts ---


def pick_examples(rows: list, count: int) -> list:
    """Up to `count` rows, picked the same way every time: sort by qid, then take evenly spaced rows.

    The first and the last row are always taken. Example: 10 rows and 3 examples give the rows at places 0, 4 and 9.
    """
    ordered = sorted(rows, key=_qid_of)
    if count <= 0:
        return []
    if len(ordered) <= count:
        return ordered
    if count == 1:
        return ordered[:1]
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def _qid_of(row) -> str:
    return row["qid"] if isinstance(row, dict) else row.qid


def excerpt(body: str, question: dict, max_words: int = EXCERPT_WORDS) -> str:
    """At most max_words words of a chunk, around the gold value if the chunk writes it, else from its start.

    A word is anything between spaces, so a table's "|" counts as one. Table separator rows ("| --- | --- |") are
    left out. When the gold value is in a table row, the excerpt keeps to that row. "…" marks text cut at either end.
    Example: in the table chunk of "| as cast | 300 |" and "| annealed | 350 |", the excerpt for 350 is
    "…| annealed | 350 |".
    """
    return excerpt_at(body, gold_position(body, question), max_words)


def excerpt_at(body: str, position: int | None, max_words: int = EXCERPT_WORDS) -> str:
    """At most max_words words of a chunk around a place in it, or from its start when the place is None.

    When the place is in a table row, the excerpt keeps to that row.
    """
    words = _words(body)
    if not words:
        return ""
    if position is None:
        pool, first = words, 0
    else:
        line_start = body.rfind("\n", 0, position) + 1
        line_end = body.find("\n", position)
        line_end = len(body) if line_end == -1 else line_end
        is_row = body[line_start:line_end].startswith("|")
        pool = [word for word in words if line_start <= word[0] < line_end] if is_row else words
        index = next(i for i, (start, end) in enumerate(pool) if start <= position < end)
        first = max(0, min(index - (max_words - 1) // 2, len(pool) - max_words))
    chosen = pool[first : first + max_words]
    text = " ".join(body[start:end] for start, end in chosen)
    if chosen[0] != words[0]:
        text = "…" + text
    if chosen[-1] != words[-1]:
        text += "…"
    return text


def _words(body: str) -> list[tuple[int, int]]:
    """Where each word of the text starts and ends, leaving out table separator rows."""
    words, offset = [], 0
    for line in body.split("\n"):
        separator = line.startswith("|") and "-" in line and set(line.strip()) <= set("|-: ")
        if not separator:
            words += [(offset + match.start(), offset + match.end()) for match in re.finditer(r"\S+", line)]
        offset += len(line) + 1
    return words


def gold_position(body: str, question: dict) -> int | None:
    """Where the gold value is written in the text, read as the scorer reads numbers, or None.

    The first number exactly equal to the gold value wins. Failing that, the first number within the D10 tolerance,
    which is what value@k counts. Example: for a gold value of 560, a table with "561" above "560" gives the place of
    the 560. The label numbers (citations, figure and table numbers) are blanked out first, as value@k skips them.
    They are blanked with spaces of the same length, so the positions still point into the original text.
    """
    gold = question.get("gold_value")
    if gold is None:
        return None
    numbers = _numbers_with_places(body)
    exact = [start for start, number in numbers if number == abs(gold)]
    close = [start for start, number in numbers if is_match(number, abs(gold), question["qualifier"])]
    return (exact or close or [None])[0]


def answer_position(body: str, value: float | None) -> int | None:
    """Where the answer's value is first written in the text, exactly as answered, or None.

    This is the scorer's citation check: the number must equal the value, sign ignored, before any unit conversion.
    """
    if value is None:
        return None
    return next((start for start, number in _numbers_with_places(body) if number == abs(value)), None)


def _numbers_with_places(body: str) -> list[tuple[int, float]]:
    """Each number in the text, read as the scorer reads it, with where it starts. Label numbers are blanked."""
    blanked = LABEL.sub(lambda match: re.sub(r"[^\n]", " ", match.group()), body)
    return [(match.start(), read_number(match)) for match in WRITTEN_NUMBER.finditer(blanked)]


# --- Loading and classifying a run ---


@dataclass
class Row:
    """One scored question of the run, with its type and its "why"."""

    question: dict
    answer: dict
    score: dict
    type: str
    why: str | None
    # Failures only: a retrieved chunk that is not a located gold chunk writes the gold value (value_elsewhere).
    value_elsewhere: bool = False

    @property
    def qid(self) -> str:
        return self.question["qid"]

    @property
    def source_type(self) -> str:
        """The source type, with "unanswerable" for an unanswerable question, as score.py groups them."""
        return self.score["source_type"] or "unanswerable"

    @property
    def figure_only(self) -> bool:
        return self.score["figure_only"]

    @property
    def failed(self) -> bool:
        return self.type not in SUCCESS_TYPES


@dataclass
class RunErrors:
    """A classified run: its name and config, the context the rules used, every row of its split, and warnings."""

    name: str
    config: dict
    ctx: RunContext
    rows: list[Row]
    warnings: list[str]

    @property
    def headline(self) -> list[Row]:
        return [row for row in self.rows if not row.figure_only]

    @property
    def figure_only(self) -> list[Row]:
        return [row for row in self.rows if row.figure_only]

    @property
    def failures(self) -> list[Row]:
        return [row for row in self.headline if row.failed]


def analyse(run_dir: Path, data_dir: Path) -> RunErrors:
    """Classify every scored question of the run's split. Stops when the run is not scored, or has no answers."""
    config = _read_json(run_dir / "config.json")
    answers = {line["qid"]: line for line in _read_lines(run_dir / "answers.jsonl")}
    scores_path = run_dir / "scores.jsonl"
    if not scores_path.exists():
        raise SystemExit(
            f"{run_dir} has no scores.jsonl; score it first with: uv run python -m alloy_rag.score --run {run_dir} "
            "--data DIR"
        )
    scores = _read_lines(scores_path)
    if {row["qid"] for row in scores} != set(answers):
        raise SystemExit(f"{scores_path} does not cover the questions of answers.jsonl; score the run again")
    if any("correct" not in row for row in scores):
        raise SystemExit(f"{run_dir} has no answers to classify: it is a retrieval-only run (made without --llm)")
    questions = {record["qid"]: record for record in _read_lines(data_dir / "questions.jsonl")}
    missing = [qid for qid in answers if qid not in questions]
    if missing:
        raise SystemExit(f"{data_dir / 'questions.jsonl'} has no question {', '.join(missing)}; is it the run's data?")

    # The run's own chunks, loaded as score.py loads them: the run's chunking, and no contexts.
    chunks = load_corpus(data_dir, config["args"].get("chunking", "section"))
    ctx = RunContext(config, {chunk.chunk_id: chunk for chunk in chunks})
    split = config["args"]["split"]
    rows = []
    for score_row in scores:
        if score_row["split"] != split:
            continue
        question, answer_row = questions[score_row["qid"]], answers[score_row["qid"]]
        kind = classify(question, answer_row, score_row, ctx)
        why = explain(kind, question, answer_row, score_row, ctx)
        elsewhere = kind not in SUCCESS_TYPES and bool(ctx.value_elsewhere(question, answer_row, score_row))
        rows.append(Row(question, answer_row, score_row, kind, why, elsewhere))
    name = run_dir.name
    warnings = _run_warnings(name, config, data_dir, chunks, scores)
    return RunErrors(name, config, ctx, rows, warnings)


def _run_warnings(name: str, config: dict, data_dir: Path, chunks: list[Chunk], scores: list[dict]) -> list[str]:
    """Warnings for data, a corpus or scores that may not be the run's own, so its types could be wrong."""
    warnings = []
    if config.get("data_sha256") != data_fingerprint(data_dir):
        warnings.append(f"the data files changed since run {name}: its types may not match its answers")
    corpus = config.get("corpus", {})
    if "sha256" in corpus and corpus["sha256"] != corpus_hash(chunks):
        warnings.append(f"run {name} retrieved from another corpus: chunk ids may name other text")
    elif "sha256" not in corpus and corpus.get("chunks") not in (None, len(chunks)):
        warnings.append(f"run {name} retrieved from {corpus['chunks']} chunks, but the corpus now has {len(chunks)}")
    if any("value1" not in row for row in scores):
        warnings.append(f"run {name} was scored by an older score.py; score it again before reading its types")
    return warnings


# --- errors.json ---


def report_json(run: RunErrors) -> dict:
    """errors.json: what the run was, the type of each question, the totals, and the type by source type table."""
    headline, figure_only = run.headline, run.figure_only
    return {
        **_describe(run),
        "rules": FAILURE_TYPES,
        "n_headline": len(headline),
        "n_failures": len(run.failures),
        "totals": _totals(headline),
        "by_source_type": _by_source_type(headline),
        "questions": {row.qid: _entry(row) for row in headline},
        "figure_only": {
            "n": len(figure_only),
            "n_failures": sum(row.failed for row in figure_only),
            "totals": _totals(figure_only),
            "questions": {row.qid: _entry(row) for row in figure_only},
        },
        "warnings": run.warnings,
    }


def _describe(run: RunErrors) -> dict:
    args = run.config["args"]
    return {
        "run": run.name,
        "retriever": run.ctx.retriever,
        "chunking": run.ctx.chunking,
        "k": args["k"],
        "model": run.config.get("model"),
        "split": args["split"],
        "labels": split_labels(args["split"]),
        "closed_book": run.ctx.closed_book,
    }


def _totals(rows: list[Row]) -> dict[str, int]:
    """The number of failures of each type, every type listed in rule order, with 0 for an unused one."""
    return {name: sum(row.type == name for row in rows) for name in FAILURE_TYPES}


def _by_source_type(rows: list[Row]) -> dict[str, dict[str, int]]:
    """For each failure type that has a count, its failures by source type: {type: {source_type: n}}."""
    table = {}
    for name in FAILURE_TYPES:
        of_type = [row.source_type for row in rows if row.type == name]
        if of_type:
            table[name] = {source: of_type.count(source) for source in sorted(set(of_type))}
    return table


def _entry(row: Row) -> dict:
    entry = {"type": row.type, "source_type": row.source_type}
    if row.failed:
        entry |= {"why": row.why, "value_elsewhere_in_retrieved": row.value_elsewhere}
    return entry


# --- errors.md ---


def report_markdown(run: RunErrors, examples: int = DEFAULT_EXAMPLES) -> str:
    """errors.md: the run, the totals, the type by source type table, the rules, examples of each type, and the
    figure-only questions apart."""
    headline, failures = run.headline, run.failures
    answerable = sum(row.question["answerable"] for row in headline)
    figure_failures = sum(row.failed for row in run.figure_only)
    lines = [
        f"# Errors of {run.name}: {_run_label(run)}",
        "",
        (
            f"Split {run.config['args']['split']}. {len(headline)} headline questions ({answerable} answerable, "
            f"{len(headline) - answerable} unanswerable), of which {len(failures)} failed. Figure-only questions are "
            f"apart: {len(run.figure_only)}, of which {figure_failures} failed (last section)."
        ),
        "",
        METHOD_NOTE,
    ]
    silver = silver_lines(run.config["args"]["split"])
    if silver:
        # The silver note comes right after the split line, before the method note.
        lines[3:3] = ["", *silver]
    lines += [f"\n**Warning:** {warning}." for warning in run.warnings]
    if run.ctx.closed_book:
        lines += ["", _closed_book_note()]
    lines += ["", "## Failure types", "", *_totals_table(headline)]
    lines += ["", "## By source type", "", *_source_type_table(headline)]
    lines += ["", "## The rules, in order", ""]
    lines += [f"{i}. `{rule.name}`: {rule.description}" for i, rule in enumerate(RULES, start=1)]
    lines += ["", "## Examples"]
    for rule in RULES:
        rows = [row for row in failures if row.type == rule.name]
        if rows:
            lines += ["", *_type_section(rule, rows, run.ctx, examples)]
    lines += ["", *_figure_only_section(run.figure_only)]
    return "\n".join(lines) + "\n"


def _run_label(run: RunErrors) -> str:
    """The run's settings in a few words: "hybrid, section chunks, k 10, claude-opus-5-5".

    A closed-book run retrieves nothing, so its chunking and k mean nothing: "closed book (no retrieval), <model>".
    """
    model = run.config.get("model") or "no model"
    if run.ctx.closed_book:
        return f"closed book (no retrieval), {model}"
    return f"{run.ctx.retriever}, {run.ctx.chunking} chunks, k {run.config['args']['k']}, {model}"


def _closed_book_note() -> str:
    rules = ", ".join(VALUE_RULES)
    return (
        f"**Closed-book run.** Nothing was retrieved, so the rules that need the gold value in a retrieved chunk "
        f'({rules}) cannot apply. A "not found" is gave_up_answer_not_retrieved, and a wrong value that no earlier '
        "rule explains is search_missed_unlocated: the run retrieved nothing to locate the value in, even where the "
        "scorer can locate a gold chunk in the corpus. The excerpts still show the located gold chunk, marked "
        '"not retrieved".'
    )


def _totals_table(headline: list[Row]) -> list[str]:
    failures = [row for row in headline if row.failed]
    rows = [[name, str(n), _share(n, len(failures)), _share(n, len(headline))] for name, n in _totals(headline).items()]
    rows.append(
        ["all failures", str(len(failures)), _share(len(failures), len(failures)), _share(len(failures), len(headline))]
    )
    return _markdown_table(["type", "count", "% of failures", "% of headline"], rows)


def _source_type_table(headline: list[Row]) -> list[str]:
    """Failure types down, source types across, with the number of headline questions of each source type on top."""
    sources = sorted({row.source_type for row in headline})
    failures = [row for row in headline if row.failed]

    def counts(rows: list[Row]) -> list[str]:
        return [*(str(sum(row.source_type == source for row in rows)) for source in sources), str(len(rows))]

    table = [["headline questions", *counts(headline)]]
    table += [[name, *counts([row for row in failures if row.type == name])] for name in _by_source_type(headline)]
    table.append(["all failures", *counts(failures)])
    return _markdown_table(["type", *sources, "total"], table)


def _type_section(rule: Rule, rows: list[Row], ctx: RunContext, examples: int) -> list[str]:
    """One type's heading, its rule, and its examples. The "other" type lists every row, since it should be rare."""
    picked = sorted(rows, key=_qid_of) if rule.name == "other" else pick_examples(rows, examples)
    if rule.name == "other":
        intro = f"Every row ({len(rows)}):"
    elif len(picked) == len(rows):
        intro = f"All {len(rows)}:"
    else:
        intro = f"{len(picked)} of {len(rows)}, sorted by qid and evenly spaced:"
    lines = [f"### {rule.name} ({len(rows)})", "", f"Rule: {rule.description}", "", intro]
    for row in picked:
        lines += ["", *_example(row, ctx)]
    return lines


def _example(row: Row, ctx: RunContext) -> list[str]:
    question, answer_row = row.question, row.answer
    lines = [
        f"#### {row.qid} · {row.source_type}",
        "",
        f"**Question:** {question['question']}",
        "",
        f"- Gold: {_show_gold(question)}",
        f"- Answer: {_show_full_answer(row)}",
    ]
    if row.type == "wrong_state":
        sibling = matched_sibling(question, answer_row)
        if sibling is not None:
            lines.append(f"- Sibling it matched: {_show_sibling(question, sibling)}")
    lines += [
        f"- Cited chunks: {show_ids(answer_row['cited_chunk_ids'])}",
        excerpt_line(question, answer_row, row.score, ctx),
        f"- Why: {row.why}.",
    ]
    return lines


def _show_gold(question: dict) -> str:
    if not question["answerable"]:
        return "none: the paper does not report this value"
    approximate = " (approximate)" if question["qualifier"] == "APPROXIMATE" else ""
    return f"{show_number(question['gold_value'])} {question['gold_unit']}{approximate}"


def _show_full_answer(row: Row) -> str:
    if row.score["refusal"]:
        return "none (refused)"
    if row.score["error"]:
        return "none (the answer step failed)"
    if row.score["abstained"]:
        given = "" if row.answer["value"] is None else f", with the value {show_answer(row.answer)}"
        return f'"not found"{given}'
    return show_answer(row.answer)


def _show_sibling(question: dict, sibling: dict) -> str:
    """The sibling's value and how its state differs from the question's.

    Example: '840 MPa, with "directional solidification" where the question has "casting"'. The full process
    text is long, and the steps both share say nothing, so only the difference is shown.
    """
    theirs, ours = state_difference(question, sibling)
    value = f"{show_number(sibling['value'])} {sibling['unit']}"
    if theirs == ours:
        return f"{value}, in the same described state as the question"
    return f'{value}, with "{theirs}" where the question has "{ours}"'


def excerpt_line(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> str:
    """The "- Excerpt" line of an example: which chunk it is from, why that chunk, where in it, and the words.

    Example: '- Excerpt from p::0014 (first cited chunk, rank 4, around the answer value): "…| 700 °C | 560 ± 27 |…"'.
    excerpt_source says which chunk. The excerpt centres on the answer value when it is from the cited chunk and
    that chunk writes the value, else on the gold value, else it starts at the start of the chunk.
    """
    source = excerpt_source(question, answer_row, score_row, ctx)
    if source is None:
        return "- Excerpt: none, nothing was retrieved and no gold chunk was located"
    chunk_id, label, answer_value = source
    chunk = ctx.chunks_by_id.get(chunk_id)
    if chunk is None:
        return f"- Excerpt: none, {chunk_id} is not in the corpus loaded now"
    position, centre = answer_position(chunk.body, answer_value), "around the answer value"
    if position is None:
        position, centre = gold_position(chunk.body, question), "around the gold value"
    if position is None:
        centre = "from the start"
    return f'- Excerpt from {chunk_id} ({label}, {centre}): "{excerpt_at(chunk.body, position)}"'


def excerpt_source(question: dict, answer_row: dict, score_row: dict, ctx: RunContext) -> tuple | None:
    """The chunk an example's excerpt comes from, its label, and the answer value to centre on (or None).

    The choice is the same every time:
    1. The model gave a value and cited chunks: the first cited chunk, which shows where the answer came from.
    2. Else, when a gold chunk was located: a located gold chunk. That is the first retrieved one if there is one,
       else the first located gold chunk that writes the value, else the first located gold chunk.
       The label says whether it was retrieved, so a "not found" shows what the search missed.
    3. Else, a retrieved chunk of the gold paper that writes the gold value (no gold chunk was located).
    4. Else, the top retrieved chunk. 5. Else nothing: a closed-book run with no located gold chunk.
    """
    retrieved, cited = answer_row["retrieved_chunk_ids"], answer_row["cited_chunk_ids"]
    if answer_row["value"] is not None and not score_row["abstained"] and cited:
        where = f"rank {rank(answer_row, cited[0])}" if cited[0] in retrieved else "not retrieved"
        return cited[0], f"first cited chunk, {where}", answer_row["value"]
    holders = ctx.value_chunks(question, answer_row, score_row)
    gold_ids = score_row["gold_chunk_ids"]
    if gold_ids:
        writers = [chunk_id for chunk_id in gold_ids if holds_gold_value(question, chunk_id, ctx.chunks_by_id)]
        chunk_id = (holders or writers or gold_ids)[0]
        where = f"retrieved at rank {rank(answer_row, chunk_id)}" if chunk_id in retrieved else "not retrieved"
        return chunk_id, f"located gold chunk, {where}", None
    if holders:
        return holders[0], f"gold-paper chunk at rank {rank(answer_row, holders[0])}, no gold chunk was located", None
    if retrieved:
        return retrieved[0], "top retrieved chunk, no gold chunk was located", None
    return None


def _figure_only_section(rows: list[Row]) -> list[str]:
    failed = sorted((row for row in rows if row.failed), key=_qid_of)
    lines = [
        "## Figure-only questions (not in the headline)",
        "",
        (
            "A value that only a plot shows cannot be read from text (spec §7.2), so these questions are never in "
            f"the counts above. {len(rows)} questions, {len(failed)} failed."
        ),
    ]
    if failed:
        rows_out = [[row.qid, row.type, row.why or ""] for row in failed]
        lines += ["", *_markdown_table(["qid", "type", "why"], rows_out)]
    return lines


def _share(part: int, whole: int) -> str:
    return "-" if whole == 0 else f"{part / whole:.1%}"


def _markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    return [line(header), line(["---"] * len(header)), *(line(row) for row in rows)]


# --- What the command line prints ---


def summary_text(run: RunErrors) -> str:
    """The totals as a plain text table, for the terminal."""
    headline, failures = run.headline, run.failures
    totals = _totals(headline)
    rows = [[name, str(n), _share(n, len(failures)), _share(n, len(headline))] for name, n in totals.items()]
    rows.append(
        ["all failures", str(len(failures)), _share(len(failures), len(failures)), _share(len(failures), len(headline))]
    )
    figure_failures = sum(row.failed for row in run.figure_only)
    lines = [
        f"errors of {run.name}: {_run_label(run)}",
        (
            f"{len(headline)} headline questions, {len(failures)} failed; figure-only apart: "
            f"{len(run.figure_only)}, {figure_failures} failed"
        ),
        *silver_lines(run.config["args"]["split"]),
        "",
        *_text_table(["type", "count", "% of failures", "% of headline"], rows),
    ]
    return "\n".join(lines + _loud(run.warnings))


def compare_text(run_a: RunErrors, run_b: RunErrors) -> str:
    """For each type, its count in A and in B and B minus A, then the questions that moved between types.

    Only the headline questions both runs contain are compared, so the counts may differ from each run's own report.
    """
    types_a = {row.qid: row.type for row in run_a.headline}
    types_b = {row.qid: row.type for row in run_b.headline}
    shared = sorted(types_a.keys() & types_b.keys())
    dropped = len(types_a.keys() ^ types_b.keys())
    intro = (
        f"Error types, {run_b.name} (B) minus {run_a.name} (A): {len(shared)} shared headline questions, "
        f"{dropped} dropped (in one run only)"
    )
    rows = []
    for name in ALL_TYPES:
        a, b = sum(types_a[qid] == name for qid in shared), sum(types_b[qid] == name for qid in shared)
        rows.append([name, str(a), str(b), f"{b - a:+d}"])
    fail_a = sum(types_a[qid] not in SUCCESS_TYPES for qid in shared)
    fail_b = sum(types_b[qid] not in SUCCESS_TYPES for qid in shared)
    rows.append(["failures", str(fail_a), str(fail_b), f"{fail_b - fail_a:+d}"])

    moves: dict[tuple[str, str], list[str]] = {}
    for qid in shared:
        if types_a[qid] != types_b[qid]:
            moves.setdefault((types_a[qid], types_b[qid]), []).append(qid)
    lines = [intro, "", *_text_table(["type", run_a.name, run_b.name, "B - A"], rows), ""]
    if moves:
        moved = sum(len(qids) for qids in moves.values())
        lines.append(f"Moved between types (A -> B): {moved} questions")
        for (before, after), qids in sorted(moves.items(), key=lambda item: _move_order(item[0])):
            lines.append(f"  {before} -> {after} ({len(qids)}): {', '.join(qids)}")
    else:
        lines.append("No question moved between types.")
    return "\n".join(lines + _loud(run_a.warnings + run_b.warnings))


def _move_order(move: tuple[str, str]) -> tuple[int, int]:
    return ALL_TYPES.index(move[0]), ALL_TYPES.index(move[1])


def _text_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Lines of a plain text table, each column as wide as its widest cell."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in [header, *rows]]


def _loud(warnings: list[str]) -> list[str]:
    return ["", *(f"!!! WARNING: {warning} !!!" for warning in warnings)] if warnings else []


# --- The command line ---


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compare:
        run_a, run_b = (analyse(run_dir, args.data) for run_dir in args.compare)
        print(compare_text(run_a, run_b))
        return
    run = analyse(args.run, args.data)
    json_path, markdown_path = args.run / "errors.json", args.run / "errors.md"
    json_path.write_text(json.dumps(report_json(run), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(report_markdown(run, args.examples), encoding="utf-8")
    print(summary_text(run))
    print(f"\nwrote {json_path} and {markdown_path}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="the scored run folder to classify")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("A", "B"), help="two scored runs: print B minus A")
    parser.add_argument("--data", type=Path, required=True, help="folder with papers/ and questions.jsonl")
    parser.add_argument("--examples", type=int, default=DEFAULT_EXAMPLES, help="examples per type in errors.md")
    args = parser.parse_args(argv)
    if args.examples < 0:
        parser.error("--examples must be 0 or more")
    return args


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
