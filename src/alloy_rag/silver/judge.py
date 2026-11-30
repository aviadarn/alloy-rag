"""The judge check of the silver answer gate: a second GPT-6.2-Astra session that is given the gold answer.

The blind check (check.py) asks GPT for the value without the answer. The judge is a separate, fresh session that
gets the paper, the question **and** the gold value, and answers the three questions of the 50-question check of
RESULTS.md section 7: does the paper report this value for exactly this alloy, process and condition; could a
careful reader reach a sibling value instead (another state, statistic or condition of the same alloy); does
anything in the wording change the answer. An answerable question passes on yes, no, no. An unanswerable question
was written to have no answer, so the judge is asked only whether the paper reports a value for exactly this
question, and it passes on no.

The judge uses the same Codex runner, the same resume rule and the same error rule as the blind check: a Codex
failure is an error line that is asked again, never a failed question, and a line counts only for the exact question
text, gold value and unit it judged (check.is_finished_check).
"""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

from alloy_rag.silver.check import (
    CODEX_REASONING,
    WORKERS,
    CheckError,
    Runner,
    codex_runner,
    question_sha256,
    run_pool,
    unfinished_questions,
)
from alloy_rag.silver.ledger import read_jsonl, silver_path
from alloy_rag.silver.pool import candidate_text
from alloy_rag.silver.questions import QUESTIONS_FILE

JUDGE_FILE = "judge.jsonl"
JUDGE_KEYS = ("reported_exactly", "sibling_risk", "wording_changes_answer")
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {**{key: {"type": "boolean"} for key in JUDGE_KEYS}, "note": {"type": "string"}},
    "required": [*JUDGE_KEYS, "note"],
    "additionalProperties": False,
}
_NO_TOOLS = (
    "- Answer only from the paper text in this prompt. Do not run commands, and do not read or search any files."
)


def _gold_answer_text(question: dict) -> str:
    """The gold answer as the judge reads it, for example "400 megapascal" or "about 1.5 gigapascal (approximate)"."""
    value = f"{question['gold_value']:g} {question['gold_unit']}"
    if (question.get("qualifier") or "").upper().startswith("APPROX"):
        return f"about {value} (approximate)"
    return value


def build_judge_prompt(paper_text: str, question: dict) -> str:
    """The whole judge prompt: the rules, the paper, the question, and for an answerable question its gold answer.

    Worked example: for "What is the yield strength of the as-cast CoCrFeNi?" with the gold answer 400 megapascal,
    the judge reads the paper and says whether the paper reports 400 MPa for exactly that alloy and state, whether a
    reader could take another value of the same alloy by mistake, and whether the wording changes the answer.
    """
    if question["answerable"]:
        task = [
            "Below is one scientific paper about alloys, one question about it, and the answer that was written for it.",
            "Judge the answer from the paper only, and set three fields:",
            (
                "- reported_exactly: true if the paper reports this value for exactly the alloy, process and condition that"
                " the question names."
            ),
            (
                "- sibling_risk: true if a careful reader of the paper could reach a different value of the same alloy"
                " instead (another processing state, statistic or test condition), because the question does not tell"
                " them apart."
            ),
            (
                "- wording_changes_answer: true if anything in the question is worded so that the right answer would be a"
                " different value."
            ),
            '- In "note", say in one short sentence why.',
        ]
        answer = ["", "ANSWER", "======", _gold_answer_text(question)]
    else:
        task = [
            "Below is one scientific paper about alloys and one question about it.",
            "The question was written to have no answer in this paper.",
            (
                "- reported_exactly: true if the paper does report a value for exactly what the question asks (the same"
                " alloy, process, condition and property), so the question does have an answer after all."
            ),
            "- Set sibling_risk and wording_changes_answer to false.",
            '- In "note", say in one short sentence why.',
        ]
        answer = []
    return "\n".join(
        [*task, _NO_TOOLS, "", "PAPER", "=====", paper_text, "", "QUESTION", "========", question["question"], *answer]
    )


def validate_judgement(judgement: object) -> dict:
    """Return the judgement when it fits JUDGE_SCHEMA, else raise CheckError."""
    if not isinstance(judgement, dict):
        raise CheckError(f"the judgement is not a JSON object: {judgement!r}")
    if set(judgement) != set(JUDGE_SCHEMA["properties"]):
        raise CheckError(
            f"the judgement has the keys {sorted(judgement)}, expected {sorted(JUDGE_SCHEMA['properties'])}"
        )
    for key in JUDGE_KEYS:
        if not isinstance(judgement[key], bool):
            raise CheckError(f"{key} is not true or false: {judgement[key]!r}")
    if not isinstance(judgement["note"], str):
        raise CheckError(f"note is not a string: {judgement['note']!r}")
    return judgement


def judge_verdict(question: dict, judgement: dict) -> tuple[bool, str]:
    """Decide whether the judgement passes. Returns (passed, reason).

    Worked examples: an answerable question with (true, false, false) passes; with sibling_risk true it fails with
    "a reader could reach a sibling value". An unanswerable question passes only when reported_exactly is false.
    """
    if not question["answerable"]:
        if judgement["reported_exactly"]:
            return False, "the judge found the value of an unanswerable question in the paper"
        return True, "the judge found no value"
    if not judgement["reported_exactly"]:
        return False, "the judge did not find this value for exactly this alloy, process and condition"
    if judgement["sibling_risk"]:
        return False, "a reader could reach a sibling value"
    if judgement["wording_changes_answer"]:
        return False, "the wording changes the answer"
    return True, "the judge confirmed the value"


def _judge_one(question: dict, paper_text: str, runner: Runner) -> dict:
    """Judge one question and return its line. A runner failure is an error line, asked again on the next run."""
    started = time.monotonic()
    line = {
        "qid": question["qid"],
        "paper_id": question["paper_id"],
        "question_sha256": question_sha256(question["question"]),
        "answerable": question["answerable"],
        "gold_value": question.get("gold_value"),
        "gold_unit": question.get("gold_unit"),
        "qualifier": question.get("qualifier"),
        **dict.fromkeys(JUDGE_KEYS),
        "note": None,
        "passed": None,
        "reason": None,
        "seconds": 0.0,
        "usage": None,
        "error": None,
    }
    try:
        raw = runner(build_judge_prompt(paper_text, question), JUDGE_SCHEMA)
        line["usage"] = raw.pop("_usage", None) if isinstance(raw, dict) else None
        judgement = validate_judgement(raw)
    except Exception as error:  # noqa: BLE001 - a Codex fault is recorded and retried later, never a failed question.
        line["error"] = f"{type(error).__name__}: {error}"
    else:
        line.update({key: judgement[key] for key in (*JUDGE_KEYS, "note")})
        line["passed"], line["reason"] = judge_verdict(question, judgement)
    line["seconds"] = round(time.monotonic() - started, 2)
    return line


def run_judge(
    data_dir: Path,
    runner: Runner,
    workers: int = WORKERS,
    limit: int | None = None,
    *,
    questions: list[dict] | None = None,
    judge_path: Path | None = None,
    text_of: Callable[[str], str] | None = None,
    only: set[str] | None = None,
    should_stop: Callable[[dict], bool] | None = None,
) -> dict:
    """Judge the questions of the eligible papers that have no finished judge line yet. Returns the run's counts.

    The defaults are the test2 questions, the candidate texts and silver/judge.jsonl; the answer gate passes its own.
    """
    if questions is None:
        questions = read_jsonl(silver_path(data_dir, QUESTIONS_FILE))
    judge_path = judge_path or silver_path(data_dir, JUDGE_FILE)
    text_of = text_of or (lambda paper_id: candidate_text(data_dir, paper_id))
    todo = unfinished_questions(questions, read_jsonl(judge_path), limit, only)
    texts = {paper_id: text_of(paper_id) for paper_id in dict.fromkeys(q["paper_id"] for q in todo)}
    return run_pool(todo, lambda q: _judge_one(q, texts[q["paper_id"]], runner), judge_path, workers, should_stop)


def codex_judge_runner(reasoning: str = CODEX_REASONING) -> Runner:
    """The real runner: codex_runner with the judge's own schema check."""

    def runner(prompt: str, schema: dict) -> dict:
        return codex_runner(prompt, schema, reasoning=reasoning, validate=validate_judgement)

    return runner


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Silver: the judge check of the test2 questions (GPT-6.2-Astra).")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--limit", type=int, default=None, help="judge at most N questions in this run")
    parser.add_argument("--reasoning", default=CODEX_REASONING)
    args = parser.parse_args(argv)
    result = run_judge(args.data, codex_judge_runner(args.reasoning), args.workers, args.limit)
    for paper_id, counts in sorted(result["by_paper"].items()):
        print(f"{paper_id}: {counts['passed']} passed, {counts['failed']} failed, {counts['errors']} errors")
    print(f"total: {result['passed']} passed, {result['failed']} failed, {result['errors']} errors")


if __name__ == "__main__":
    main()
