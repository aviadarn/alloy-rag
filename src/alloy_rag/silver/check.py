"""Step 4 of the silver pipeline: an independent, blind check of every test2 question.

GPT-6.2-Astra, run through the Codex CLI, is given the whole paper and the question. It is never given the gold
value, a unit hint, the qualifier or any other question. It answers with a value and a unit, or with "not_found".
The project's own scorer (units.to_gold_unit and scoring.is_match) then decides whether that answer matches the
silver gold value.

This check alone decides which questions are kept. No RAG row and no agent row takes part, because the system under
test must never decide what is gold (the anti-goal of the whole silver build).

A Codex failure (a non-zero exit, a timeout, a missing or unreadable output, an answer that does not fit the schema)
is not a failed question. It is written as a line with passed null and the error text, and the question is asked
again on the next run. Only the main thread writes check.jsonl, so the lines never mix.

A verdict belongs to the exact question it checked (ruling R23). Each line holds question_sha256, the sha256 of the
question text that GPT got, and the gold_value and gold_unit it was judged against. A line counts as a finished check
of a question only when its error is null and these three match the question as it is now (is_finished_check). So
when the questions step words a question again, or a new extraction changes its gold value, the question is asked
again, and promote treats the old line as pending.
"""

import argparse
import hashlib
import json
import queue
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from alloy_rag.answer import VALUE_RULES
from alloy_rag.scoring import is_match
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path
from alloy_rag.silver.pool import candidate_text
from alloy_rag.silver.questions import QUESTIONS_FILE, eligible_papers
from alloy_rag.units import to_gold_unit

CODEX_MODEL = "gpt-6.2-astra"
CODEX_REASONING = "max"
WORKERS = 5
TIMEOUT_S = 1800
CHECK_FILE = "check.jsonl"
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "null"]},
        "unit": {"type": ["string", "null"]},
        "not_found": {"type": "boolean"},
        "where": {"type": "string"},
    },
    "required": ["value", "unit", "not_found", "where"],
    "additionalProperties": False,
}

# A runner takes the prompt and the answer schema and returns the answer dict. Tests pass a fake one.
Runner = Callable[[str, dict], dict]


class CheckError(Exception):
    """Codex could not give a usable answer. The question is not failed; it is asked again on the next run."""


def codex_command(work_dir: Path, schema_path: Path, out_path: Path, reasoning: str = CODEX_REASONING) -> list[str]:
    """The Codex command line. The prompt is read from stdin (the final "-"), the sandbox is read-only and the session
    is ephemeral. The work folder is empty and writes are blocked. Reads elsewhere on disk are still possible, so the
    prompt itself forbids running commands and reading files."""
    return [
        "codex", "exec", "-m", CODEX_MODEL,
        "-c", f'model_reasoning_effort="{reasoning}"',
        "-s", "read-only", "--ephemeral", "--skip-git-repo-check", "--json",
        "-C", str(work_dir),
        "--output-schema", str(schema_path),
        "-o", str(out_path),
        "-",
    ]  # fmt: skip


def validate_answer(answer: object) -> dict:
    """Return the answer when it fits ANSWER_SCHEMA, else raise CheckError. A bool is not a number here."""
    if not isinstance(answer, dict):
        raise CheckError(f"the answer is not a JSON object: {answer!r}")
    properties = ANSWER_SCHEMA["properties"]
    if set(answer) != set(properties):
        raise CheckError(f"the answer has the keys {sorted(answer)}, expected {sorted(properties)}")
    value, unit, not_found, where = (answer[k] for k in ("value", "unit", "not_found", "where"))
    if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
        raise CheckError(f"value is not a number or null: {value!r}")
    if unit is not None and not isinstance(unit, str):
        raise CheckError(f"unit is not a string or null: {unit!r}")
    if not isinstance(not_found, bool):
        raise CheckError(f"not_found is not true or false: {not_found!r}")
    if not isinstance(where, str):
        raise CheckError(f"where is not a string: {where!r}")
    return answer


USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
# The OpenAI price of GPT-6.2-Astra in US dollars per million tokens, as the third-party pages and the indexed OpenAI
# page give it on 2026-11-30 (Standard tier: $8 input, $0.40 cached input, $40 output). It may be half of that, so a
# budget that uses it stops early rather than late. Reasoning tokens are part of the output tokens.
USD_PER_MILLION = {"input": 8.0, "cached_input": 0.40, "output": 40.0}


def openai_cost(usage: dict) -> float:
    """The cost in US dollars of a token usage, with the cached part of the input at the cached price.

    Worked example: 1 M input of which 0.5 M cached, and 0.1 M output, cost 0.5 x 8 + 0.5 x 0.40 + 0.1 x 40 = $8.20.
    """
    cached = usage.get("cached_input_tokens", 0)
    fresh = usage.get("input_tokens", 0) - cached
    return (
        fresh * USD_PER_MILLION["input"]
        + cached * USD_PER_MILLION["cached_input"]
        + usage.get("output_tokens", 0) * USD_PER_MILLION["output"]
    ) / 1_000_000


def openai_spent(paths: list[Path]) -> float:
    """The recorded OpenAI cost of every line in these check files; a line without usage counts nothing."""
    return sum(openai_cost(line.get("usage") or {}) for path in paths for line in read_jsonl(path))


def usage_from_events(stdout: str) -> dict | None:
    """The token usage of one Codex call, read from the JSON events that `codex exec --json` prints.

    It keeps the last dict in any event that has both input_tokens and output_tokens, with the counts of USAGE_KEYS
    that it holds. Worked example: a "turn.completed" event with {"input_tokens": 21000, "cached_input_tokens": 18000,
    "output_tokens": 9000} gives exactly that dict. None when no event holds a usage, so a missing count is never 0.
    """
    found = None

    def search(node) -> None:
        nonlocal found
        if isinstance(node, dict):
            if "input_tokens" in node and "output_tokens" in node:
                found = {key: int(node[key]) for key in USAGE_KEYS if isinstance(node.get(key), int | float)}
            for value in node.values():
                search(value)
        elif isinstance(node, list):
            for value in node:
                search(value)

    for line in (stdout or "").splitlines():
        try:
            search(json.loads(line))
        except json.JSONDecodeError:
            continue
    return found


def add_usage(total: dict, usage: dict | None) -> None:
    """Add one call's usage into a running total, in place."""
    for key, value in (usage or {}).items():
        total[key] = total.get(key, 0) + value


def codex_runner(
    prompt: str,
    schema: dict,
    reasoning: str = CODEX_REASONING,
    timeout_s: int = TIMEOUT_S,
    validate: Callable[[object], dict] = validate_answer,
) -> dict:
    """Ask Codex one question in a fresh, empty folder, and return its answer.

    The prompt goes on stdin. The work folder (-C) stays empty and writes are blocked. Reads elsewhere are possible,
    so the prompt forbids them. The schema and the output file live in a second folder. Both folders are removed
    afterwards. validate checks the answer against its schema and raises CheckError when it does not fit: the blind
    check uses validate_answer, and the judge check passes its own validate_judgement.
    """
    with (
        tempfile.TemporaryDirectory(prefix="codex-work-") as work,
        tempfile.TemporaryDirectory(prefix="codex-io-") as io,
    ):
        schema_path = Path(io) / "schema.json"
        out_path = Path(io) / "answer.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        command = codex_command(Path(work), schema_path, out_path, reasoning)
        try:
            done = subprocess.run(command, check=False, input=prompt, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as error:
            raise CheckError(f"codex timed out after {timeout_s} seconds") from error
        except OSError as error:
            raise CheckError(f"codex could not be started: {error}") from error
        if done.returncode != 0:
            raise CheckError(f"codex exited with code {done.returncode}: {(done.stderr or '').strip()[-500:]}")
        if not out_path.exists():
            raise CheckError("codex wrote no output file")
        try:
            answer = json.loads(out_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise CheckError(f"codex output is not JSON: {error}") from error
    result = dict(validate(answer))
    usage = usage_from_events(done.stdout)
    if usage is not None:
        # Under a private key: the checks pop it before they validate the answer, and record it on the line.
        result["_usage"] = usage
    return result


def question_sha256(question_text: str) -> str:
    """The sha256 of a question text, in hex. It is the text that build_check_prompt puts last in the prompt."""
    return hashlib.sha256(question_text.encode("utf-8")).hexdigest()


def is_finished_check(line: dict, question: dict) -> bool:
    """True when the check line is a finished check of this question as it is now (ruling R23).

    The line must have no error, and its question_sha256, gold_value and gold_unit must equal those of the question.
    Worked examples: a line for "What is the yield strength of X?" does not count once the question reads "What
    yield strength did X reach?", nor once the gold value moves from 400 to 410. A line written before
    question_sha256 existed has none, so it does not count either.
    """
    return (
        line.get("error") is None
        and line.get("question_sha256") == question_sha256(question["question"])
        and line.get("gold_value") == question.get("gold_value")
        and line.get("gold_unit") == question.get("gold_unit")
    )


def build_check_prompt(paper_text: str, question: str) -> str:
    """The whole prompt: the paper, the question, the value rules and the not_found rule. Nothing else.

    It never holds the gold value, a unit hint, the qualifier or any other question of the paper.
    """
    return "\n".join(
        [
            "Below is one scientific paper about alloys, and one question about a value that the paper may report.",
            "Answer from the paper only.",
            *VALUE_RULES,
            "- If the paper does not give this value, set not_found to true, and value and unit to null.",
            "- Answer only from the paper text in this prompt. Do not run commands, and do not read or search any files.",
            '- In "where", say in a few words where in the paper you found the value (a table, a figure or a sentence).',
            "",
            "PAPER",
            "=====",
            paper_text,
            "",
            "QUESTION",
            "========",
            question,
        ]
    )


def verdict(question: dict, answer: dict) -> tuple[bool, str]:
    """Decide whether GPT's answer passes. Returns (passed, reason).

    An answerable question passes when GPT found a value and, converted into the gold unit, it matches the gold value
    under is_match. Worked example: gold 400 megapascal (EXACT), GPT says 0.4 GPa, which converts to 400 and passes.
    An answerable question also fails when GPT says not_found is false but gives no value.
    An unanswerable question passes only when GPT says not_found.
    """
    if not question["answerable"]:
        if answer["not_found"]:
            return True, "GPT found no value"
        return False, "GPT gave a value to an unanswerable question"
    if answer["not_found"] or answer["value"] is None:
        return False, "GPT found no value"
    converted, _flags = to_gold_unit(answer["value"], answer["unit"], question["gold_unit"])
    if converted is None:
        return False, "GPT's unit cannot be converted"
    gold, unit = question["gold_value"], question["gold_unit"]
    if is_match(converted, gold, question["qualifier"]):
        return True, "matches the gold value"
    return False, f"GPT answered {converted:g} {unit}; gold {gold:g} {unit}"


def _check_one(question: dict, paper_text: str, runner: Runner) -> dict:
    """Run one question and return its check line (without the error handling of the pool)."""
    started = time.monotonic()
    line = {
        "qid": question["qid"],
        "paper_id": question["paper_id"],
        "question_sha256": question_sha256(question["question"]),
        "answerable": question["answerable"],
        "gold_value": question.get("gold_value"),
        "gold_unit": question.get("gold_unit"),
        "qualifier": question.get("qualifier"),
        "value": None,
        "unit": None,
        "not_found": None,
        "where": None,
        "passed": None,
        "reason": None,
        "seconds": 0.0,
        "usage": None,
        "error": None,
    }
    try:
        raw = runner(build_check_prompt(paper_text, question["question"]), ANSWER_SCHEMA)
        line["usage"] = raw.pop("_usage", None) if isinstance(raw, dict) else None
        answer = validate_answer(raw)
    except Exception as error:  # noqa: BLE001 - a Codex fault is recorded and retried later, never a failed question.
        line["error"] = f"{type(error).__name__}: {error}"
    else:
        # Outside the try on purpose: a bug in our own verdict code must raise loudly, not become a retry line.
        line.update({k: answer[k] for k in ("value", "unit", "not_found", "where")})
        line["passed"], line["reason"] = verdict(question, answer)
    line["seconds"] = round(time.monotonic() - started, 2)
    return line


def unfinished_questions(
    questions: list[dict], lines: list[dict], limit: int | None = None, only: set[str] | None = None
) -> list[dict]:
    """The questions of the eligible papers that no line finished yet, in file order, at most limit of them.

    Eligibility is counted on all the questions given, and only then does only (a set of qids, or None for all)
    narrow the list. So asking two questions of a paper with five answerable ones still asks them: the paper stays
    eligible. The answer gate uses only to skip questions that an earlier check already failed.

    A finished line is one that is_finished_check accepts for the question as it is now: its error is null, and it
    checked this question text against this gold value and unit. Any other line does not count, so that question is
    asked again. Worked example: q1 has an error line, q2 a finished one, so only q1 is returned.
    """
    papers = eligible_papers(questions)
    lines_by_qid: dict[str, list[dict]] = {}
    for line in lines:
        lines_by_qid.setdefault(line["qid"], []).append(line)

    def done(question: dict) -> bool:
        return any(is_finished_check(line, question) for line in lines_by_qid.get(question["qid"], []))

    todo = [q for q in questions if q["paper_id"] in papers and not done(q) and (only is None or q["qid"] in only)]
    return todo if limit is None else todo[:limit]


def run_pool(
    todo: list[dict],
    ask: Callable[[dict], dict],
    out_path: Path,
    workers: int,
    should_stop: Callable[[dict], bool] | None = None,
) -> dict:
    """Ask every question of todo, one paper per worker, and append each line to out_path from the main thread only.

    The questions of one paper are asked one after another by one worker, and different papers run at the same
    time. Every prompt of a paper starts with the same rules and the same paper text, so each call after the first
    can reuse what OpenAI cached from the call before it, which costs about a twentieth of fresh input. Worked
    example: 3 papers of 10 questions and 5 workers run the 3 papers at once, each paper's 10 calls in a row.

    ask turns one question into its line, whose "passed" is True, False or None (None is a Codex error, asked again
    on the next run). should_stop gets the running result after each line; when it says True, no further question
    starts and result["stopped"] is "budget". Returns {"asked", "passed", "failed", "errors", "by_paper", "usage",
    "stopped"}. The blind check and the judge check both use it, so both keep the same rules.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"asked": len(todo), "passed": 0, "failed": 0, "errors": 0, "by_paper": {}, "usage": {}, "stopped": ""}
    by_paper: dict[str, list[dict]] = {}
    for question in todo:
        by_paper.setdefault(question["paper_id"], []).append(question)
    lines: queue.Queue = queue.Queue()
    stop = threading.Event()  # no further question starts
    abort = threading.Event()  # the main thread has failed: a waiting worker gives up at once

    def work(questions: list[dict]) -> None:
        # A worker hands each line to the main thread and waits until it is written and the budget checked, so a
        # stop takes effect before the worker's next call, and at most one call per worker is ever in flight.
        for question in questions:
            if stop.is_set():
                return
            written = threading.Event()
            lines.put((ask(question), written))
            while not written.wait(timeout=0.1):
                if abort.is_set():
                    return

    if should_stop is not None and todo and should_stop(result):
        result["stopped"] = "budget"  # the budget was spent before this run, so no question starts
        return result
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = [pool.submit(work, questions) for questions in by_paper.values()]
        while True:
            try:
                line, written = lines.get(timeout=0.05)
            except queue.Empty:
                for future in futures:
                    if future.done() and future.exception() is not None:
                        raise future.exception()
                if all(future.done() for future in futures) and lines.empty():
                    break
                continue
            append_jsonl(out_path, line)
            add_usage(result["usage"], line.get("usage"))
            key = "errors" if line["passed"] is None else ("passed" if line["passed"] else "failed")
            result[key] += 1
            result["by_paper"].setdefault(line["paper_id"], Counter())[key] += 1
            if should_stop is not None and not stop.is_set() and should_stop(result):
                stop.set()
                result["stopped"] = "budget"
            written.set()
    finally:
        # On a stop, Ctrl-C or an exception, no further question starts. One that is already running may finish.
        stop.set()
        abort.set()
        pool.shutdown(wait=False, cancel_futures=True)
    return result


def run_checks(
    data_dir: Path,
    runner: Runner,
    workers: int = WORKERS,
    limit: int | None = None,
    *,
    questions: list[dict] | None = None,
    check_path: Path | None = None,
    text_of: Callable[[str], str] | None = None,
    only: set[str] | None = None,
    should_stop: Callable[[dict], bool] | None = None,
) -> dict:
    """Check the questions of the eligible papers that have no finished line yet. Returns the counts of this run.

    By default it checks the test2 questions (silver/questions.jsonl) against the candidate texts and writes
    silver/check.jsonl. The answer gate passes its own gold-paper questions, its own check file and a text_of that
    reads papers/gold/, so its lines never mix with the test2 ones. See unfinished_questions for the resume rule and
    run_pool for the threads.
    """
    if questions is None:
        questions = read_jsonl(silver_path(data_dir, QUESTIONS_FILE))
    check_path = check_path or silver_path(data_dir, CHECK_FILE)
    text_of = text_of or (lambda paper_id: candidate_text(data_dir, paper_id))
    todo = unfinished_questions(questions, read_jsonl(check_path), limit, only)
    texts = {paper_id: text_of(paper_id) for paper_id in dict.fromkeys(q["paper_id"] for q in todo)}
    return run_pool(todo, lambda q: _check_one(q, texts[q["paper_id"]], runner), check_path, workers, should_stop)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Silver step 4: the blind GPT-6.2-Astra check through the Codex CLI.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--limit", type=int, default=None, help="ask at most N questions in this run")
    parser.add_argument("--reasoning", default=CODEX_REASONING)
    args = parser.parse_args(argv)

    def runner(prompt: str, schema: dict) -> dict:
        return codex_runner(prompt, schema, reasoning=args.reasoning)

    result = run_checks(args.data, runner, args.workers, args.limit)
    for paper_id, counts in sorted(result["by_paper"].items()):
        print(f"{paper_id}: {counts['passed']} passed, {counts['failed']} failed, {counts['errors']} errors")
    print(f"total: {result['passed']} passed, {result['failed']} failed, {result['errors']} errors")


if __name__ == "__main__":
    main()
