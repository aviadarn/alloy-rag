"""Ask an LLM to word each question naturally, with automatic checks, one retry and a template fallback.

The checks guard the gold label: a worded question must still name the exact alloy and state,
and it must never give away its own answer. Anything that fails twice keeps the template text.
"""

import json
import re
import warnings
from collections import Counter
from pathlib import Path

import anthropic
from pydantic import BaseModel, ValidationError

from alloy_rag.questions import property_words, template_question

MODEL = "claude-opus-5-5"
MAX_TOKENS = 2000
MAX_ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
MAX_NOTE_CHARS = 300
USD_PER_MILLION_INPUT_TOKENS = 4.0
USD_PER_MILLION_OUTPUT_TOKENS = 20.0

# A number as a paper or a question writes it: "1,200", "72", "0.5", ".3" and "4e2".
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# Below this size a gold value is not also checked as a whole number: 1.5 must not flag a "2".
MIN_VALUE_FOR_WHOLE_NUMBER_FORM = 10
# Errors that a retry cannot fix: a missing or wrong API key, no access, or a rejected request such as a spending
# cap or a credit balance that is too low. They stop the run, instead of turning every question into a fallback.
FATAL_ERRORS = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.BadRequestError)


class Wording(BaseModel):
    """The structured output we ask the model for."""

    question: str


# --- Guards ---


def check_wording(question: str, record: dict) -> list[str]:
    """List the reasons a worded question is unsafe to use. An empty list means it is OK."""
    failures = []
    if record["composition"] not in question:
        failures.append(f"it does not contain the composition {record['composition']} exactly")
    missing_steps = _missing_steps(question, record)
    if missing_steps:
        failures.append(f"it leaves out or renames these process steps: {'; '.join(missing_steps)}")
    missing = set(_required_numbers(record)) - set(_numbers_outside_composition(question, record))
    if missing:
        failures.append(f"it leaves out these numbers from the process or conditions: {_join_numbers(missing)}")
    if _states_gold_value(question, record):
        failures.append("it states the answer value")
    if not question.rstrip().endswith("?"):
        failures.append('it does not end with "?"')
    if len(question) > MAX_QUESTION_CHARS:
        failures.append(f"it is longer than {MAX_QUESTION_CHARS} characters")
    return failures


def _missing_steps(question: str, record: dict) -> list[str]:
    """The process steps whose phrase is not in the question, ignoring case.

    Some questions differ from a sibling only in a step with no number ("casting" or "directional solidification"),
    so a dropped or renamed step would leave two valid answers.
    """
    steps = record["process_text"].split(", then ")
    return [step for step in steps if step and step.lower() not in question.lower()]


def _numbers(text: str) -> Counter[float]:
    """Every number in the text, counted. "1,200" reads as 1200, ".3" as 0.3 and "4e2" as 400."""
    return Counter(float(match.replace(",", "")) for match in NUMBER.findall(text))


def _required_numbers(record: dict) -> Counter[float]:
    """The numbers the question must carry: those of the process steps and of the conditions."""
    return _numbers(record["process_text"]) + _numbers(record["conditions"])


def _numbers_outside_composition(question: str, record: dict) -> Counter[float]:
    """The question's numbers, not counting those inside the formula (the "0.2" of "Mo0.2" is not a process number)."""
    return _numbers(question.replace(record["composition"], " "))


def _states_gold_value(question: str, record: dict) -> bool:
    """True when the question holds the answer as a number, written as stored, to one decimal, or as a whole number.

    A number the process or conditions require is allowed as often as they need it: "for 72 h" is not a leak when
    the answer is 72, but a second 72 in the question is.
    """
    if record["gold_value"] is None:
        return False
    in_question = _numbers_outside_composition(question, record)
    required = _required_numbers(record)
    return any(in_question[form] > required[form] for form in _gold_forms(record["gold_value"]))


def _gold_forms(value: float) -> set[float]:
    """The gold value as stored, to one decimal, and (from 10 up) as a whole number. A form of 0 is skipped."""
    value = abs(value)
    forms = {value, round(value, 1)}
    if value >= MIN_VALUE_FOR_WHOLE_NUMBER_FORM:
        forms.add(float(round(value)))
    return {form for form in forms if form != 0}


def _join_numbers(numbers: set[float]) -> str:
    return ", ".join(f"{n:g}" for n in sorted(numbers))


# --- The LLM call ---


def build_prompt(record: dict) -> str:
    """The wording request. It gives the facts the question must carry, and never the gold value."""
    unit = "" if record["gold_unit"] == "dimensionless" else f" (unit: {record['gold_unit']})"
    return "\n".join(
        [
            "Write one natural, single-sentence question that asks for a measured property of an alloy.",
            "",
            f"Composition: {record['composition']}",
            f"Property: {property_words(record['property'])}{unit}",
            f"Processing history, in order: {record['process_text']}",
            f"Measurement conditions: {record['conditions'] or 'none'}",
            "",
            "Rules:",
            "- Write the composition exactly as given, character for character.",
            "- Mention every processing step in order, using each step's words exactly as given, with every number and unit.",
            "- Mention every measurement condition, with its numbers.",
            "- Never state, guess or hint at the value of the property.",
            f"- End with a question mark, and keep it under {MAX_QUESTION_CHARS} characters.",
        ]
    )


def _retry_prompt(failures: list[str]) -> str:
    reasons = "\n".join(f"- {failure}" for failure in failures)
    return f"That question failed these checks:\n{reasons}\nWrite the question again, following every rule."


def word_question(client, record: dict) -> tuple[str, str, dict, str]:
    """Ask the model to word one question, check it, and retry once with the reasons it failed.

    Returns (question, wording, usage, note). The wording is "llm" when a model question passed the checks, and
    "template_fallback" when the model refused or failed twice. The usage counts the calls, the calls that raised
    (failed_calls) and the tokens of every call. The note says why the last failed attempt failed, and is ""
    when every attempt passed.

    A call that raises counts as a failed attempt, not as a crash. The SDK validates the reply before it returns,
    so a refusal or a cut-off reply with broken JSON raises ValidationError, and a network or server problem
    raises APIError. Both go through the same retry and template fallback as a question that fails the checks.
    The exceptions are the FATAL_ERRORS, such as a wrong API key: they are raised, because every later call
    would fail the same way.
    """
    messages = [{"role": "user", "content": build_prompt(record)}]
    usage = {"calls": 0, "failed_calls": 0, "input_tokens": 0, "output_tokens": 0}
    note = ""
    for _ in range(MAX_ATTEMPTS):
        usage["calls"] += 1
        try:
            response = client.messages.parse(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                output_config={"effort": "low"},
                output_format=Wording,
                messages=messages,
            )
        except FATAL_ERRORS:
            raise
        except (ValidationError, anthropic.APIError) as error:
            usage["failed_calls"] += 1
            note = f"{type(error).__name__}: {' '.join(str(error).split())}"[:MAX_NOTE_CHARS]
            continue
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            note = "the model refused"
            break
        question = response.parsed_output.question.strip() if response.parsed_output else ""
        failures = check_wording(question, record)
        if not failures:
            return question, "llm", usage, note
        note = "failed checks: " + "; ".join(failures)
        messages = messages + [
            {"role": "assistant", "content": json.dumps({"question": question}, ensure_ascii=False)},
            {"role": "user", "content": _retry_prompt(failures)},
        ]
    return template_question(record), "template_fallback", usage, note


def word_questions(client, records: list[dict], progress_path: Path | None = None) -> dict:
    """Word every question with the model, updating the records in place, and return the summed cost.

    Unanswerable questions are worded too, so the wording style cannot give away which questions have no answer.

    With a progress_path, each finished question is appended to that file at once, and a rerun skips the questions
    already in it. So a crash after N paid calls loses nothing: run again and only the rest is paid for.
    The file is only trusted for a record whose template question is the same, so a changed seed or builder
    never reuses a stale wording. Delete the file to word everything again.

    A question whose every call raised (for example during a network outage) keeps the template for this run,
    but it is not saved, so the next run asks the model again.
    """
    done = _read_progress(progress_path)
    usages = []
    for record in records:
        saved = done.get(record["qid"])
        if saved and saved["template"] == record["question"]:
            result = saved
        else:
            question, wording, usage, note = word_question(client, record)
            result = {
                "qid": record["qid"],
                "template": record["question"],
                "question": question,
                "wording": wording,
                "wording_note": note,
                "usage": usage,
            }
            if usage["failed_calls"] < usage["calls"]:
                _append_progress(progress_path, result)
        record["question"] = result["question"]
        record["wording"] = result["wording"]
        record["wording_note"] = result["wording_note"]
        usages.append(result["usage"])
    return cost_summary(usages)


def reuse_saved_wordings(records: list[dict], progress_path: Path) -> tuple[dict | None, int, int]:
    """Offline: copy the saved wordings into the records, never calling the model.

    A saved wording is reused only when its template is the record's current question, the same check that
    word_questions uses to resume. Other records keep their template. Returns (summed cost of the reused
    wordings or None when nothing was reused, number reused, number left as template).
    """
    done = _read_progress(progress_path)
    usages = []
    for record in records:
        saved = done.get(record["qid"])
        if saved and saved["template"] == record["question"]:
            record["question"] = saved["question"]
            record["wording"] = saved["wording"]
            record["wording_note"] = saved["wording_note"]
            usages.append(saved["usage"])
    return (cost_summary(usages) if usages else None), len(usages), len(records) - len(usages)


def _read_progress(path: Path | None) -> dict[str, dict]:
    """Read the saved questions. A cut-off last line, left by a crash while writing, is dropped from the file."""
    if path is None or not path.exists():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lines and not _is_json(lines[-1]):
        warnings.warn(f"dropping the cut-off last line of {path}; that question is asked again", stacklevel=2)
        lines = lines[:-1]
        # Rewrite the file, so the next append starts on a clean line.
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return {item["qid"]: item for item in map(json.loads, lines)}


def _is_json(line: str) -> bool:
    try:
        json.loads(line)
    except json.JSONDecodeError:
        return False
    return True


def _append_progress(path: Path | None, result: dict) -> None:
    if path is not None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def cost_summary(usages: list[dict]) -> dict:
    """Sum the token usage of all calls and estimate the price in US dollars."""
    input_tokens = sum(u["input_tokens"] for u in usages)
    output_tokens = sum(u["output_tokens"] for u in usages)
    est_usd = (input_tokens * USD_PER_MILLION_INPUT_TOKENS + output_tokens * USD_PER_MILLION_OUTPUT_TOKENS) / 1_000_000
    return {
        "model": MODEL,
        "calls": sum(u["calls"] for u in usages),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "est_usd": round(est_usd, 4),
    }
