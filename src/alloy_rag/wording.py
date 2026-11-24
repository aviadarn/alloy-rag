"""Ask an LLM to word each question naturally, with automatic checks, one retry and a template fallback.

The checks guard the gold label: a worded question must still name the exact alloy and state,
and it must never give away its own answer. Anything that fails twice keeps the template text.
"""

import json
import re

from pydantic import BaseModel

from alloy_rag.questions import property_words, template_question

MODEL = "claude-opus-5-5"
MAX_TOKENS = 2000
MAX_ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
USD_PER_MILLION_INPUT_TOKENS = 4.0
USD_PER_MILLION_OUTPUT_TOKENS = 20.0

NUMBER = re.compile(r"\d+(?:\.\d+)?")


class Wording(BaseModel):
    """The structured output we ask the model for."""

    question: str


# --- Guards ---


def check_wording(question: str, record: dict) -> list[str]:
    """List the reasons a worded question is unsafe to use. An empty list means it is OK."""
    failures = []
    if record["composition"] not in question:
        failures.append(f"it does not contain the composition {record['composition']} exactly")
    missing = _required_numbers(record) - _numbers_outside_composition(question, record)
    if missing:
        failures.append(f"it leaves out these numbers from the process or conditions: {_join_numbers(missing)}")
    if _states_gold_value(question, record):
        failures.append("it states the answer value")
    if not question.rstrip().endswith("?"):
        failures.append('it does not end with "?"')
    if len(question) > MAX_QUESTION_CHARS:
        failures.append(f"it is longer than {MAX_QUESTION_CHARS} characters")
    return failures


def _numbers(text: str) -> set[float]:
    """Every number in the text. The pattern skips "~" and minus signs, so "~400" reads as 400."""
    return {float(match) for match in NUMBER.findall(text)}


def _required_numbers(record: dict) -> set[float]:
    """The numbers the question must carry: those of the process steps and of the conditions."""
    return _numbers(record["process_text"]) | _numbers(record["conditions"])


def _numbers_outside_composition(question: str, record: dict) -> set[float]:
    """The question's numbers, not counting those inside the formula (the "0.2" of "Mo0.2" is not a process number)."""
    return _numbers(question.replace(record["composition"], " "))


def _states_gold_value(question: str, record: dict) -> bool:
    """True when the question holds the answer as a number, written as stored, to one decimal, or as a whole number.

    Numbers the process or conditions require do not count: "for 72 h" is not a leak when the answer is 72.
    """
    if record["gold_value"] is None:
        return False
    extra_numbers = _numbers_outside_composition(question, record) - _required_numbers(record)
    return bool(extra_numbers & _gold_forms(record["gold_value"]))


def _gold_forms(value: float) -> set[float]:
    """The gold value as stored, to one decimal, and as a whole number. A form of 0 is skipped: it would match too much."""
    value = abs(value)
    return {form for form in (value, round(value, 1), float(round(value))) if form != 0}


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
            "- Mention every processing step in order, with every number and unit.",
            "- Mention every measurement condition, with its numbers.",
            "- Never state, guess or hint at the value of the property.",
            f"- End with a question mark, and keep it under {MAX_QUESTION_CHARS} characters.",
        ]
    )


def _retry_prompt(failures: list[str]) -> str:
    reasons = "\n".join(f"- {failure}" for failure in failures)
    return f"That question failed these checks:\n{reasons}\nWrite the question again, following every rule."


def word_question(client, record: dict) -> tuple[str, str, dict]:
    """Ask the model to word one question, check it, and retry once with the reasons it failed.

    Returns (question, wording, usage). The wording is "llm" when a model question passed the checks, and
    "template_fallback" when the model refused or failed twice. The usage sums the tokens of every call.
    """
    messages = [{"role": "user", "content": build_prompt(record)}]
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    for _ in range(MAX_ATTEMPTS):
        response = client.messages.parse(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            output_config={"effort": "low"},
            output_format=Wording,
            messages=messages,
        )
        usage["calls"] += 1
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            break
        question = response.parsed_output.question.strip() if response.parsed_output else ""
        failures = check_wording(question, record)
        if not failures:
            return question, "llm", usage
        messages = messages + [
            {"role": "assistant", "content": json.dumps({"question": question}, ensure_ascii=False)},
            {"role": "user", "content": _retry_prompt(failures)},
        ]
    return template_question(record), "template_fallback", usage


def word_questions(client, records: list[dict]) -> dict:
    """Word every question with the model, updating the records in place, and return the summed cost.

    Unanswerable questions are worded too, so the wording style cannot give away which questions have no answer.
    """
    usages = []
    for record in records:
        question, wording, usage = word_question(client, record)
        record["question"] = question
        record["wording"] = wording
        usages.append(usage)
    return cost_summary(usages)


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
