"""The answer step: show the model the retrieved chunks and ask for one value as structured output.

The answer model is fixed, because the evaluation compares retrievers and must not change the reader underneath them.
So there is no fallback to another model. A refusal is kept as stop_reason "refusal" with a null answer, and
counted on its own.
"""

import anthropic
from pydantic import BaseModel, ValidationError

from alloy_rag.chunking import Chunk

MODEL = "claude-opus-5-5"
MAX_TOKENS = 2000
MAX_ATTEMPTS = 2
MAX_ERROR_CHARS = 300
# The price of each kind of token in the usage that the API reports, in dollars per million tokens. Writing a prompt
# to the cache costs 1.25 times the input price, and reading it from the cache costs 0.05 times.
USD_PER_MILLION_TOKENS = {
    "input_tokens": 4.0,
    "output_tokens": 20.0,
    "cache_creation_input_tokens": 5.0,
    "cache_read_input_tokens": 0.20,
}
# The statuses the Anthropic SDK itself retries: timeout, conflict, rate limit and server errors.
RETRYABLE_STATUSES = {408, 409, 429}

# What the value must be. These rules are the same with excerpts and without.
VALUE_RULES = [
    "- The value must be for exactly the alloy, processing history and test conditions in the question.",
    "  A value for another alloy, another processing state or another test temperature is not the answer.",
    "- Give the value as one number, with its unit as the paper writes it (for example MPa, GPa, HV or %).",
    "  For a value with an uncertainty, such as 840 ± 1, give the central value.",
]
RULES = [
    "Answer from these excerpts only.",
    *VALUE_RULES,
    "- In cited_chunk_ids, list the ids of the excerpts that hold the value.",
    "- If the excerpts do not give this value, set not_found to true, value and unit to null, and cite nothing.",
]
# The closed-book row asks the same question with no excerpts, to see how much the model knows by heart.
CLOSED_BOOK_INTRO = "The question below asks for one value reported in a scientific paper about alloys."
CLOSED_BOOK_RULES = [
    "Answer from your own knowledge if you can; otherwise set not_found to true, and value and unit to null.",
    *VALUE_RULES,
    "- There is nothing to cite, so cited_chunk_ids must be empty.",
]


class Answer(BaseModel):
    """The structured output we ask the model for."""

    value: float | None
    unit: str | None
    cited_chunk_ids: list[str]
    not_found: bool


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """The answer request: every chunk labelled with its chunk_id, then the question and the rules.

    It is built from the question text and the chunks only, so a gold value has no way in. With no chunks, it is the
    closed-book prompt: the same question and value rules, with no excerpts and nothing to cite.
    """
    if not chunks:
        return "\n".join([CLOSED_BOOK_INTRO, "", f"Question: {question}", "", *CLOSED_BOOK_RULES])
    return _excerpts_part(chunks) + "\n\n" + _question_part(question)


def _excerpts_part(chunks: list[Chunk]) -> str:
    """The first part of the prompt: the intro line and every chunk. It does not depend on the question."""
    excerpts = "\n\n".join(f'<excerpt id="{chunk.chunk_id}">\n{chunk.index_text}\n</excerpt>' for chunk in chunks)
    intro = "Below are excerpts from scientific papers about alloys. Each one starts with its paper and section."
    return f"{intro}\n\n{excerpts}"


def _question_part(question: str) -> str:
    """The second part of the prompt: the question and the rules."""
    return "\n".join([f"Question: {question}", "", *RULES])


def _message_content(question: str, chunks: list[Chunk], cache_excerpts: bool) -> str | list[dict]:
    """The content of the user message: one string, or with cache_excerpts two text blocks.

    With cache_excerpts, the first block holds the excerpts and is marked for the prompt cache, and the second holds
    the question and the rules. The cache is a prefix match: a later request that starts with the same excerpt block
    reads it from the cache, at the cache-read price instead of the input price (USD_PER_MILLION_TOKENS). So every
    question about one paper after the first pays little for the paper. The two blocks hold the same words as
    build_prompt's string.
    """
    if not (cache_excerpts and chunks):
        return build_prompt(question, chunks)
    return [
        {"type": "text", "text": _excerpts_part(chunks), "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": _question_part(question)},
    ]


def answer_question(
    client, question: str, chunks: list[Chunk], effort: str = "low", cache_excerpts: bool = False
) -> dict:
    """Ask the answer model one question about the given chunks, and return a flat record for answers.jsonl.

    The record holds the answer (value, unit, cited_chunk_ids, not_found), the cited ids that were dropped because
    they were not among the chunks, the model, the tokens summed over all calls (input, output, and the tokens
    written to and read from the prompt cache), the stop_reason and an error. cache_excerpts puts the excerpts in a
    cached block of their own (see _message_content). Without it, the prompt is exactly what it was before caching.

    A ValidationError (the reply was not valid JSON) and a retryable API error are tried once more. If the second
    call fails as well, the record keeps the error and a null answer. A null answer has not_found as None, so it is
    never mistaken for the model saying "not found". Any other API error, such as a bad key, a bad request or a
    wrong model name, would fail every question, so it is raised and stops the run.
    """
    record = null_record()
    for _ in range(MAX_ATTEMPTS):
        try:
            response = client.messages.parse(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                output_config={"effort": effort},
                output_format=Answer,
                messages=[{"role": "user", "content": _message_content(question, chunks, cache_excerpts)}],
            )
        except (ValidationError, anthropic.APIError) as error:
            if isinstance(error, anthropic.APIError) and not is_retryable(error):
                raise
            record.update(stop_reason=None, error=describe_error(error))
            continue
        record["model"] = response.model
        record["input_tokens"] += response.usage.input_tokens
        record["output_tokens"] += response.usage.output_tokens
        # The API may leave the cache counts empty (None) when nothing was cached.
        record["cache_creation_input_tokens"] += response.usage.cache_creation_input_tokens or 0
        record["cache_read_input_tokens"] += response.usage.cache_read_input_tokens or 0
        record["stop_reason"] = response.stop_reason
        if response.stop_reason == "refusal":
            return {**record, "error": None}
        if response.parsed_output is None:
            # With thinking on, a reply can hit max_tokens before it writes any text, so there is nothing to parse.
            record["error"] = f"the reply held no answer (stop_reason {response.stop_reason})"
            continue
        return {**record, **answer_fields(response.parsed_output, chunks), "error": None}
    return record


def null_record() -> dict:
    """A record with no answer and no tokens yet. agent.py starts from it too, so both records have the same fields."""
    return {
        "value": None,
        "unit": None,
        "cited_chunk_ids": [],
        "not_found": None,
        "dropped_cited_ids": [],
        "model": MODEL,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "stop_reason": None,
        "error": None,
    }


def answer_fields(answer: Answer, chunks: list[Chunk]) -> dict:
    """The model's answer, keeping only the cited ids that were really among the given chunks."""
    given = {chunk.chunk_id for chunk in chunks}
    return {
        "value": answer.value,
        "unit": answer.unit,
        "cited_chunk_ids": [cid for cid in answer.cited_chunk_ids if cid in given],
        "not_found": answer.not_found,
        "dropped_cited_ids": [cid for cid in answer.cited_chunk_ids if cid not in given],
    }


def is_retryable(error: anthropic.APIError) -> bool:
    """A dropped connection, a timeout, a rate limit or a server error may pass on a second try."""
    if isinstance(error, anthropic.APIConnectionError):
        return True
    return isinstance(error, anthropic.APIStatusError) and (
        error.status_code in RETRYABLE_STATUSES or error.status_code >= 500
    )


def describe_error(error: Exception) -> str:
    """The error's class and its text, on one line of at most MAX_ERROR_CHARS characters, for the record."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:MAX_ERROR_CHARS]
