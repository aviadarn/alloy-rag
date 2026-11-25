"""The agent row (exploratory): Claude searches the papers up to 5 times, rephrasing as it goes, then answers.

The question this row answers: does an agent that can rephrase and search again beat single-shot hybrid search? The
other rows search once, with the question's own words. That often misses a table whose words differ from the
question's: the question says "fracture strain" where the table says "εf", or "directional solidification" where the
table says "DS". The agent sees what each search returned, so it can search again with other words.

This row was added after the pre-registration (analysis/PREREGISTRATION.md), so it is exploratory: it makes no
headline claim.

How one question runs (run_agent). The model gets the question and two tools:
- search(query, k) runs the plain hybrid retriever, the same one as the hybrid row. It returns k excerpts (5 when k
  is not given, at most 10), each labelled with its chunk id.
- submit_answer(value, unit, cited_chunk_ids, not_found) has the same fields as answer.Answer. It ends the question.
Each turn, the model's reply is added to the messages, the searches it asked for are run, and their results go back
in one user message. This repeats until the model submits an answer, or a limit stops it:
- At most 5 searches (MAX_SEARCHES). A sixth search is not run. Its result says the budget is used up, and asks the
  model to submit its answer now.
- At most 8 model turns (MAX_TURNS), a guard against loops. Past that, the answer is null with error "turn limit".

Why the loop is written here, in about 50 lines, and not left to the SDK's tool runner or to Managed Agents (D23):
the design doc (§11) chose a loop on our side over Managed Agents, the hosted option, because the evaluation needs
exact control of the loop and cheap reruns. Writing the loop ourselves, instead of using the tool runner, gives:
- exact control of the search budget: the loop decides what a sixth search gets back;
- exact cost accounting: the tokens of every turn are added up in one place;
- tests with a fake client that returns scripted replies, like the tests of answer.py, with no network.

The messages are append-only. Each reply goes back exactly as the API returned it (response.content), thinking
blocks included, and an earlier turn is never edited. Opus 5.5 can only read back its earlier thinking when
everything before it is unchanged, and the prompt cache also needs an unchanged start. The request has two cache
breakpoints:
- one on the system prompt (SYSTEM). It caches the tools and the system prompt, which are the same for every
  question, so a new question reads them from the cache;
- the automatic one (cache_control at the top level), which moves to the end of the conversation as it grows. Each
  turn sends the whole conversation again, so this lets a turn read the earlier turns from the cache.
A cache read costs $0.20 per million tokens, instead of the input price of $4.

Errors are handled as in answer.py:
- A retryable API error (a dropped connection, a rate limit, a server error) is tried once more. If it fails again,
  the answer is null and the error is kept. Any other API error, such as a bad key, would fail every question, so it
  is raised and stops the run.
- A refusal gives a null answer with stop_reason "refusal". A reply cut off at max_tokens gives a null answer too,
  because a cut-off tool call cannot be run.
- An empty reply (no content at all) gives a null answer with error "empty reply". It is not sent back, because the
  API rejects an empty assistant message, and that error would stop the whole run.
- After an API failure, or at the turn limit, stop_reason is None, as in answer.py. The stop_reason of the last good
  turn would make the question look as if it had ended normally.
- A submit_answer whose input does not fit the schema gets one tool_result that says what is wrong. A second bad one
  gives a null answer.
"""

import anthropic
from pydantic import ValidationError

from alloy_rag.answer import (
    MAX_ATTEMPTS,
    MODEL,
    VALUE_RULES,
    Answer,
    answer_fields,
    describe_error,
    is_retryable,
    null_record,
)
from alloy_rag.chunking import Chunk
from alloy_rag.retrieval import Retriever

MAX_SEARCHES = 5
SEARCH_K = 5  # how many excerpts a search returns when the model does not say
MAX_SEARCH_K = 10
MAX_TURNS = 8
MAX_TOKENS = 4000  # per turn

# The rules about the answer are the same as in the single-shot answer prompt (answer.RULES). Only the first line
# differs, because here the excerpts come from the agent's own searches.
RULES = [
    "Answer only from the excerpts that your searches return.",
    *VALUE_RULES,
    "- In cited_chunk_ids, list the ids of the excerpts that hold the value.",
    "- If the excerpts do not give this value, set not_found to true, value and unit to null, and cite nothing.",
]
SYSTEM_PROMPT = "\n".join(
    [
        "You answer one question about scientific papers on alloys. You find the answer with the search tool, which",
        "returns excerpts of the papers. Each excerpt has an id and starts with its paper and section.",
        "",
        "How to search:",
        f"- You have at most {MAX_SEARCHES} searches.",
        "- If a search does not find the value, search again with other words. Tables often use other words than",
        '  the question: synonyms, abbreviations such as "DS" (directional solidification) or "εf" (fracture',
        "  strain), and the short column names of a table.",
        "",
        "How to answer: when you have the value, or you are sure the papers do not give it, call submit_answer once.",
        *RULES,
    ]
)

SEARCH_TOOL = {
    "name": "search",
    "description": (
        "Search the papers. Returns the k excerpts that match the query best, each labelled with its id. "
        "Call it to find the value the question asks for, and again with other words if the value is not there."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words to search for, such as the alloy and the property."},
            "k": {"type": "integer", "description": f"How many excerpts to return, {SEARCH_K} if not given."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}
# The same fields as answer.Answer, which checks the input.
SUBMIT_ANSWER_TOOL = {
    "name": "submit_answer",
    "description": "Submit the answer to the question. Call it once, at the end. It ends the question.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "value": {"anyOf": [{"type": "number"}, {"type": "null"}], "description": "One number, or null."},
            "unit": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "The unit, or null."},
            "cited_chunk_ids": {"type": "array", "items": {"type": "string"}, "description": "Ids that hold it."},
            "not_found": {"type": "boolean", "description": "True if the excerpts do not give this value."},
        },
        "required": ["value", "unit", "cited_chunk_ids", "not_found"],
        "additionalProperties": False,
    },
}
TOOLS = [SEARCH_TOOL, SUBMIT_ANSWER_TOOL]
# The system prompt as one text block with a cache breakpoint. The prompt is read in the order tools, system,
# messages, so this breakpoint caches the tools and the system prompt together. They are the same for every question,
# so every question after the first reads them from the cache.
SYSTEM = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]

BUDGET_USED_UP = f"The search budget is used up ({MAX_SEARCHES} searches). Submit your answer now with submit_answer."
NO_TOOL_CALL = "Please finish by calling submit_answer. You may search first if you still have searches left."


def agent_settings() -> dict:
    """The limits of the loop. run_slice writes them to config.json, and a resume must keep them."""
    return {"max_searches": MAX_SEARCHES, "search_k": SEARCH_K, "max_turns": MAX_TURNS}


def run_agent(client, question: str, retriever: Retriever, effort: str = "low") -> dict:
    """Let the model search and answer one question, and return a flat record for answers.jsonl.

    The record has the fields of answer.answer_question's record (the answer, the dropped cited ids, the model, the
    tokens summed over every turn, the stop_reason and an error), plus what the agent did:
    - retrieved_chunk_ids: every chunk id its searches returned, each once, in the order they first came back;
    - search_queries: the queries of the searches that ran, and n_searches, how many there were;
    - n_turns: how many replies the model gave. A failed API call is not a turn.
    A cited id that none of the searches returned is dropped into dropped_cited_ids. A null answer has not_found as
    None, so it is never mistaken for the model saying "not found".
    """
    record = null_record() | {"retrieved_chunk_ids": [], "search_queries": [], "n_searches": 0, "n_turns": 0}
    returned: list[Chunk] = []  # the chunks the searches returned, each once, in first-seen order
    messages = [{"role": "user", "content": question}]
    bad_submits = 0
    while record["n_turns"] < MAX_TURNS:
        response, error = _create(client, messages, effort)
        if response is None:
            return record | {"stop_reason": None, "error": error}
        _add_turn(record, response)
        if response.stop_reason == "refusal":
            return record
        if response.stop_reason == "max_tokens":
            return record | {"error": "the reply stopped at max_tokens, so its tool calls could not be run"}
        if not response.content:
            # The API rejects an empty assistant message. Sending this reply back would fail with a bad request,
            # which stops the whole run, so the question ends here.
            return record | {"error": "empty reply"}
        messages.append({"role": "assistant", "content": response.content})
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": NO_TOOL_CALL})
            continue
        results = []
        for call in calls:
            if call.name == "search":
                results.append(_run_search(call, retriever, record, returned))
                continue
            if call.name != "submit_answer":
                results.append(_tool_result(call.id, f"There is no tool called {call.name}.", is_error=True))
                continue
            try:
                answer = Answer.model_validate(call.input)
            except ValidationError as invalid:
                bad_submits += 1
                if bad_submits == MAX_ATTEMPTS:
                    return record | {"error": f"submit_answer input was invalid twice: {describe_error(invalid)}"}
                results.append(_tool_result(call.id, _correction(invalid), is_error=True))
                continue
            return record | answer_fields(answer, returned)
        messages.append({"role": "user", "content": results})
    return record | {"stop_reason": None, "error": "turn limit"}


def _create(client, messages: list[dict], effort: str):
    """One model turn: (response, None), or (None, error) when a retryable error failed twice. Other errors raise."""
    error = None
    for _ in range(MAX_ATTEMPTS):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                output_config={"effort": effort},
                system=SYSTEM,
                tools=TOOLS,
                messages=messages,
                cache_control={"type": "ephemeral"},
            )
            return response, None
        except anthropic.APIError as caught:
            if not is_retryable(caught):
                raise
            error = describe_error(caught)
    return None, error


def _add_turn(record: dict, response) -> None:
    """Count one turn, and add its tokens, model and stop_reason to the record."""
    record["n_turns"] += 1
    record["model"] = response.model
    record["stop_reason"] = response.stop_reason
    record["input_tokens"] += response.usage.input_tokens
    record["output_tokens"] += response.usage.output_tokens
    # The API may leave the cache counts empty (None) when nothing was cached.
    record["cache_creation_input_tokens"] += response.usage.cache_creation_input_tokens or 0
    record["cache_read_input_tokens"] += response.usage.cache_read_input_tokens or 0


def _run_search(call, retriever: Retriever, record: dict, returned: list[Chunk]) -> dict:
    """Run one search call and return its tool_result. A search past the budget is not run."""
    if record["n_searches"] >= MAX_SEARCHES:
        return _tool_result(call.id, BUDGET_USED_UP, is_error=True)
    query = call.input["query"]
    k = min(max(call.input.get("k", SEARCH_K), 1), MAX_SEARCH_K)
    chunks = [chunk for chunk, _score in retriever.search(query, k)]
    record["n_searches"] += 1
    record["search_queries"].append(query)
    for chunk in chunks:
        if chunk.chunk_id not in record["retrieved_chunk_ids"]:
            record["retrieved_chunk_ids"].append(chunk.chunk_id)
            returned.append(chunk)
    if not chunks:
        return _tool_result(call.id, "This search found no excerpts.")
    # The same excerpt format as the single-shot answer prompt (answer._excerpts_part).
    excerpts = [f'<excerpt id="{chunk.chunk_id}">\n{chunk.index_text}\n</excerpt>' for chunk in chunks]
    return _tool_result(call.id, [{"type": "text", "text": excerpt} for excerpt in excerpts])


def _tool_result(call_id: str, content: str | list[dict], is_error: bool = False) -> dict:
    result = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    if is_error:
        result["is_error"] = True
    return result


def _correction(invalid: ValidationError) -> str:
    """What the model is told after a submit_answer input that does not fit the schema.

    It names each problem, such as "unit: Field required".
    """
    problems = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in invalid.errors())
    return (
        f"This submit_answer input does not fit the schema ({problems}). Call submit_answer again, with value, "
        "unit, cited_chunk_ids and not_found."
    )
