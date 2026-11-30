"""Step 2 of the silver pipeline: Claude Opus 5.5 reads one whole paper and writes its ground truth.

The model writes the paper's values in the small JSON format of silver/schema.py. This annotation later becomes the
gold labels of new questions, so label quality matters most, and the system prompt is the main lever on it: it holds
the format with every field explained, LitXBench's annotation rules in plain words, and two worked examples.

How one paper runs (run_extractor). The first user message is the whole paper, then one instruction. The model has
two tools, and both take a whole annotation {"materials": [...]} as input:
- validate runs our validator (schema.validate_annotation) and returns its errors. Each error starts with the path
  of the field that is wrong, such as "materials[2].measurements[0].unit: cannot read 'megapascalz' as a unit".
  When there is no error, it says that the annotation is valid and gives its counts.
- submit runs the same check. A valid annotation ends the paper with stop "submitted". An invalid one is not
  submitted: its errors go back to the model, and the loop goes on.
Each turn, the model's reply is added to the messages, its tool calls are run in order, and their results go back
in one user message. This repeats until a valid submit, or until a limit or an ending stops it:
- At most 6 validate calls (MAX_VALIDATIONS). A seventh one is not run. Its result says the budget is used up and
  asks for submit. Worked example: a model that validates 7 times has n_validations 6, and only 6 lists of errors.
- At most 12 model turns (MAX_TURNS). Past that, the paper fails with stop "turn_limit".

Why the loop is written here, and not left to the SDK's tool runner or to Managed Agents (as in agent.py):
- exact control of the budget: the loop decides what a seventh validate call gets back;
- exact cost accounting: the tokens of every turn are added up in one place, and the cost is computed from them;
- tests with a fake client that returns scripted replies, with no network.

The model's output is JSON only. The validator reads it as data: units go through a strict pattern and then pint's
unit parser, and compositions go through pymatgen's formula parser. Nothing the model writes is ever run as Python.

The messages are append-only. Each reply goes back exactly as the API returned it (response.content), thinking
blocks included, and an earlier turn is never edited. Opus 5.5 can only read back its earlier thinking when
everything before it is unchanged, and the prompt cache also needs an unchanged start. The request has three cache
breakpoints:
- the system prompt. It caches the tools and the system prompt, which are the same for every paper that has the
  same two examples, so a new paper reads them from the cache;
- the paper, the first block of the first message;
- the automatic one (cache_control at the top level), which moves to the end of the conversation as it grows. Each
  turn sends the whole conversation again, so this lets a turn read the earlier turns from the cache.

Each request streams (ruling R12). One turn must hold the model's thinking and the whole annotation. The
annotation alone is about 7.7k tokens for the largest gold paper, and can be more for a long candidate, so
MAX_TOKENS is 32000. The SDK refuses a request that is not streamed when its max_tokens means it could run longer
than 10 minutes: it allows 128,000 tokens per hour, so 600 seconds is about 21,000 tokens, and 32000 is over
that. So each turn opens a stream and waits for the whole message (stream.get_final_message()). The limit
matters for the budget too: a reply cut off at max_tokens is paid for and final (R10), so a limit that is too
low would waste the whole paper. The request does not set eager_input_streaming, so the final message holds each
tool input complete, as the API parsed it. The validator checks it anyway.

Errors and endings. A reply that was received is final and is never asked for again (ruling R10):
- A retryable API error (a dropped connection, a rate limit, a server error) got no reply, so it is tried once
  more. If it fails again, the paper ends with stop "api_error", and the cost of the turns before it stays in the
  record. The driver may run such a paper again later.
- A stream can also fail after it has started, and then it gives no complete reply either. The API may send an
  error event such as "overloaded_error", which the SDK raises as an APIStatusError with the stream's HTTP status
  200. Or the connection may drop while the stream is read, which the SDK raises as an httpx2 transport error
  that it does not wrap. Both are retried in the same way. An error event of another type, such as
  "invalid_request_error", is raised (see _may_retry).
- Rarer stream failures are retried in the same way too (_STREAM_READ_ERRORS): a body that cannot be decoded
  (httpx2.DecodingError), a 200 stream that sent no event at all (get_final_message then fails an assert), and
  events that the SDK's accumulator cannot put together (a ValueError or a RuntimeError). They are caught only
  around the stream calls, so the same error raised by our own code is never mistaken for one of them.
- A 200 stream can also end before its message_stop event. The SDK then gives a message whose stop_reason is None,
  and its last tool call may be cut off. It is treated as no reply: its tools are not run, it is not a turn, and
  the request is tried once more.
- Any other API error, such as a bad key, would fail every paper, so it is raised and stops the run. Turns before
  it were paid for, so the error carries the record of the paper so far as partial_record, with stop "api_error".
  run_extraction writes that record before it lets the error go on, so its cost counts for the budget.
- A refusal ends the paper with stop "refusal". A reply cut off at max_tokens ends it with stop "max_tokens",
  because a cut-off tool call cannot be run. An empty reply ends it with stop "empty_reply"; it is not sent back,
  because the API rejects an empty assistant message.
"""

import argparse
import functools
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import anthropic
import httpx2
from litxbench.core.enums import CASTING_KINDS, MELTING_KINDS, ProcessKind
from litxbench.litxalloy import papers as litxbench_papers

from alloy_rag.answer import describe_error, is_retryable
from alloy_rag.data.distractors import _atomic_write_text
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.silver import collision
from alloy_rag.silver.ledger import (
    OPUS_PRICES,
    USAGE_KEYS,
    append_jsonl,
    cost_line,
    cost_usd,
    latest_by,
    read_jsonl,
    silver_path,
    spent_usd,
    usage_of,
    write_json,
)
from alloy_rag.silver.pool import candidate_text
from alloy_rag.silver.schema import (
    ANNOTATION_SCHEMA,
    MATERIAL_PROPERTIES,
    PROCESS_KINDS,
    annotation_counts,
    annotation_from_experiments,
    validate_annotation,
)
from alloy_rag.silver.score import SCORES_FILE, candidate_passes, gold_threshold

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 32000  # per turn, thinking included (ruling R12)
MAX_VALIDATIONS = 6
MAX_TURNS = 12
MAX_ATTEMPTS = 2  # one call and one retry, for a retryable API error only
# How much of each failed check the record keeps: the first 20 errors, each cut to 300 characters. The model itself
# always gets every error, uncut.
MAX_RECORDED_ERRORS = 20
MAX_RECORDED_ERROR_CHARS = 300

# The LitXBench papers whose expert annotations are the worked examples of the prompt (controller ruling R8). Each one
# passes validate_annotation with no error, because the experts gave every one of its question rows a source.
# Three dev gold papers whose expert annotations pass the validator with no error (calibration v2). They are dev
# papers because the 13 test gold papers decide the calibration and must never teach the extractor by example.
EXAMPLE_PAPER_IDS = ("doi_10_3390__e21050448", "doi_10_3390__e21020122", "doi_10_3390__coatings9010016")

INSTRUCTION = (
    "Annotate this paper in the JSON format of the system prompt. Call validate to check your annotation, "
    "fix every error it reports, then call submit."
)
NO_TOOL_CALL = "Please call validate, or submit when the annotation passes."
BUDGET_USED_UP = f"The validate budget is used up ({MAX_VALIDATIONS} calls). Call submit with your final annotation."
CUT_OFF = "the reply stopped at max_tokens, so its tool calls could not be run"
NO_MESSAGE_STOP = "IncompleteStream: the stream ended before message_stop, so the reply has no stop_reason"

VALIDATE_TOOL = {
    "name": "validate",
    "description": (
        "Check an annotation without submitting it. Send the whole annotation every time. It returns every error, "
        "each starting with the path of the field that is wrong, or says that the annotation is valid and gives "
        f"its counts. You have at most {MAX_VALIDATIONS} validate calls."
    ),
    "input_schema": ANNOTATION_SCHEMA,
}
SUBMIT_TOOL = {
    "name": "submit",
    "description": (
        "Submit your final annotation. Send the whole annotation. It runs the same check as validate: a valid "
        "annotation ends the task, and an invalid one is not submitted and comes back with its errors."
    ),
    "input_schema": ANNOTATION_SCHEMA,
}
TOOLS = [VALIDATE_TOOL, SUBMIT_TOOL]

# Short notes on the known property names whose meaning is not plain from the name. The notes follow the comments of
# LitXBench's AlloyMeasurementKind. A name without a note means what it says.
PROPERTY_NOTES = {
    "vickers_hardness": "Vickers hardness, in HV or in the paper's MPa or GPa",
    "yield_strength_tension": "yield strength or 0.2% offset yield stress in a tensile test",
    "ultimate_tensile_strength": "UTS, tensile strength, the highest stress in a tensile test",
    "ultimate_strain_tension": "the strain at the ultimate tensile strength",
    "fracture_strain_tension": "elongation, elongation at fracture, failure strain or ductility in a tensile test",
    "fracture_strength_tension": "the stress at fracture in a tensile test",
    "yield_strength_compression": "yield strength in a compression test",
    "ultimate_compressive_strength": "UCS, compressive strength, the highest stress in a compression test",
    "ultimate_strain_compression": "the strain at the ultimate compressive strength",
    "fracture_strain_compression": "the strain at fracture in a compression test, compressive ductility",
    "fracture_strength_compression": "the stress at fracture in a compression test",
    "youngs_modulus": "Young's modulus, elastic modulus",
    "grain_size": "the grain size of the whole material",
    "crystallite_size": "the crystallite size, for example from the broadening of XRD peaks",
}


def example_ids_for(paper_id: str) -> tuple[str, str]:
    """The two example papers for this paper: the first two of EXAMPLE_PAPER_IDS that are not the paper itself.

    So a gold paper is never its own example. Worked example: "PMC123" gets the first two examples, and
    "doi_10_3390__e21050448" (the first example) gets the second and the third.
    """
    others = [example_id for example_id in EXAMPLE_PAPER_IDS if example_id != paper_id]
    return others[0], others[1]


# --- The system prompt ---


def _names_in_order(kinds) -> str:
    """Some LitXBench process kinds as a list of names, in the order of PROCESS_KINDS.

    The kinds come as a set, whose order can change from one Python process to the next. A fixed order keeps the
    prompt the same bytes in every run, which the prompt cache needs.
    """
    names = [name for name in PROCESS_KINDS if ProcessKind[name] in kinds]
    return ", ".join(names[:-1]) + " or " + names[-1]


def _property_lines() -> list[str]:
    lines = []
    for name in MATERIAL_PROPERTIES:
        note = PROPERTY_NOTES.get(name)
        lines.append(f"  - {name}: {note}" if note else f"  - {name}")
    return lines


def _example_block(paper_id: str) -> str:
    """One worked example: the writer's JSON of the experts' annotation of one LitXBench paper."""
    example = annotation_from_experiments(litxbench_papers[paper_id])
    return f'<example paper="{paper_id}">\n{json.dumps(example, ensure_ascii=False, indent=1)}\n</example>'


@functools.cache
def system_prompt(example_ids: tuple[str, str]) -> str:
    """The extractor's system prompt: the task, the format, the rules, the names and two worked examples.

    It is cached, so every turn and every paper with the same two examples sends exactly the same text.
    """
    melting = _names_in_order(MELTING_KINDS)
    casting = _names_in_order(CASTING_KINDS)
    lines = [
        "You annotate one scientific paper about alloys. You read the whole paper, then write every value that it",
        "reports for the alloys that it made and tested, in the JSON format below. Your annotation becomes the ground",
        "truth of questions about this paper. So each value must be exactly what the paper says, for exactly the alloy",
        "and the processing that the paper gives it for.",
        "",
        "# How to work",
        "- Write the whole annotation and call validate with it. validate checks the annotation and returns every",
        "  error. Each error starts with the path of the field that is wrong, for example",
        '  "materials[2].measurements[0].unit: ...".',
        "- Fix every error, then call validate again with the whole corrected annotation.",
        f"- You have at most {MAX_VALIDATIONS} validate calls, so check your annotation well before each one.",
        "- When validate says that the annotation is valid, call submit with the same annotation. submit runs the same",
        "  check, and a valid annotation ends the task.",
        "",
        "# The format",
        'An annotation is one JSON object: {"materials": [...]}. Every field below is required. Write null where the',
        "paper does not give the value. Do not add other fields.",
        "",
        "Each material has these fields:",
        '- name: the paper\'s own label for this sample, such as "as_extruded" or "HT700", or null when it has none.',
        "- composition: the formula of the alloy (see the rules).",
        "- allow_unbalanced_composition: true or false (see the rules).",
        "- process: the list of process events that made this material, in order (see the rules).",
        "- measurements: the list of values that the paper reports for this material. It may be empty.",
        "",
        "Each process event has these fields:",
        "- kind: one of the process kind names listed below.",
        '- temperature and temperature_unit: the temperature of the step, such as 1200 and "degree_Celsius", or null',
        "  and null.",
        '- duration and duration_unit: how long the step took, such as 72 and "hour", or null and null.',
        "- description: at most one short sentence with a detail of the step that the other fields do not hold, such",
        '  as "Cold rolled to a thickness reduction of 70%.", or null.',
        "",
        "Each measurement has these fields:",
        '- property: the name of the property, such as "yield_strength_tension" (see the rules).',
        "- value: one number, as the paper writes it.",
        '- qualifier: "EXACT" or "APPROXIMATE".',
        "- unit: the unit of the value, spelled as the rules say.",
        '- test_temperature and test_temperature_unit: the temperature of the test, such as 23 and "degree_Celsius",',
        "  or null and null.",
        "- statistic: one of mean, median, lower, upper and percentile, or null.",
        '- percentile: a number from 0 to 100, such as 90, only when statistic is "percentile". Otherwise null.',
        "- measurement_group: a short name for a condition that sets this value apart from other values of the same",
        '  material and property, such as "EBSD", or null.',
        "- source: where in the paper the value is (see the rules).",
        "",
        "# The rules",
        "",
        "## Materials",
        "- One material is one processing state of one composition. The same alloy as cast and after annealing at",
        "  700 °C is two materials. Two alloys made in the same way are two materials too.",
        "- For an alloy family such as AlxCoCrFeNi, write one material for each value of x that the paper tests, such",
        '  as "Al0.3CoCrFeNi".',
        "- Write only the alloys and values of the paper's own work. Leave out the alloys and values that the paper",
        "  cites from other work, such as the rows of a comparison table that carry a reference.",
        "- composition: the nominal formula, written as the paper names the alloy. Write element symbols, each",
        '  followed by its amount, and leave out an amount of 1. For example "CoCrFeNiMo0.2", "Al0.5CoCrFeNi" or',
        '  "Fe50Mn30Co10Cr10". Do not use a measured composition.',
        "- allow_unbalanced_composition: false. A formula whose amounts add up to more than 50 is read as atomic",
        "  percent, and the check requires it to sum to 100. Set this field to true only when the paper's own",
        "  percentages do not sum to 100.",
        "",
        "## Process",
        "- List every process step in order, starting from the raw material. For example: arc melting, casting, cold",
        "  rolling, then annealing. When a material is made from another material, such as a sample annealed after",
        "  rolling, write all the steps of the first material, then the new ones.",
        "- Give a step's temperature and duration when the paper gives them, with the paper's own numbers and units.",
        f"- A melting step ({melting}) must be directly followed by a casting step ({casting}).",
        "  Use AsCast when the ingot solidified where it was melted, such as an arc-melted button. Use",
        "  CastingUnspecified when the melt was cast in a way that the paper does not name.",
        "- When the paper says how the starting powder was made, those steps come first. For example, a",
        "  powder that was melted in a vacuum furnace and then gas atomized starts with VacuumFurnace, then",
        "  GasAtomization, before the steps that the paper itself did with the powder.",
        "- The temperature of the melt goes on the melting step, never on the casting step. For example, an alloy",
        "  induction melted at 1400 °C and left to solidify in its crucible is InductionMelting at 1400 °C, then AsCast.",
        "- Milling powders together to make a new alloy is MechanicalAlloying, not PlanetaryMilling, even when the",
        "  paper names a planetary mill. Use PlanetaryMilling only for milling a powder of an alloy that already exists.",
        "- Use the kind that names the paper's own word for the step: Homogenization when the paper says homogenized,",
        "  Annealing when it says annealed. When no kind fits a step, use the closest one and say what the step was",
        '  in its description, such as Annealing with "Aged at 600 °C.".',
        "",
        "## Values",
        "- Write only values of the whole material. Leave out the values of one phase, region or precipitate, such as",
        "  the hardness of the dendrites or the composition of a phase.",
        "- Write every value of a whole material that the paper reports, in its text and in its tables. Write each",
        "  value once, even when the paper repeats it.",
        "- value is a number written in the paper. Never compute, average or convert a value. If the paper writes",
        '  1.2 GPa, write 1.2 with the unit "gigapascal", not 1200 megapascal. For a value with an uncertainty, such',
        "  as 840 ± 12 MPa, write the central value, 840.",
        '- qualifier is "APPROXIMATE" when the paper writes "about", "~", "≈" or "approximately" with the value.',
        '  Otherwise it is "EXACT".',
        '- Leave out bounds, such as ">500 MPa" or "less than 5%", because a bound is not one value. A range such as',
        '  "45–57%" is two measurements: 45 with statistic "lower", and 57 with statistic "upper".',
        "- Leave out values that follow from the composition by a formula alone, such as the mixing entropy, the",
        "  mixing enthalpy, the atomic size difference or the valence electron concentration.",
        "",
        "## Units",
        "- Write units in the spelling of the pint library, with full names. For example:",
        '  "megapascal", "gigapascal", "HV", "percent", "micrometer", "nanometer", "gram / centimeter ** 3",',
        '  "megapascal * meter ** 0.5", "degree_Celsius", "kelvin", "hour", "minute" and "second".',
        '- Write "dimensionless" for a value without a unit, such as a Poisson\'s ratio.',
        "- A unit is unit names joined by *, / and spaces, with at most one short power such as ** 3 or ** -1.",
        '- No number may come before a unit name: write "second ** -1", not "1/s".',
        '- Do not use superscripts such as m², or middle dots such as MPa·m: write "meter ** 2" and',
        '  "megapascal * meter".',
        "- A unit has at most 100 characters.",
        '- When the paper gives a Vickers hardness in HV, also with a load such as HV0.5 or HV10, write "HV". When it',
        '  gives the hardness in MPa or GPa, keep that unit, for example 4.9 with "gigapascal".',
        "",
        "## Test conditions",
        "- Give the test temperature when the paper states one, with the paper's own number and unit. Room",
        '  temperature is 23 "degree_Celsius". When the paper states no test temperature, write null and null.',
        '- statistic: "mean" when the paper calls the value an average or a mean, "median" when it calls it a',
        '  median, "lower" and "upper" for the two ends of a range, and "percentile" for a percentile such as D90',
        "  (with percentile 90). Otherwise null.",
        "- measurement_group: null, unless the paper names a condition that sets apart several values of the same",
        '  material and property, such as two grain sizes, one measured by "EBSD" and one by "optical microscopy".',
        "",
        "## Properties",
        "- Use only these names. validate refuses any other name. Some names have a note on what they mean:",
        *_property_lines(),
        "- When no name fits a value, leave the value out. Do not write a value of one phase, such as a volume",
        "  fraction, a phase size or a lattice parameter.",
        "",
        "## Sources",
        "- Every measurement needs a source: where the value is in the paper, so that it can be found again. Use the",
        "  first of these that fits:",
        '  1. "Table N" when the value is in table N, such as "Table 2". Start it with the word "Table".',
        "  2. A short exact quote: words copied exactly from the sentence that gives the value, at most about 25",
        '     words. Do not start a quote with "Table" or "Fig".',
        "  3. The heading of the section that gives the value, written exactly as in the paper, with its number when",
        '     it has one, such as "3.2. Mechanical Properties".',
        '  4. "Figure N", only when the paper gives the value in figure N and nowhere in its text.',
        "",
        "# Process kind names",
        ", ".join(PROCESS_KINDS),
        "",
        "# Worked examples",
        "The two examples below are expert annotations of two other papers, written in this format. You do not see",
        "those papers. The examples show the shape of an annotation and its level of detail. A few of their",
        "descriptions are longer than one sentence, and a few of their sources hold an expert's note after a quote.",
        "In your annotation, follow the rules above instead.",
        "",
        "\n\n".join(_example_block(example_id) for example_id in example_ids),
    ]
    return "\n".join(lines)


# --- The loop ---


def run_extractor(client, paper_text: str, example_ids: tuple[str, str]) -> tuple[dict, dict | None]:
    """Let the model annotate one paper, and return (record, annotation).

    The annotation is {"materials": [...]} when a valid submit ended the paper, and None otherwise. The record is one
    line of extract.jsonl:
    - model, and ok (True only after a valid submit);
    - stop: how the paper ended, one of "submitted", "turn_limit", "refusal", "max_tokens", "empty_reply" and
      "api_error";
    - n_turns (replies received; a failed API call is not a turn), n_validations (validate calls that ran) and
      n_submits (submit calls, valid or not);
    - validator_errors: one list for each check that failed, in order, each list cut to its first 20 errors of at
      most 300 characters each;
    - counts: the materials, measurements and process events of the submitted annotation, or None;
    - the four token counts summed over every turn, and cost_usd computed from them with OPUS_PRICES;
    - error: why the paper failed, or None. A refusal has no error, as in agent.py.
    An API error that would fail every paper, such as a bad key, is raised. It carries the record of the paper so
    far as its attribute partial_record, with stop "api_error" and the cost of the turns before it.
    """
    record = {
        "model": MODEL,
        "ok": False,
        "stop": None,
        "n_turns": 0,
        "n_validations": 0,
        "n_submits": 0,
        "validator_errors": [],
        "counts": None,
        **dict.fromkeys(USAGE_KEYS, 0),
        "cost_usd": 0.0,
        "error": None,
    }
    system = [{"type": "text", "text": system_prompt(example_ids), "cache_control": {"type": "ephemeral"}}]
    paper = {"type": "text", "text": f"<paper>\n{paper_text}\n</paper>", "cache_control": {"type": "ephemeral"}}
    messages = [{"role": "user", "content": [paper, {"type": "text", "text": INSTRUCTION}]}]
    while record["n_turns"] < MAX_TURNS:
        try:
            response, error = _create(client, system, messages)
        except Exception as caught:
            # An error that would fail every paper. The turns so far were paid for, so their record goes with it.
            caught.partial_record = _finish(record, "api_error", describe_error(caught))
            raise
        if response is None:
            return _finish(record, "api_error", error), None
        _add_turn(record, response)
        if response.stop_reason == "refusal":
            return _finish(record, "refusal"), None
        if response.stop_reason == "max_tokens":
            return _finish(record, "max_tokens", CUT_OFF), None
        if not response.content:
            # The API rejects an empty assistant message. Sending this reply back would fail with a bad request,
            # which stops the whole run, so the paper ends here.
            return _finish(record, "empty_reply", "empty reply"), None
        messages.append({"role": "assistant", "content": response.content})
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": NO_TOOL_CALL})
            continue
        results = []
        for call in calls:
            if call.name == "validate":
                results.append(_run_validate(call, record))
                continue
            if call.name != "submit":
                text = f"There is no tool called {call.name}. The tools are validate and submit."
                results.append(_tool_result(call.id, text, is_error=True))
                continue
            record["n_submits"] += 1
            errors = _check(call.input, record)
            if not errors:
                return _finish(record, "submitted", annotation=call.input), call.input
            next_step = "The annotation was not submitted, because it is not valid."
            results.append(_tool_result(call.id, _errors_text(errors, next_step, "call submit again"), is_error=True))
        messages.append({"role": "user", "content": results})
    return _finish(record, "turn_limit", f"no valid submit within {MAX_TURNS} turns"), None


def _create(client, system: list[dict], messages: list[dict]):
    """One model turn: (response, None), or (None, error) when no reply came twice. Other errors raise.

    The request streams, and the reply is the stream's final message. No reply came when a retryable error was
    raised (see _may_retry), or when the final message has no stop_reason because the stream ended before its
    message_stop event. A retry sends exactly the same request, because a call that got no reply added nothing to
    the messages. Only the stream calls are inside the try, so an error of our own code is never retried.
    """
    request = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": EFFORT},
        "system": system,
        "tools": TOOLS,
        "messages": messages,
        "cache_control": {"type": "ephemeral"},
    }
    error = None
    for _ in range(MAX_ATTEMPTS):
        try:
            with client.messages.stream(**request) as stream:
                response = stream.get_final_message()
        except (anthropic.APIError, *_STREAM_READ_ERRORS) as caught:
            if not _may_retry(caught):
                raise
            error = describe_error(caught)
            continue
        if response.stop_reason is None:
            error = NO_MESSAGE_STOP
            continue
        return response, None
    return None, error


# The error types of an error event that the API sends inside a stream that has already started, when it fails on
# its side. They mean the same as the statuses 429, 5xx and 529 that answer.is_retryable retries before a stream
# starts. Any other error type inside a stream is raised.
_STREAM_RETRYABLE_TYPES = {"overloaded_error", "api_error", "rate_limit_error", "timeout_error"}
# The errors that the SDK raises, unwrapped, while it reads a stream that has already started. Each one means that no
# complete reply came, so each is retried:
# - httpx2.TransportError: the connection dropped or timed out while the stream was read;
# - httpx2.DecodingError: the body could not be decoded, such as a broken gzip stream;
# - AssertionError: get_final_message found no message, because a 200 stream sent no event at all;
# - ValueError and RuntimeError: the SDK's accumulator got events it cannot put together, such as a delta before
#   message_start.
# _create catches them only around the stream calls, never around our own code.
_STREAM_READ_ERRORS = (httpx2.TransportError, httpx2.DecodingError, AssertionError, ValueError, RuntimeError)


def _may_retry(error: Exception) -> bool:
    """Say whether a call that got no complete reply may be tried again. Any other error is raised.

    - A retryable API error, as in answer.py: a dropped connection, a timeout, a rate limit or a server error.
    - An error event inside a stream that had already started. The stream's HTTP status was 200, so the SDK raises
      a plain APIStatusError with status_code 200, and the event's body names the type. Worked example: an event
      of type "overloaded_error" is retried, and one of type "invalid_request_error" is raised.
    - A transport error of httpx2 (the SDK's HTTP library) while the stream is read, such as a dropped connection.
      The SDK wraps such an error as APIConnectionError only while it opens the stream, not while it reads it.
    - Any other of _STREAM_READ_ERRORS, the rare failures of the SDK's stream reader.
    """
    if isinstance(error, _STREAM_READ_ERRORS):
        return True
    if isinstance(error, anthropic.APIStatusError) and error.status_code == 200:
        return error.type in _STREAM_RETRYABLE_TYPES
    return is_retryable(error)


def _add_turn(record: dict, response) -> None:
    """Count one turn, and add its model and its tokens to the record."""
    record["n_turns"] += 1
    record["model"] = getattr(response, "model", MODEL)
    for key, n in usage_of(response).items():
        record[key] += n


def _finish(record: dict, stop: str, error: str | None = None, annotation: dict | None = None) -> dict:
    """Close the record with its stop, its error, the counts of a submitted annotation and the cost of every turn.

    The cost is computed once from the summed tokens, so no rounding piles up from turn to turn.
    """
    usage = {key: record[key] for key in USAGE_KEYS}
    return record | {
        "ok": stop == "submitted",
        "stop": stop,
        "counts": annotation_counts(annotation) if annotation is not None else None,
        "cost_usd": cost_usd(usage, OPUS_PRICES),
        "error": error,
    }


def _run_validate(call, record: dict) -> dict:
    """Run one validate call and return its tool_result. A call past the budget is not run."""
    if record["n_validations"] >= MAX_VALIDATIONS:
        return _tool_result(call.id, BUDGET_USED_UP, is_error=True)
    record["n_validations"] += 1
    left = MAX_VALIDATIONS - record["n_validations"]
    errors = _check(call.input, record)
    if errors:
        text = _errors_text(errors, "The annotation is not valid.", "call validate again")
        return _tool_result(call.id, f"{text}\nValidate calls left: {left}.", is_error=True)
    counts = annotation_counts(call.input)
    text = (
        f"The annotation is valid: {_count(counts['materials'], 'material')}, "
        f"{_count(counts['measurements'], 'measurement')} and {_count(counts['events'], 'process event')}. "
        f"If it holds every value of the paper, call submit with this same annotation. Validate calls left: {left}."
    )
    return _tool_result(call.id, text)


def _check(annotation, record: dict) -> list[str]:
    """Check one tool input as data, and keep the errors of a failed check in the record.

    A tool input that is not a JSON object gets one error here. validate_annotation itself reports an object that
    lacks "materials" ("materials: is missing; ...") and every other problem, and never raises on JSON data.
    """
    if isinstance(annotation, dict):
        errors = validate_annotation(annotation, allowed_properties=MATERIAL_PROPERTIES)
    else:
        found = _JSON_WORDS.get(type(annotation), type(annotation).__name__)
        errors = [f'annotation: must be an object such as {{"materials": [...]}}, not {found}']
    if errors:
        kept = errors[:MAX_RECORDED_ERRORS]
        record["validator_errors"].append([error[:MAX_RECORDED_ERROR_CHARS] for error in kept])
    return errors


# The JSON names of the Python types that a tool input can have, for the error about an input that is not an object.
_JSON_WORDS = {
    list: "a list",
    str: "a string",
    int: "a number",
    float: "a number",
    bool: "true or false",
    type(None): "null",
}


def _errors_text(errors: list[str], first_line: str, next_step: str) -> str:
    """The result of a failed check: what happened, then every error on its own line.

    Worked example, for one unreadable unit:
        The annotation is not valid. Fix this 1 error, then call validate again with the whole annotation.
        - materials[0].measurements[0].unit: cannot read 'megapascalz' as a unit (...)
    """
    fix = "this 1 error" if len(errors) == 1 else f"each of these {len(errors)} errors"
    header = f"{first_line} Fix {fix}, then {next_step} with the whole annotation."
    return "\n".join([header, *(f"- {error}" for error in errors)])


def _count(n: int, word: str) -> str:
    """A count with its word, such as "1 material" or "3 materials"."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _tool_result(call_id: str, content: str, is_error: bool = False) -> dict:
    result = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    if is_error:
        result["is_error"] = True
    return result


# --- The driver: many papers, a budget, a resume and a calibration gate ---

EXTRACT_FILE = "extract.jsonl"
ANNOTATION_DIR = "annotations"
CALIBRATION_FILE = "calibration.json"
ANSWER_GATE_FILE = "answer_gate.json"
MIN_CALIBRATION_PRECISION = 0.80
# The two stops of a candidate that is skipped before extraction, for free. Neither is final (ruling R22): every run
# computes the skips again from the plan of now, so a paper that is no longer skipped is extracted.
SKIPPED_STOP = "skipped_collision_cost"  # it would remove more than collision.MAX_REMOVED_PER_PAPER distractors
SKIPPED_COLLISION_STOP = "skipped_collision"  # it studies an alloy of a promoted paper
SKIP_STOPS = (SKIPPED_STOP, SKIPPED_COLLISION_STOP)
# The fields of a skip line that hold its reason. A rerun writes a new skip line only when one of them changes.
SKIP_FIELDS = ("stop", "removed_estimate", "studies_promoted")


def share_text(share: float) -> str:
    """Write a share with two decimals, or with more when two decimals would round it up to the stop value 0.80.

    So a refusal or a STOP line never says "0.80 is under 0.80". Worked example: 0.75 is "0.75", 0.8 is "0.80", and
    239/300 (0.79667) is "0.797", because "0.80" would hide that it is under 0.80. calibrate.py writes its shares with
    this function too.
    """
    for digits in range(2, 7):
        text = f"{share:.{digits}f}"
        if share >= MIN_CALIBRATION_PRECISION or float(text) < MIN_CALIBRATION_PRECISION:
            return text
    return repr(share)


def calibration_incomplete_text(n_incomplete: int, n_papers: int) -> str:
    """The reason for an incomplete calibration, such as "calibration incomplete: 17 of 19 gold papers have no
    finished extraction; run the gold extraction again". calibrate.py prints the same words in its STOP line."""
    return (
        f"calibration incomplete: {n_incomplete} of {n_papers} gold papers have no finished extraction; run the gold"
        " extraction again"
    )


# A function that annotates one paper: (paper_id, paper_text) -> (record, annotation). Tests pass a fake one,
# and a real run passes a lambda that calls run_extractor with a client.
Extractor = Callable[[str, str], tuple[dict, dict | None]]


def gold_jobs(data_dir: Path) -> list[tuple[str, str]]:
    """The 19 gold papers as (paper_id, text), read from papers/gold/<paper_id>.md."""
    return [
        (paper_id, (data_dir / "papers" / "gold" / f"{paper_id}.md").read_text(encoding="utf-8"))
        for paper_id in gold_paper_ids()
    ]


def _distractor_texts(data_dir: Path) -> dict[str, str]:
    """The papers now in papers/distractors, by pmcid."""
    folder = data_dir / "papers" / "distractors"
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.md"))}


def candidate_plan(data_dir: Path) -> list[dict]:
    """The candidates that passed the quality score, in the order they should be extracted, with their skips.

    Each entry has:
    - paper_id, total (the rubric total) and likely_alloys (sorted);
    - removed_estimate: how many of the distractors now in papers/distractors would leave the corpus if this paper
      became a gold paper;
    - studies_promoted: [alloy key, mentions] when the paper studies an alloy of a paper promoted so far
      (collision.promoted_alloy_keys), else None. promote would drop such a paper as a collision anyway;
    - skip: the stop of the free skip line that the paper gets instead of an extraction, or None when it is
      extracted. It is SKIPPED_COLLISION_STOP when the paper studies a promoted alloy, else SKIPPED_STOP when it
      would remove more than collision.MAX_REMOVED_PER_PAPER distractors. The collision comes first, as in promote.
    The order is fewest removed distractors first, then the higher rubric total, then paper_id. Worked example:
    a candidate that removes 0 distractors goes before one that removes 1, even when its total is lower.
    The plan is computed from the files of now, so it changes when promote removes distractors or promotes papers.
    """
    lines = list(latest_by(read_jsonl(silver_path(data_dir, SCORES_FILE))).values())
    threshold = gold_threshold(lines)
    distractors = _distractor_texts(data_dir)
    promoted = collision.promoted_alloy_keys(data_dir)
    plan = []
    for line in lines:
        if line["kind"] != "candidate" or not candidate_passes(line, threshold):
            continue
        text = candidate_text(data_dir, line["paper_id"])
        alloys = collision.likely_alloys(text)
        removed = len(collision.removed_distractors(alloys, distractors))
        hit = collision.studies_any(text, promoted)
        if hit is not None:
            skip = SKIPPED_COLLISION_STOP
        elif removed > collision.MAX_REMOVED_PER_PAPER:
            skip = SKIPPED_STOP
        else:
            skip = None
        plan.append(
            {
                "paper_id": line["paper_id"],
                "total": line["total"],
                "likely_alloys": sorted(alloys),
                "removed_estimate": removed,
                "studies_promoted": list(hit) if hit is not None else None,
                "skip": skip,
            }
        )
    return sorted(plan, key=lambda e: (e["removed_estimate"], -e["total"], e["paper_id"]))


def plan_skips(plan: list[dict]) -> dict[str, dict]:
    """The skip-line fields (SKIP_FIELDS) of each skipped entry of a candidate plan, by paper_id, for run_extraction.

    Worked example: an entry with skip "skipped_collision_cost" and removed_estimate 6 gives
    {"stop": "skipped_collision_cost", "removed_estimate": 6, "studies_promoted": None}.
    """
    return {
        entry["paper_id"]: {"stop": entry["skip"], **{key: entry[key] for key in SKIP_FIELDS[1:]}}
        for entry in plan
        if entry["skip"] is not None
    }


def skip_reason(line: dict) -> str:
    """Why a paper was skipped, from its skip line or plan_skips entry.

    Worked examples: "it would remove 6 distractors", or, for a paper that writes Al0.3CoCrFeNi 5 times while that
    alloy is promoted, "it studies the promoted alloy Al0.070Co0.233Cr0.233Fe0.233Ni0.233 (5 mentions)".
    """
    if line["stop"] == SKIPPED_COLLISION_STOP:
        key, n = line["studies_promoted"]
        return f"it studies the promoted alloy {key} ({n} mentions)"
    return f"it would remove {line['removed_estimate']} distractors"


def is_final(line: dict) -> bool:
    """True when a paper's latest extract line ends it for good: a reply was received (ruling R10).

    An api_error line got no reply, so the paper is tried again. A skip line is computed again on every run
    (ruling R22), so it is not final either.
    """
    return line["stop"] != "api_error" and line["stop"] not in SKIP_STOPS


def calibration_problem(data_dir: Path) -> str | None:
    """Why candidates may not run yet, or None when the calibration passed.

    silver/calibration.json must exist, its precision must be at least 0.80, and it must say "passed": true.
    calibrate.py writes passed true only when every gold paper has a finished extraction and the precision is at
    least 0.80 (rulings R3 and R16). The reason names the problem that applies, checked in this order: the file is
    missing; the calibration is incomplete ("n_incomplete" above 0); there is no precision; the precision is under
    0.80; passed is not true. Worked examples: precision 0.79 is refused, and so is precision 0.85 with passed false,
    which is what a gold run cut short by the budget after 2 papers gives.
    """
    path = silver_path(data_dir, CALIBRATION_FILE)
    if not path.exists():
        return f"{path} is missing: run the gold papers and the calibration first"
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("n_incomplete"):
        return calibration_incomplete_text(
            calibration["n_incomplete"], calibration.get("n_papers", len(gold_paper_ids()))
        )
    precision = calibration.get("precision")
    if precision is None:
        return f"{path} has no precision"
    if precision < MIN_CALIBRATION_PRECISION:
        return f"calibration precision {share_text(precision)} is under {MIN_CALIBRATION_PRECISION:.2f}"
    if calibration.get("passed") is not True:
        return f"the calibration did not pass (passed is {json.dumps(calibration.get('passed'))} in {CALIBRATION_FILE})"
    return None


def answer_gate_problem(data_dir: Path) -> str | None:
    """Why candidates may not run yet, or None when the answer gate passed on the 13 test gold papers.

    The answer gate (gate.py) replaced the calibration gate on 2026-11-30, after the calibration stopped twice: it
    measures whether the questions that survive the text, blind and judge checks have the experts' answers, instead
    of whether the extractor writes the experts' style. Only silver/answer_gate.json decides, and only when it is the
    test report and says "passed": true; calibration.json is kept as a record and no longer opens anything.
    Worked examples: no file is refused; a dev report is refused even with passed true; a test report with passed
    false is refused with its accuracy; a test report with passed true lets the candidates run.
    """
    path = silver_path(data_dir, ANSWER_GATE_FILE)
    if not path.exists():
        return f"{path} is missing: run the answer gate on the 13 test gold papers first"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("split") != "test":
        return f"{ANSWER_GATE_FILE} is not the report of the test gold papers (split is {report.get('split')!r})"
    if report.get("passed") is not True:
        return (
            f"the answer gate did not pass (accuracy {report.get('accuracy')}, comparable {report.get('comparable')})"
        )
    return None


def run_extraction(
    jobs: list[tuple[str, str]],
    kind: str,
    data_dir: Path,
    budget_usd: float,
    extractor: Extractor,
    max_new: int | None = None,
    skip: dict[str, dict] | None = None,
) -> dict:
    """Run the extractor over the jobs in order and return a summary.

    One line {"paper_id", "kind", **record} is appended to extract.jsonl per paper, and annotations/<id>.json is
    written when the record is ok. A reply that was received is final, so a rerun skips every paper whose latest
    line is final (is_final). The budget is the sum of cost_usd over ALL lines of this kind, including old
    api_error lines. The run stops before the next paper once that sum reaches the budget. Worked example: with
    budget 1.5 and papers that cost 1.0 each, two papers run (1.0 is under 1.5, 2.0 is not).

    skip maps a candidate id to the fields of its skip line (plan_skips). Such a paper is not extracted. It gets a
    free line with those fields, and it counts neither for the budget nor for max_new. A skip line is not final:
    the caller computes the skips again on every run. A paper that is no longer in skip is extracted, and one that
    is still in skip gets a new line only when its fields changed. Worked example: a paper skipped with estimate 6
    keeps its one line while the estimate stays 6, gets a second line when it becomes 7, and is extracted when it
    drops to 5.
    If the extractor raises with a partial_record on the error (run_extractor does this for an API error that
    would fail every paper), that record is appended first, so the cost of its paid turns stays in the budget.
    max_new is the most papers sent to the extractor in this run.
    """
    extract_path = silver_path(data_dir, EXTRACT_FILE)
    lines = [line for line in read_jsonl(extract_path) if line["kind"] == kind]
    done = latest_by(lines)
    spent_before = spent_usd(lines)
    spent, n_run, stopped = spent_before, 0, ""
    new_lines = []
    for paper_id, text in jobs:
        latest = done.get(paper_id)
        if latest is not None and is_final(latest):
            continue
        if skip is not None and paper_id in skip:
            fields = skip[paper_id]
            if latest is not None and all(latest.get(key) == fields.get(key) for key in SKIP_FIELDS):
                continue  # skipped for the same reason as last time, so the line that is there still holds
            line = {"paper_id": paper_id, "kind": kind, "ok": False, "cost_usd": 0.0, **fields}
        else:
            if max_new is not None and n_run >= max_new:
                stopped = "max_new"
                break
            if spent >= budget_usd:
                stopped = "budget"
                break
            try:
                record, annotation = extractor(paper_id, text)
            except Exception as caught:
                partial = getattr(caught, "partial_record", None)
                if partial is not None:
                    append_jsonl(extract_path, {"paper_id": paper_id, "kind": kind, **partial})
                raise
            n_run += 1
            spent += record["cost_usd"]
            if record["ok"] and annotation is not None:
                # The annotation goes first. A crash between the two writes then leaves no line, and the paper is redone.
                _atomic_write_text(
                    silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json"),
                    json.dumps(annotation, indent=2, ensure_ascii=False) + "\n",
                )
            line = {"paper_id": paper_id, "kind": kind, **record}
        append_jsonl(extract_path, line)
        new_lines.append(line)
    summary = {
        "stopped": stopped,
        "n_run": n_run,
        "new_lines": new_lines,
        "this_run_usd": spent - spent_before,
        "total_usd": spent,
        "budget_usd": budget_usd,
    }
    write_json(
        silver_path(data_dir, f"cost_extract_{kind}.json"),
        {k: summary[k] for k in ("this_run_usd", "total_usd", "budget_usd")},
    )
    return summary


def _line_text(line: dict) -> str:
    """One report line, such as "PMC123: submitted after 4 turns, 2 validations, $0.84"."""
    if line["stop"] in SKIP_STOPS:
        return f"{line['paper_id']}: skipped, {skip_reason(line)}"
    return (
        f"{line['paper_id']}: {line['stop']} after {line['n_turns']} turns, "
        f"{line['n_validations']} validations, ${line['cost_usd']:.2f}"
    )


def _print_dry_run(data_dir: Path, kind: str, jobs: list[tuple[str, str]], plan: list[dict], max_new: int | None):
    """Print what a real run would do, without any API call. The estimate is the mean gold cost times the count.

    A paper is "done" when its latest line is final (is_final). A paper with only a skip line is shown with the
    skip of now, because a real run computes the skips again too. For candidates, a last line counts the skips,
    such as "papers skipped: 2 (1 would remove more than 5 distractors, 1 studies a promoted alloy)".
    """
    lines = read_jsonl(silver_path(data_dir, EXTRACT_FILE))
    latest = latest_by([line for line in lines if line["kind"] == kind])
    info_by_id = {entry["paper_id"]: entry for entry in plan}
    skips = plan_skips(plan)
    limit = collision.MAX_REMOVED_PER_PAPER
    planned = 0
    skipped: Counter[str] = Counter()
    print(
        f"plan for {kind} papers (a paper is skipped when it studies an alloy of a promoted paper, or when it would"
        f" remove more than {limit} distractors):"
    )
    for paper_id, _ in jobs:
        info = info_by_id.get(paper_id)
        detail = f" (total {info['total']}, would remove {info['removed_estimate']})" if info else ""
        if paper_id in latest and is_final(latest[paper_id]):
            status = "done"
        elif paper_id in skips:
            status = f"skipped, {skip_reason(skips[paper_id])}"
            skipped[skips[paper_id]["stop"]] += 1
        else:
            status = "planned"
            planned += 1
        print(f"  {paper_id}{detail}: {status}")
    if kind == "candidate":
        n_promoted = skipped[SKIPPED_COLLISION_STOP]
        print(
            f"papers skipped: {skipped.total()} ({skipped[SKIPPED_STOP]} would remove more than {limit} distractors,"
            f" {n_promoted} {'studies' if n_promoted == 1 else 'study'} a promoted alloy)"
        )
    if max_new is not None:
        planned = min(planned, max_new)
    gold_costs = [line["cost_usd"] for line in lines if line["kind"] == "gold"]
    print(f"papers to extract: {planned}")
    if gold_costs:
        mean = sum(gold_costs) / len(gold_costs)
        print(f"estimated cost: ${mean * planned:.2f} (${mean:.2f} mean over {len(gold_costs)} gold lines)")
    else:
        print("estimated cost: unknown, because there are no gold lines in extract.jsonl yet")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Silver step 2: extract the annotations of the gold and candidate papers."
    )
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--gold", action="store_true", help="the 19 gold papers, for calibration")
    which.add_argument("--candidates", action="store_true", help="the candidates that passed the quality score")
    parser.add_argument("--budget-usd", type=float, default=None, help="stop before the next paper once this is spent")
    parser.add_argument("--max-new", type=int, default=None, help="the most papers sent to the model in this run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and an estimated cost, call nothing")
    args = parser.parse_args(argv)
    if args.budget_usd is None and not args.dry_run:
        parser.error("--budget-usd is required unless --dry-run")

    kind = "gold" if args.gold else "candidate"
    problem = None if args.gold else answer_gate_problem(args.data)
    plan: list[dict] = []
    skip: dict[str, dict] | None = None
    if args.gold:
        jobs = gold_jobs(args.data)
    else:
        plan = candidate_plan(args.data)
        jobs = [(entry["paper_id"], candidate_text(args.data, entry["paper_id"])) for entry in plan]
        skip = plan_skips(plan)

    if args.dry_run:
        if problem:
            print(f"note: candidates would be refused now: {problem}")
        _print_dry_run(args.data, kind, jobs, plan, args.max_new)
        return
    if problem:
        print(f"refused: {problem}")
        raise SystemExit(1)

    client = anthropic.Anthropic()
    summary = run_extraction(
        jobs,
        kind,
        args.data,
        args.budget_usd,
        lambda paper_id, text: run_extractor(client, text, example_ids_for(paper_id)),
        max_new=args.max_new,
        skip=skip,
    )
    for line in summary["new_lines"]:
        print(_line_text(line))
    if summary["stopped"]:
        print(f"stopped early: {summary['stopped']}")
    print(cost_line(summary["this_run_usd"], summary["total_usd"], summary["budget_usd"]))


if __name__ == "__main__":
    main()
