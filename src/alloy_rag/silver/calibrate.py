"""Calibration: how often the silver extractor writes the same rows as the LitXBench experts, on the 19 gold papers.

The extractor (silver/extract.py) first runs on the 19 gold papers, whose expert annotations we already have. Its
annotation of each paper and the experts' annotation go through the same row builder, and only the rows that can
become questions are compared (questions.select_rows: material level, one exact or approximate number). This
number decides whether the extractor runs on the candidate papers, which costs money.

When does an extracted row match an expert row? Both must belong to the same paper and have the same composition key
and the same property. The extracted value, converted into the expert's unit, must be within the scorer's tolerance
of the expert value (0.5 % for an exact expert value, 2 % for an approximate one). Three more fields must agree,
because a silver question prints them (questions.py writes "annealed at 700 °C for 72 h, tested at 77 K, upper end of
the reported range"):
- the test temperature, in kelvin, within 0.5 K;
- the process: the event kinds in order, each event's temperature in kelvin rounded to 1 K, and each event's duration
  in hours within 1 % (ruling R15). Cut steps and a first Mixing step are left out (see process_signature);
- the statistic: the pair (statistic, percentile), such as ("upper", None) or ("percentile", 90.0) (ruling R15).

There are two ways to compare these three fields (controller rulings R11, R14 and R15):

- Lenient, the default, which the stop rule uses. The experts often left a field empty where the paper gives it:
  the test temperature of many room-temperature tests, and many process temperatures. The extractor writes these in
  (23 °C for room temperature). A missing field is not a wrong label, so the lenient match forgives it:
  - An empty test temperature on one side matches 23 °C on the other side (LitXBench's ROOM_TEMPERATURE, 296.15 K,
    within 0.5 K). Any other temperature against an empty one is still a miss: 25 °C against empty is a miss.
  - An event temperature or an event duration that is empty on either side matches. The event kinds must still be
    the same, in the same order, two given temperatures must still be equal after rounding to 1 K, and two given
    durations must still be within 1 %. So 72 h against 24 h is a miss, and 72 h against no duration matches.
  - An empty statistic on either side matches. Two given statistics must be the same, and so must their
    percentiles. So "upper" against "lower" is a miss, and "mean" against no statistic matches.
  - The process leaves out sample and surface preparation steps, such as Grinding, Polishing and UltrasonicBath
    (PREP_KINDS, ruling R14). They prepare a sample's surface and do not change the bulk alloy, so a chain that
    names them and one that does not describe the same material.
- Strict, the spec's literal rule: an empty field matches only an empty field. An empty test temperature, event
  temperature, event duration or statistic matches only an empty one, and a preparation step on one side only is a
  miss. Two given values must agree with the same tolerances as above.
The report shows both, so the owner can see how much the leniency adds.

Precision is the share of extracted rows that match some expert row; a row that matches nothing is a wrong label.
Recall is the share of expert rows that some extracted row matches; low recall only means fewer questions. Matching
is "any match": a row counts as matched when at least one row on the other side matches it.

Worked example (from the spec): the experts have 20 rows for a paper, and the extractor writes 18, of which 16
match. Precision is 16/18 = 0.89 and recall is 16/20 = 0.80. The totals add up the counts of the papers of a group
(the 13 test papers, the 6 dev papers, or all 19) before dividing, so a paper with many rows weighs more than a paper
with few. A paper that the extractor did not finish
adds no extracted row, but all its expert rows count for recall, and it is listed as a failure.

The stop rule. The calibration passes only when it is complete and the lenient precision of the 13 test gold
papers is at least 0.80 (calibration v2: the extractor's rules and examples come from the 6 dev papers).
It is complete when every gold paper has a finished extraction (ruling R16): a paper with no extract line
("not_run"), an ok line whose annotation file is gone ("annotation_missing") or a last line "api_error" makes it
incomplete. Worked example: a gold run that the budget stopped after 2 papers has precision 1.0 on those 2 papers,
but 17 papers are "not_run", so it does not pass. Other stops, such as "turn_limit" or "refusal", are real failures
of the extractor: they lower recall and do not block a pass. silver/extract.py refuses the candidate papers unless
silver/calibration.json says "passed": true and its precision is at least 0.80.

The report holds numbers, paper ids and field names only. It never holds paper text, event descriptions or quote
sources, so its markdown can be committed.

Run it with: uv run python -m alloy_rag.silver.calibrate --data DATA_V2 --out results/silver-calibration.md
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from litxbench.core.extraction_utils import ROOM_TEMPERATURE
from litxbench.core.units import ureg

from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.data.ground_truth import GroundTruthRow, build_ground_truth
from alloy_rag.questions import _split_measurement_group, select_rows
from alloy_rag.scoring import is_match
from alloy_rag.silver.extract import (
    ANNOTATION_DIR,
    CALIBRATION_FILE,
    EXTRACT_FILE,
    MIN_CALIBRATION_PRECISION,
    calibration_incomplete_text,
    share_text,
)
from alloy_rag.silver.ledger import latest_by, read_jsonl, silver_path, spent_usd, write_json
from alloy_rag.silver.schema import silver_rows
from alloy_rag.splits import GOLD_DEV_PAPER_IDS
from alloy_rag.units import to_gold_unit

# The stop value is the very number that extract.calibration_problem checks, so the two can never disagree.
PRECISION_STOP = MIN_CALIBRATION_PRECISION  # 0.80

# The fields that can differ between two rows of the same alloy and property, in the order a miss reason names them.
FIELDS = ("value", "test_temperature", "process", "statistic")

# Two test temperatures are the same when they are at most 0.5 K apart, so 23 °C (296.15 K) and 296.5 K are the same.
TEST_TEMPERATURE_TOLERANCE_K = 0.5
# LitXBench's own room temperature, 23 °C, in kelvin (296.15 K), converted the same way as in LitXBench's scorer.
ROOM_TEMPERATURE_K = float(ureg.Quantity(ROOM_TEMPERATURE.numeric_value, ROOM_TEMPERATURE.unit).to("kelvin").magnitude)
# Two event durations are the same when they are at most 1 % apart, relative to the expert's duration (ruling R15).
# Worked example: against an expert 72 h, 72.5 h (0.7 % off) and 4320 minutes (exactly 72 h) are the same, and 73 h
# (1.4 % off) is not.
DURATION_TOLERANCE = 0.01

# Process events that the signature leaves out (the brief's rule). A cut only shapes a sample, and a first mixing
# step only prepares the raw materials, so neither one tells two states of an alloy apart. A mixing step later in
# the process stays in the signature.
SKIPPED_EVENT = "Cut"
SKIPPED_FIRST_EVENT = "Mixing"
# Sample and surface preparation steps, which the lenient signature also leaves out (controller ruling R14). They cut
# a sample out, or grind, polish, etch, clean or dry its surface. So they do not change the bulk state of the alloy,
# and the values measured before and after them belong to the same material. The strict signature keeps them.
# Worked example: an expert chain ArcMelting, AsCast, Grinding, Polishing and an extracted chain ArcMelting, AsCast
# have the same lenient signature, (("ArcMelting", None, None), ("AsCast", None, None)).
PREP_KINDS = (
    "ElectricalDischargeMachining",
    "Grinding",
    "Polishing",
    "Etching",
    "AquaRegia",
    "SandBlasting",
    "Degreased",
    "UltrasonicBath",
    "AirDrying",
)

# The stop of a gold paper that has no line in extract.jsonl, and of an ok line whose annotation file is missing.
NOT_RUN = "not_run"
ANNOTATION_MISSING = "annotation_missing"
# The stops that mean a gold paper has no finished extraction yet, so the calibration is incomplete and cannot pass
# (ruling R16). An "api_error" paper got no reply, and the extraction driver runs it again on a rerun.
INCOMPLETE_STOPS = (NOT_RUN, ANNOTATION_MISSING, "api_error")


# --- One row against another ---


def _kelvin(value: str, unit: str) -> float:
    """A temperature as the row builder writes it, such as ("700", "degree_Celsius"), in kelvin (973.15)."""
    return float(ureg.Quantity(float(value), unit).to("kelvin").magnitude)


def _hours(value: str, unit: str) -> float:
    """A duration as the row builder writes it, such as ("30", "minute"), in hours (0.5)."""
    return float(ureg.Quantity(float(value), unit).to("hour").magnitude)


def process_signature(row: GroundTruthRow, strict: bool = False) -> tuple[tuple[str, float | None, float | None], ...]:
    """The process of a row as (event kind, temperature, duration) per event, in order.

    The temperature is in kelvin rounded to 1 K, and the duration is in hours (not rounded); each is None when the
    event has none. Cut events are left out, and so is a Mixing event that comes first once the other steps are left
    out. When lenient (the default), the preparation steps of PREP_KINDS are left out too; strict keeps them.
    Worked example: Mixing, ArcMelting, Cut, then Annealing at 700 °C for 72 h gives
    (("ArcMelting", None, None), ("Annealing", 973.0, 72.0)) in both modes, because 700 °C is 973.15 K, which rounds
    to 973 K. Grinding, ArcMelting, then Polishing gives (("ArcMelting", None, None),) when lenient, and all three
    events when strict.
    """
    skipped = {SKIPPED_EVENT} if strict else {SKIPPED_EVENT, *PREP_KINDS}
    signature = []
    for event in json.loads(row.process_events_json):
        if event["kind"] in skipped:
            continue
        temperature = None
        if event["temperature"]:
            temperature = float(round(_kelvin(event["temperature"], event["temperature_unit"])))
        duration = _hours(event["duration"], event["duration_unit"]) if event["duration"] else None
        signature.append((event["kind"], temperature, duration))
    if signature and signature[0][0] == SKIPPED_FIRST_EVENT:
        signature = signature[1:]
    return tuple(signature)


def _same_value(extracted: GroundTruthRow, expert: GroundTruthRow) -> bool:
    """The extracted value, converted into the expert unit, is within the scorer's tolerance of the expert value.

    Worked example: 0.402 gigapascal becomes 402 megapascal, which is within 0.5 % of an exact 400 megapascal.
    A unit that cannot be converted, such as micrometer for a strength, is a different value.
    """
    if extracted.value_num is None or expert.value_num is None:
        return False
    converted, _ = to_gold_unit(extracted.value_num, extracted.unit, expert.unit)
    return converted is not None and is_match(converted, expert.value_num, expert.qualifier)


def _test_temperature_kelvin(row: GroundTruthRow) -> float | None:
    return _kelvin(row.test_temperature, row.test_temperature_unit) if row.test_temperature else None


def _same_test_temperature(extracted: GroundTruthRow, expert: GroundTruthRow, strict: bool) -> bool:
    """Both test temperatures are empty, or both are given and at most 0.5 K apart.

    When lenient, an empty one also matches a given one that is room temperature (23 °C within 0.5 K).
    Worked example: an empty expert test temperature matches an extracted 23 °C when lenient, but not when strict;
    against an extracted 25 °C it is a miss either way.
    """
    a, b = _test_temperature_kelvin(extracted), _test_temperature_kelvin(expert)
    if a is None and b is None:
        return True
    if a is not None and b is not None:
        return abs(a - b) <= TEST_TEMPERATURE_TOLERANCE_K
    if strict:
        return False
    given = a if a is not None else b
    return abs(given - ROOM_TEMPERATURE_K) <= TEST_TEMPERATURE_TOLERANCE_K


def _same_or_missing(extracted, expert, strict: bool, same) -> bool:
    """Compare two optional values: both given and same(extracted, expert) is true, or both missing.

    When lenient, a value that is missing on one side also matches any value on the other side.
    """
    if extracted is None or expert is None:
        return (extracted is None and expert is None) or not strict
    return same(extracted, expert)


def _same_duration(extracted_hours: float, expert_hours: float) -> bool:
    return abs(extracted_hours - expert_hours) <= DURATION_TOLERANCE * abs(expert_hours)


def _same_process(extracted: GroundTruthRow, expert: GroundTruthRow, strict: bool) -> bool:
    """The event kinds are the same in order, and so is each event's temperature and duration.

    Two given temperatures must be equal after rounding to 1 K, and two given durations must be within 1 %. When
    lenient, the signatures leave out the preparation steps, and a temperature or a duration that is None on either
    side matches. When strict, None matches only None.
    Worked example: an expert annealing without a temperature or a duration matches an extracted annealing at 700 °C
    for 72 h when lenient, but not when strict. An extracted annealing for 72 h against an expert one for 24 h is a
    miss either way. So is an extracted homogenization in place of the annealing, because the event kinds must be the
    same in order, and so is an extracted chain without the expert's annealing step.
    """
    a, b = process_signature(extracted, strict), process_signature(expert, strict)
    if [kind for kind, _, _ in a] != [kind for kind, _, _ in b]:
        return False
    return all(
        _same_or_missing(ta, tb, strict, lambda x, y: x == y) and _same_or_missing(da, db, strict, _same_duration)
        for (_, ta, da), (_, tb, db) in zip(a, b, strict=True)
    )


def _statistic(row: GroundTruthRow) -> tuple[str | None, float | None]:
    """The row's (statistic, percentile), such as ("upper", None), ("percentile", 90.0) or (None, None).

    The row builder keeps a percentile in measurement_group, as "p90" after the method name when there is one, as in
    "ASTM E-112 optical comparison;p90". It is read with the same function that writes the question text, so the
    calibration compares exactly what a question prints.
    """
    _, percentile = _split_measurement_group(row.measurement_group)
    return (row.statistic or None, float(percentile) if percentile else None)


def _same_statistic(extracted: GroundTruthRow, expert: GroundTruthRow, strict: bool) -> bool:
    """The (statistic, percentile) pairs are equal. When lenient, a row without a statistic on either side matches.

    Worked example: "upper" against "lower" is a miss in both modes, and so is the 90th percentile against the 50th.
    "mean" against no statistic matches when lenient, but not when strict.
    """
    a, b = _statistic(extracted), _statistic(expert)
    if not strict and (a[0] is None or b[0] is None):
        return True
    return a == b


def differing_fields(extracted: GroundTruthRow, expert: GroundTruthRow, strict: bool = False) -> list[str]:
    """The fields among value, test_temperature, process and statistic in which two rows differ, in that order.

    It is meant for two rows of the same alloy and property. Worked example: an extracted 500 MPa annealed at
    750 °C, against an expert 400 MPa annealed at 700 °C, gives ["value", "process"].
    """
    same = {
        "value": _same_value(extracted, expert),
        "test_temperature": _same_test_temperature(extracted, expert, strict),
        "process": _same_process(extracted, expert, strict),
        "statistic": _same_statistic(extracted, expert, strict),
    }
    return [field for field in FIELDS if not same[field]]


def rows_match(extracted: GroundTruthRow, expert: GroundTruthRow, strict: bool = False) -> bool:
    """Say whether an extracted row matches an expert row: the same alloy and property, and no differing field."""
    return (
        extracted.composition_key == expert.composition_key
        and extracted.property == expert.property
        and not differing_fields(extracted, expert, strict)
    )


def miss_reason(row: GroundTruthRow, expert_rows: list[GroundTruthRow], strict: bool = False) -> str:
    """Say why an extracted row matches none of the expert rows of its paper.

    - "composition": no expert row has this alloy (composition key).
    - "property": expert rows have this alloy, but none of them has this property.
    - Otherwise the differing fields of the closest expert row of the same alloy and property, joined by "+". The
      closest row is the one with the fewest differing fields, and the first one in file order on a tie. Worked
      example: against an expert row that differs in the value and one that differs in the value and the process,
      the reason is "value".
    For a row that does match, the closest row has no differing field and the reason is "".
    """
    same_alloy = [expert for expert in expert_rows if expert.composition_key == row.composition_key]
    if not same_alloy:
        return "composition"
    same_property = [expert for expert in same_alloy if expert.property == row.property]
    if not same_property:
        return "property"
    # min returns the first of the rows with the fewest differing fields, which is the first one in file order.
    closest = min((differing_fields(row, expert, strict) for expert in same_property), key=len)
    return "+".join(closest)


def _share(part: int, whole: int) -> float | None:
    """part / whole, or None when whole is 0, because a share of nothing is not 0 and not 1."""
    return part / whole if whole else None


def compare_rows(extracted: list[GroundTruthRow], expert: list[GroundTruthRow], strict: bool = False) -> dict:
    """Compare the question rows of one paper (or of any list of rows) with the experts' question rows.

    It returns n_extracted, n_expert, matched_extracted (extracted rows that match some expert row), matched_expert
    (expert rows that some extracted row matches), precision = matched_extracted / n_extracted, recall =
    matched_expert / n_expert (each None when its denominator is 0), and miss_reasons: a Counter of the reasons of
    the extracted rows that match nothing (see miss_reason). The rows should already have gone through select_rows.
    Worked example: 20 expert rows and 18 extracted rows, of which 16 match, give precision 16/18 and recall 16/20.
    """
    matched_extracted = 0
    miss_reasons: Counter[str] = Counter()
    for row in extracted:
        if any(rows_match(row, expert_row, strict) for expert_row in expert):
            matched_extracted += 1
        else:
            miss_reasons[miss_reason(row, expert, strict)] += 1
    matched_expert = sum(1 for expert_row in expert if any(rows_match(row, expert_row, strict) for row in extracted))
    return {
        "n_extracted": len(extracted),
        "n_expert": len(expert),
        "matched_extracted": matched_extracted,
        "matched_expert": matched_expert,
        "precision": _share(matched_extracted, len(extracted)),
        "recall": _share(matched_expert, len(expert)),
        "miss_reasons": miss_reasons,
    }


# --- The report on the 19 gold papers ---

# The counts that are kept twice in the report, once for the lenient match and once for the strict one ("_strict").
_MATCH_KEYS = ("matched_extracted", "matched_expert", "precision", "recall", "miss_reasons")


def _reasons_dict(reasons: Counter) -> dict[str, int]:
    """The miss reasons as a plain dict, the most frequent first, then by name, so the JSON reads well."""
    return dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0])))


def _both_matches(extracted: list[GroundTruthRow], expert: list[GroundTruthRow]) -> dict:
    """compare_rows with the lenient match, plus the same counts with the strict match under keys ending in _strict."""
    entry = {"n_extracted": len(extracted), "n_expert": len(expert)}
    for suffix, strict in (("", False), ("_strict", True)):
        result = compare_rows(extracted, expert, strict=strict)
        result["miss_reasons"] = _reasons_dict(result["miss_reasons"])
        entry |= {f"{key}{suffix}": result[key] for key in _MATCH_KEYS}
    return entry


def _extracted_rows(data_dir: Path, paper_id: str, line: dict | None) -> tuple[list[GroundTruthRow] | None, str]:
    """The extractor's question rows of one gold paper and the paper's stop. The rows are None when it failed.

    A paper fails when it has no extract line (stop "not_run"), when its last line is not ok (that line's stop, such
    as "refusal"), or when its line is ok but its annotation file is gone (stop "annotation_missing").
    """
    if line is None:
        return None, NOT_RUN
    if not line["ok"]:
        return None, line["stop"]
    path = silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json")
    if not path.exists():
        return None, ANNOTATION_MISSING
    annotation = json.loads(path.read_text(encoding="utf-8"))
    return select_rows(silver_rows(paper_id, annotation)), line["stop"]


def _totals(entries: Iterable[dict]) -> dict:
    """Add up the counts of all papers, then divide, for the lenient and the strict match."""
    entries = list(entries)
    n_extracted = sum(entry["n_extracted"] for entry in entries)
    n_expert = sum(entry["n_expert"] for entry in entries)
    totals: dict = {"n_extracted": n_extracted, "n_expert": n_expert}
    for suffix in ("", "_strict"):
        matched_extracted = sum(entry[f"matched_extracted{suffix}"] for entry in entries)
        matched_expert = sum(entry[f"matched_expert{suffix}"] for entry in entries)
        reasons = sum((Counter(entry[f"miss_reasons{suffix}"]) for entry in entries), Counter())
        totals |= {
            f"matched_extracted{suffix}": matched_extracted,
            f"matched_expert{suffix}": matched_expert,
            f"precision{suffix}": _share(matched_extracted, n_extracted),
            f"recall{suffix}": _share(matched_expert, n_expert),
            f"miss_reasons{suffix}": _reasons_dict(reasons),
        }
    return totals


# The group of gold papers whose precision decides the stop rule (calibration v2). The extractor's rules, worked
# examples and extra property names come from the 6 dev gold papers, so a pass or a stop decided on those papers
# would grade the extractor on what it was taught. The 13 test gold papers never taught it, so they decide.
GATE_GROUP = "test"


def _split_of(paper_id: str) -> str:
    """ "dev" for one of the 6 dev gold papers, "test" for one of the other 13."""
    return "dev" if paper_id in GOLD_DEV_PAPER_IDS else "test"


def calibration_report(data_dir: Path) -> dict:
    """Compare the extractor's rows with the experts' rows on every gold paper, and decide the stop rule.

    It reads the kind "gold" lines of silver/extract.jsonl (the last line of each paper counts) and the annotations
    in silver/annotations/. Both sides go through select_rows. The report has, at the top level, the totals of the
    13 test gold papers, which are the gate: the lenient match (precision, recall, matched counts, miss_reasons) and
    the strict match (keys ending in _strict). groups holds the same totals for "test", "dev" and "all", and
    gate_group names the group at the top level. The report also has n_incomplete (the gold papers, of all 19,
    whose stop is in INCOMPLETE_STOPS), passed, precision_stop, the extraction cost (cost_usd, the sum over all gold
    lines, retried ones included), the failures as [{"paper_id", "stop"}], and papers: the same numbers for each
    gold paper, with its split, ok, stop and cost_usd.
    passed is True only when n_incomplete is 0 and the lenient precision of the test papers is at least 0.80
    (rulings R16 and calibration v2). So a gold run cut short after 2 papers does not pass, even with precision 1.0
    on those 2 papers, and all-wrong dev papers do not block a pass when the test papers are right. A paper that
    ended with a real extractor failure, such as "refusal", lowers recall but does not block a pass.
    """
    lines = [line for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE)) if line["kind"] == "gold"]
    last_lines = latest_by(lines)
    gold_ids = gold_paper_ids()
    expert_by_paper: dict[str, list[GroundTruthRow]] = {paper_id: [] for paper_id in gold_ids}
    for row in select_rows(build_ground_truth()):
        if row.paper_id in expert_by_paper:
            expert_by_paper[row.paper_id].append(row)

    papers = {}
    failures = []
    for paper_id in gold_ids:
        extracted, stop = _extracted_rows(data_dir, paper_id, last_lines.get(paper_id))
        ok = extracted is not None
        cost = spent_usd([line for line in lines if line["paper_id"] == paper_id])
        papers[paper_id] = {"split": _split_of(paper_id), "ok": ok, "stop": stop, "cost_usd": cost} | _both_matches(
            extracted or [], expert_by_paper[paper_id]
        )
        if not ok:
            failures.append({"paper_id": paper_id, "stop": stop})

    groups = {
        "test": _totals(entry for entry in papers.values() if entry["split"] == "test"),
        "dev": _totals(entry for entry in papers.values() if entry["split"] == "dev"),
        "all": _totals(papers.values()),
    }
    totals = groups[GATE_GROUP]
    precision = totals["precision"]
    n_incomplete = sum(1 for entry in papers.values() if entry["stop"] in INCOMPLETE_STOPS)
    report = {
        "precision": precision,
        "recall": totals["recall"],
        "passed": n_incomplete == 0 and precision is not None and precision >= PRECISION_STOP,
        "precision_strict": totals["precision_strict"],
        "recall_strict": totals["recall_strict"],
        "precision_stop": PRECISION_STOP,
        "n_incomplete": n_incomplete,
    }
    # The other totals follow, each key once: the keys above are not written a second time.
    report |= {key: value for key, value in totals.items() if key not in report}
    report |= {"groups": groups, "gate_group": GATE_GROUP}
    return report | {"cost_usd": spent_usd(lines), "n_papers": len(gold_ids), "failures": failures, "papers": papers}


# --- The markdown report and the command ---


def verdict_line(report: dict) -> str:
    """The one-line decision: "PASS", or a STOP line such as "STOP: precision 0.74 is under 0.80; do not run candidates".

    An incomplete calibration comes first, because running the missing gold papers is the next step either way:
    "STOP: calibration incomplete: 17 of 19 gold papers have no finished extraction; run the gold extraction again".
    A share is written by extract.share_text, so 239/300 is "0.797", never "0.80 is under 0.80".
    """
    if report["passed"]:
        return "PASS"
    if report["n_incomplete"]:
        return f"STOP: {calibration_incomplete_text(report['n_incomplete'], report['n_papers'])}"
    if report["precision"] is None:
        return "STOP: there is no extracted row, so there is no precision; do not run candidates"
    return f"STOP: precision {share_text(report['precision'])} is under {PRECISION_STOP:.2f}; do not run candidates"


def _ratio_text(share: float | None, part: int, whole: int) -> str:
    """A share with its counts, such as "0.89 (16/18)", or "none (0/0)" when there is no row to divide by."""
    return f"none ({part}/{whole})" if share is None else f"{share_text(share)} ({part}/{whole})"


def _precision_text(entry: dict, suffix: str = "") -> str:
    return _ratio_text(entry[f"precision{suffix}"], entry[f"matched_extracted{suffix}"], entry["n_extracted"])


def _recall_text(entry: dict, suffix: str = "") -> str:
    return _ratio_text(entry[f"recall{suffix}"], entry[f"matched_expert{suffix}"], entry["n_expert"])


_MATCH_EXPLANATION = """\
## How rows are matched

The extractor's annotation of each gold paper and the experts' annotation are turned into rows by the same row
builder. Only the rows that can become questions are compared: material level, with one exact or approximate number.

An extracted row matches an expert row of the same paper when all of these are the same:

- the alloy (the composition key) and the property;
- the value, after converting the extracted value into the expert's unit, within the scorer's tolerance: 0.5 % of an
  exact expert value, or 2 % of an approximate one;
- the test temperature, in kelvin, within 0.5 K;
- the process: the event kinds in order, each event's temperature in kelvin rounded to 1 K, and each event's
  duration in hours within 1 %. Cut steps and a first Mixing step are left out;
- the statistic: lower, upper, mean or a percentile, with the percentile's number (the 90th is not the 50th).

These are the fields that a silver question prints, as in "annealed at 700 °C for 72 h, tested at 77 K, upper end of
the reported range", so a row that gets one of them wrong would make a question with a wrong label.

Precision is the share of extracted rows that match some expert row. A row that matches nothing is a wrong label.
Recall is the share of expert rows that some extracted row matches. Low recall only means fewer questions.

**What the lenient match forgives, and why.** The experts often left a field empty where the paper gives it. They
left the test temperature empty for many tests at room temperature, and they often left process temperatures empty.
The extractor writes these in: 23 °C for room temperature, and the process temperatures that the paper gives. A
missing field is not a wrong label, so the lenient match does not count it as a miss:

- An empty test temperature on one side matches 23 °C (296.15 K, within 0.5 K) on the other side. Any other
  temperature against an empty one is still a miss, so 25 °C against an empty test temperature does not match.
- An event temperature or an event duration that is empty on either side matches. The event kinds must still be
  the same and in the same order, two given temperatures must still agree to 1 K, and two given durations must still
  agree within 1 %. So an annealing for 72 h against one for 24 h is a miss, and 72 h against no duration matches.
- A statistic that is empty on either side matches. Two given statistics must still be the same, and so must their
  percentiles. So "upper" against "lower" is a miss, and "mean" against no statistic matches.
- The process also leaves out sample and surface preparation steps: {prep_kinds}. These steps cut a sample out, or
  grind, polish, etch, clean or dry its surface. They prepare a sample's surface and do not change the bulk alloy, so
  the values belong to the same material whether a chain names these steps or not. A step that changes the alloy,
  such as an annealing, is never left out: a chain without the expert's annealing is still a miss.

The lenient match never forgives a value that is given on both sides and differs. The strict match is the spec's
literal rule: an empty field matches only an empty field (a test temperature, an event temperature, an event
duration or a statistic), and the process keeps the preparation steps (it leaves out only Cut steps and a first
Mixing step). Two given values must agree with the same tolerances in both modes. **The stop rule uses the lenient precision.** The strict numbers are
shown next to it, so you can see how much the leniency adds.
""".format(prep_kinds=", ".join(PREP_KINDS))

_REASON_EXPLANATION = """\
Each extracted row that matches nothing is counted once, under one reason. "composition" means no expert row has
this alloy. "property" means expert rows have this alloy, but none with this property. Otherwise the reason names
the fields (value, test_temperature, process, statistic) in which the row differs from the closest expert row of the
same alloy and property, joined by "+".
"""

_RISK_NOTE = """\
## Risk

LitXBench was published in April 2026. If Claude Opus 5.5 saw its annotations during training, this calibration
overstates how well the extractor does on new papers.
"""


PAPER_TABLE_HEADER = (
    "| Paper | Split | Stop | Extracted rows | Expert rows | Precision | Recall | Strict precision | Strict recall"
    " | Cost |"
)


def format_report(report: dict) -> str:
    """The calibration report in markdown: numbers, paper ids and field names only, never any text of a paper."""
    stop = f"{PRECISION_STOP:.2f}"
    n_test = sum(entry["split"] == "test" for entry in report["papers"].values())
    n_dev = sum(entry["split"] == "dev" for entry in report["papers"].values())
    if report["passed"]:
        decision = (
            f"**PASS**: every gold paper has a finished extraction, and the lenient precision of the {n_test} test"
            f" gold papers, {share_text(report['precision'])}, is at least {stop}, so the candidate papers may run."
        )
    else:
        decision = f"**{verdict_line(report)}**"
    groups = report["groups"]
    group_rows = [
        (f"Gate ({n_test} test papers)", groups["test"]),
        (f"Tuning ({n_dev} dev papers, not the gate)", groups["dev"]),
        (f"All {report['n_papers']} papers", groups["all"]),
    ]
    lines = [
        f"# Silver calibration on the {report['n_papers']} gold papers",
        "",
        decision,
        "",
        f"The stop rule: the pipeline stops before any candidate paper when the lenient precision of the {n_test} test",
        f"gold papers is under {stop}, or when the calibration is incomplete: when any of the {report['n_papers']} gold",
        "papers has no finished extraction (its stop is not_run, annotation_missing or api_error).",
        "",
        "Why only the test papers decide: the extractor's rules, its worked examples and its extra property names come",
        f"from the {n_dev} dev gold papers. A precision on those papers grades the extractor on what it was taught, so",
        f"it is shown below as tuning and does not decide. The {n_test} test gold papers never taught the extractor.",
        "",
        "## Totals",
        "",
        "The totals add up the rows of the papers before dividing. A share is written with its counts, as matched/all.",
        "The lenient precision of the gate decides the stop rule.",
        "",
        "| Papers | Lenient precision | Lenient recall | Strict precision | Strict recall |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| {name} | {_precision_text(totals)} | {_recall_text(totals)} | {_precision_text(totals, '_strict')}"
            f" | {_recall_text(totals, '_strict')} |"
            for name, totals in group_rows
        ),
        "",
        _MATCH_EXPLANATION,
        "## Per paper",
        "",
        'The stop "submitted" means the paper was extracted. Any other stop is a failure: the paper adds no extracted',
        'row, but its expert rows count for recall. "not_run" (no line in extract.jsonl), "annotation_missing" (an ok',
        'line without its annotation file) and "api_error" (no reply yet) mean the extraction is not finished, so the',
        "calibration is incomplete and cannot pass. Other stops, such as turn_limit or refusal, are real failures of",
        "the extractor: they lower recall and do not block a pass.",
        "",
        PAPER_TABLE_HEADER,
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for paper_id, entry in report["papers"].items():
        lines.append(
            f"| {paper_id} | {entry['split']} | {entry['stop']} | {entry['n_extracted']} | {entry['n_expert']}"
            f" | {_precision_text(entry)}"
            f" | {_recall_text(entry)} | {_precision_text(entry, '_strict')} | {_recall_text(entry, '_strict')}"
            f" | ${entry['cost_usd']:.2f} |"
        )
    lines += ["", "## Extracted rows that match nothing, by reason", "", _REASON_EXPLANATION]
    lenient, strict = report["miss_reasons"], report["miss_reasons_strict"]
    # The dev papers get their own column, so a stop can be diagnosed on the dev rows without opening test rows.
    lenient_dev = groups["dev"]["miss_reasons"]
    reasons = list(dict.fromkeys([*lenient, *strict, *lenient_dev]))
    if reasons:
        lines += [
            f"| Reason | Lenient, gate ({n_test} test papers) | Strict, gate | Lenient, tuning ({n_dev} dev papers) |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| {reason} | {lenient.get(reason, 0)} | {strict.get(reason, 0)} | {lenient_dev.get(reason, 0)} |"
            for reason in reasons
        ]
    else:
        lines.append("No extracted row is a miss.")
    lines += ["", "## Failed papers", ""]
    if report["failures"]:
        lines += [f"- {failure['paper_id']}: {failure['stop']}" for failure in report["failures"]]
    else:
        lines.append("None: every gold paper was extracted.")
    lines += [
        "",
        "## Cost",
        "",
        f"The gold extraction cost ${report['cost_usd']:.2f}: the sum of cost_usd over every gold line of",
        "extract.jsonl, retried lines included.",
        "",
        _RISK_NOTE,
    ]
    return "\n".join(lines)


def _summary_line(report: dict, out: Path) -> str:
    """One line with the numbers of the gate and of all papers, such as "gate, 13 test papers: precision 0.89
    (strict 0.70), recall 0.80 (strict 0.60); all 19 papers: precision 0.85, recall 0.78; failed papers 0, ..."."""

    def text(share: float | None) -> str:
        return "none" if share is None else share_text(share)

    n_test = sum(entry["split"] == "test" for entry in report["papers"].values())
    every = report["groups"]["all"]
    return (
        f"gate, {n_test} test papers: precision {text(report['precision'])}"
        f" (strict {text(report['precision_strict'])}), "
        f"recall {text(report['recall'])} (strict {text(report['recall_strict'])}); "
        f"all {report['n_papers']} papers: precision {text(every['precision'])}, recall {text(every['recall'])}; "
        f"failed papers {len(report['failures'])}, cost ${report['cost_usd']:.2f}; report written to {out}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Silver calibration: compare the extractor's rows with the experts' rows on the 19 gold papers."
    )
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument(
        "--out", type=Path, required=True, help="the markdown report, such as results/silver-calibration.md"
    )
    args = parser.parse_args(argv)

    report = calibration_report(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(format_report(report), encoding="utf-8")
    write_json(silver_path(args.data, CALIBRATION_FILE), report)
    print(_summary_line(report, args.out))
    print(verdict_line(report))


if __name__ == "__main__":
    main()
