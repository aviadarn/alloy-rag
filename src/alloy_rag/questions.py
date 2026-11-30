"""Turn ground-truth rows into test questions, add unanswerable questions, and split papers into dev and test.

These questions are the gold labels for every later score. Two rules matter most:
a question must point to exactly one value in its paper, and it must never contain its own answer.
"""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from litxbench.core.utils import load_transcribed_paper_text_only
from pymatgen.core import Composition

from alloy_rag.data.aliases import HAND_ALIASES, gold_alloy_mentions
from alloy_rag.data.compositions import (
    atomic_fractions,
    composition_key,
    display_formula,
    find_compositions,
)
from alloy_rag.data.ground_truth import GroundTruthRow
from alloy_rag.data.text_format import normalize_markdown

IN_SCOPE_QUALIFIERS = ("EXACT", "APPROXIMATE")
UNANSWERABLE_SHARE = 0.10
DEV_PAPER_COUNT = 6
MIN_DEV_ANSWERABLE = 80
MAX_SPLIT_TRIES = 1000
REVIEW_SAMPLE_SIZE = 50
# The largest L1 distance between atomic fractions at which a paper's formula still names an alloy.
MAX_NAME_DISTANCE = 0.10

# Short symbols for the units of process steps and test conditions.
UNIT_SYMBOLS = {"degree_Celsius": "°C", "kelvin": "K", "hour": "h", "minute": "min", "second": "s"}

# Process kinds whose split CamelCase name reads badly. All others are split, for example "HotExtrusion" -> "hot extrusion".
STEP_NAMES = {
    "VacuumFurnace": "vacuum furnace melting",
    "AsCast": "casting",
    "CastingUnspecified": "casting",
    "Cut": "cutting",
    "Press": "pressing",
    "Degreased": "degreasing",
    "AquaRegia": "aqua regia treatment",
    "UltrasonicBath": "ultrasonic bath cleaning",
    "NonIsothermalAnnealing": "non-isothermal annealing",
    "HotPressingSintering": "hot-press sintering",
}

# Property names that read badly with underscores turned into spaces.
PROPERTY_WORDS = {
    "youngs_modulus": "Young's modulus",
    "vickers_hardness": "Vickers hardness",
    "poissons_ratio_tension": "Poisson's ratio in tension",
    "pugh_ductility_ratio": "Pugh's ductility ratio",
    "yield_strength_tension": "tensile yield strength",
    "yield_strength_compression": "compressive yield strength",
    "fracture_strain_tension": "tensile fracture strain",
    "fracture_strain_compression": "compressive fracture strain",
    "fracture_strain_bending": "bending fracture strain",
    "fracture_strength_compression": "compressive fracture strength",
    "ultimate_strain_compression": "ultimate compressive strain",
    "true_stress_tension": "true tensile stress",
    "strain_hardening_exponent_tension": "tensile strain hardening exponent",
}

# How a LitXBench statistic reads in a question. "percentile" is written from the measurement group instead.
STATISTIC_WORDS = {
    "mean": "mean value",
    "median": "median value",
    "lower": "lower end of the reported range",
    "upper": "upper end of the reported range",
}

# Common alloy properties used for property-swap questions, each with the unit it is usually reported in.
SWAP_PROPERTIES = {
    "vickers_hardness": "HV",
    "density": "gram / centimeter ** 3",
    "youngs_modulus": "gigapascal",
    "yield_strength_compression": "megapascal",
    "ultimate_tensile_strength": "megapascal",
    "fracture_toughness": "megapascal * meter ** 0.5",
}

# Properties that measure nearly the same thing. A swap never picks one that shares a family with a property
# measured for the alloy, because "tensile yield strength" would then have a near-twin answer in the paper.
# A property that is not listed is a family of its own.
PROPERTY_FAMILY = {
    "yield_strength_tension": "strength",
    "yield_strength_compression": "strength",
    "ultimate_tensile_strength": "strength",
    "ultimate_compressive_strength": "strength",
    "fracture_strength_compression": "strength",
    "transverse_strength": "strength",
    "true_stress_tension": "strength",
    "vickers_hardness": "hardness",
    "berkovich_hardness": "hardness",
    "fracture_strain_tension": "strain",
    "fracture_strain_compression": "strain",
    "fracture_strain_bending": "strain",
    "ultimate_strain_compression": "strain",
    "fracture_toughness": "toughness",
    "work_of_fracture": "toughness",
}

# Temperature changes tried in this order, in the step's own unit. Small steps keep the new temperature realistic.
TEMPERATURE_OFFSETS = (50, -50, 100, -100, 150, -150, 200, -200)

QUESTION_COLUMNS = [
    "qid",
    "question",
    "composition",
    "process_text",
    "conditions",
    "property",
    "gold_value",
    "gold_unit",
]
REVIEW_COLUMNS = QUESTION_COLUMNS + ["ok", "note"]


# --- Which rows become questions ---


def select_rows(rows: list[GroundTruthRow]) -> list[GroundTruthRow]:
    """Keep the rows a question can be scored against: one exact or approximate number for a whole material.

    Configuration-level rows describe a single phase, and bounds such as ">500" have no single answer value.
    """
    return [row for row in rows if _in_scope(row)]


def _in_scope(row: GroundTruthRow) -> bool:
    return row.level == "material" and row.qualifier in IN_SCOPE_QUALIFIERS and row.value_num is not None


# --- Text pieces of a question ---


def process_text(row: GroundTruthRow) -> str:
    """Write the row's full processing history as readable steps, in order."""
    return events_text(_events(row))


def events_text(events: list[dict]) -> str:
    """Join process events into one phrase, for example "hot extrusion, then annealing at 700 °C for 72 h"."""
    return ", then ".join(_step_text(event) for event in events)


def _step_text(event: dict) -> str:
    text = STEP_NAMES.get(event["kind"], _split_camel_case(event["kind"]))
    if event["temperature"]:
        text += f" at {_format_number(event['temperature'])} {_unit_symbol(event['temperature_unit'])}"
    if event["duration"]:
        text += f" for {_format_number(event['duration'])} {_unit_symbol(event['duration_unit'])}"
    return text


def _split_camel_case(name: str) -> str:
    """Turn "HotExtrusion" into "hot extrusion"."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def _format_number(text: str) -> str:
    """Turn "700.0" into "700", so a question does not carry a meaningless ".0"."""
    return f"{float(text):g}"


def _unit_symbol(unit: str) -> str:
    return UNIT_SYMBOLS.get(unit, unit)


def condition_text(row: GroundTruthRow) -> str:
    """Describe the measurement conditions that tell this value apart from other values of the same material.

    For example "tested at 77 K" or "mean value". It is empty when the row has no conditions.
    """
    parts = []
    if row.test_temperature:
        parts.append(f"tested at {_format_number(row.test_temperature)} {_unit_symbol(row.test_temperature_unit)}")
    method, percentile = _split_measurement_group(row.measurement_group)
    if method:
        parts.append(f"measured by {method}")
    if row.statistic == "percentile":
        parts.append(f"{_ordinal(percentile)} percentile")
    elif row.statistic:
        parts.append(STATISTIC_WORDS[row.statistic])
    return ", ".join(parts)


def _split_measurement_group(group: str) -> tuple[str, str]:
    """Split a group such as "ASTM E-112 optical comparison;p60" into its method name and its percentile "60"."""
    method, percentile = "", ""
    for part in group.split(";"):
        if re.fullmatch(r"p\d+(\.\d+)?", part):
            percentile = part[1:]
        elif part:
            method = part
    return method, percentile


def _ordinal(number: str) -> str:
    """Turn "60" into "60th" and "1" into "1st"."""
    if number[-2:] in ("11", "12", "13"):
        return number + "th"
    return number + {"1": "st", "2": "nd", "3": "rd"}.get(number[-1], "th")


def property_words(prop: str) -> str:
    """Turn a property name such as "yield_strength_tension" into words such as "tensile yield strength"."""
    return PROPERTY_WORDS.get(prop, prop.replace("_", " "))


def template_question(record: dict) -> str:
    """The plain question: "What is the {property} of {composition} after {process}{, conditions}?"."""
    conditions = f", {record['conditions']}" if record["conditions"] else ""
    return (
        f"What is the {property_words(record['property'])} of {record['composition']} "
        f"after {record['process_text']}{conditions}?"
    )


# --- The alloy name a question uses ---


@cache
def gold_paper_text(paper_id: str) -> str:
    """The gold paper as normalized markdown: the same text the search will see. Each paper is read once."""
    return normalize_markdown(load_transcribed_paper_text_only(paper_id))


def paper_alloy_name(
    composition: Composition | str, paper_text: str, paper_id: str, other_alloys: Collection[str] = ()
) -> tuple[str, str]:
    """Name the alloy the way its paper writes it, because search cannot match a name the paper never uses.

    Returns (name, how):
    - "hand_alias": the hand-written name in HAND_ALIASES, looked up first by (paper_id, composition key).
    - "exact": the paper's most frequent spelling of this very composition, for example "Co33W07Al33Nb24Cr03".
    - "closest": otherwise, the paper's formula nearest to this composition (L1 distance between atomic
      fractions), if that distance is at most 0.10. This covers a measured composition next to a nominal name.
      A formula whose key is in `other_alloys` (the other alloys this paper studies) is never borrowed,
      because in this paper that name means a different alloy.
    - "formula": otherwise, the computed formula.
    """
    key = composition_key(composition)
    if (paper_id, key) in HAND_ALIASES:
        return HAND_ALIASES[(paper_id, key)], "hand_alias"
    found = _compositions_in(paper_text)
    exact = Counter(form for form, form_key in found if form_key == key)
    if exact:
        return exact.most_common(1)[0][0], "exact"
    target = atomic_fractions(composition)
    # One entry per spelling, in order of first appearance, so a tie goes to the earliest one.
    candidates = dict.fromkeys(form for form, form_key in found if form_key not in other_alloys)
    distances = {form: _l1_distance(target, atomic_fractions(form)) for form in candidates}
    if distances:
        nearest = min(distances, key=distances.get)
        if distances[nearest] <= MAX_NAME_DISTANCE:
            return nearest, "closest"
    return _formula_text(composition), "formula"


@cache
def _compositions_in(paper_text: str) -> tuple[tuple[str, str], ...]:
    """find_compositions, cached per text, because every alloy of a paper scans the same text."""
    return tuple(find_compositions(paper_text))


def _l1_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Sum of the absolute differences in atomic fraction, over every element of either alloy."""
    return sum(abs(a.get(element, 0.0) - b.get(element, 0.0)) for element in a.keys() | b.keys())


def _formula_text(composition: Composition | str) -> str:
    return composition if isinstance(composition, str) else display_formula(composition)


def _alloy_names(
    rows: list[GroundTruthRow], paper_text: Callable[[str], str] = gold_paper_text
) -> dict[tuple[str, str], tuple[str, str]]:
    """Name every alloy of every paper, as (name, how). One name per alloy, so all of its rows agree.

    `paper_text(paper_id)` returns the markdown in which the alloy names are looked up. It is the gold paper
    for LitXBench papers, and any other function for papers that LitXBench does not hold.
    """
    alloys_by_paper: dict[str, dict[str, str]] = defaultdict(dict)  # paper_id -> {composition_key: formula}
    for row in rows:
        alloys_by_paper[row.paper_id].setdefault(row.composition_key, row.composition)
    names = {}
    for paper_id, alloys in alloys_by_paper.items():
        text = paper_text(paper_id)
        for key, formula in alloys.items():
            names[(paper_id, key)] = paper_alloy_name(
                formula, text, other_alloys=alloys.keys() - {key}, paper_id=paper_id
            )
    return names


@dataclass(frozen=True)
class _Lookup:
    """What the builder looks things up in: every row, the rows in scope, and each alloy's name in its paper."""

    all_rows: list[GroundTruthRow]
    in_scope_rows: list[GroundTruthRow]
    names: dict[tuple[str, str], tuple[str, str]]  # (paper_id, composition_key) -> (name, how)

    def alloy_name(self, row: GroundTruthRow) -> tuple[str, str]:
        return self.names[(row.paper_id, row.composition_key)]

    def same_alloy(self, a: GroundTruthRow, b: GroundTruthRow) -> bool:
        """True when a reader of the question cannot tell the two alloys apart: same paper, same name."""
        return a.paper_id == b.paper_id and self.alloy_name(a)[0] == self.alloy_name(b)[0]


# --- Building all records ---


def build_question_records(
    rows: list[GroundTruthRow],
    seed: int,
    paper_text: Callable[[str], str] = gold_paper_text,
    strict_unanswerable: bool = True,
    with_row_ids: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Build every question: one per usable ground-truth row, plus about 10% unanswerable ones.

    `paper_text(paper_id)` returns the paper markdown that names the alloys. With `strict_unanswerable` true,
    a builder that cannot make its requested number of unanswerable questions raises a ValueError. With it
    false, the builder returns the questions it did make, so the count can come out lower than 10%.

    Returns (records, dropped). Each dropped item is {row_id, reason}. The row_id is the row's index in `rows`,
    which is also its line in data/ground_truth.csv. The `split` field stays empty here: split_papers and
    assign_split fill it in, because the split needs the finished records.

    With `with_row_ids` true, every record also says which row it came from, so the silver answer gate can compare
    it with the experts' rows: "row_id" is that row's index in `rows`, and a temperature-shift record also has
    "shifted_process_events_json", its process with the moved temperature, in the format of process_events_json.
    Worked example: a question built from rows[7] has row_id 7; its temperature-shift twin also has row_id 7 and
    events in which 700 became 750. The LitXBench build leaves it false, so its records stay exactly as they were.
    """
    in_scope = [(row_id, row) for row_id, row in enumerate(rows) if _in_scope(row)]
    lookup = _Lookup(all_rows=rows, in_scope_rows=[row for _, row in in_scope], names=_alloy_names(rows, paper_text))
    reasons = _drop_reasons(in_scope, lookup)
    kept = [row for row_id, row in in_scope if row_id not in reasons]

    # Siblings come from every in-scope row, dropped ones too: a dropped value is still in the paper,
    # so a system can still answer with it by mistake.
    answerable = [_answerable_record(row, lookup) for row in kept]
    n_unanswerable = round(UNANSWERABLE_SHARE * len(answerable))
    unanswerable = _unanswerable_records(kept, n_unanswerable, random.Random(seed), lookup, strict_unanswerable)
    # The unanswerable records carry their source row and new events under private keys until here.
    row_index = {id(row): row_id for row_id, row in enumerate(rows)}
    for record, row in zip(answerable, kept, strict=True):
        if with_row_ids:
            record["row_id"] = row_index[id(row)]
    for record in unanswerable:
        source_row, shifted = record.pop("_source_row"), record.pop("_shifted_events", None)
        if with_row_ids:
            record["row_id"] = row_index[id(source_row)]
            if shifted is not None:
                record["shifted_process_events_json"] = json.dumps(shifted, ensure_ascii=False)

    # Number the questions after a seeded shuffle, so the unanswerable ones are not one block at the end.
    records = answerable + unanswerable
    random.Random(f"qid-order-{seed}").shuffle(records)
    for n, record in enumerate(records, start=1):
        record["qid"] = f"q{n:04d}"
    dropped = [{"row_id": row_id, "reason": reason} for row_id, reason in sorted(reasons.items())]
    return records, dropped


def _drop_reasons(in_scope: list[tuple[int, GroundTruthRow]], lookup: _Lookup) -> dict[int, str]:
    """Find the rows that cannot become a fair question, with the reason for each.

    - no_process: the material has no processing history, so a question could not name its state.
    - ambiguous: another row in the same paper would get the very same question (same alloy name, process,
      property and conditions), so the question would have two valid answers. This covers one material listed
      twice under the same conditions; two materials whose full process reads the same because the difference
      (for example a sintering pressure) lives only in a step's free-text description; and two alloys that
      share one name in their paper. All rows of such a group are dropped, because there is no fair way to pick one.
    """
    reasons = {}
    groups = defaultdict(list)
    for row_id, row in in_scope:
        if not _events(row):
            reasons[row_id] = "no_process"
        else:
            groups[_question_key(row, lookup)].append(row_id)
    for row_ids in groups.values():
        if len(row_ids) > 1:
            for row_id in row_ids:
                reasons[row_id] = "ambiguous"
    return reasons


def _question_key(row: GroundTruthRow, lookup: _Lookup) -> tuple[str, ...]:
    """Everything a question about this row says. Two rows with the same key would get the same question."""
    name, _ = lookup.alloy_name(row)
    return (row.paper_id, name, process_text(row), row.property, condition_text(row))


def _answerable_record(row: GroundTruthRow, lookup: _Lookup) -> dict:
    name, how = lookup.alloy_name(row)
    record = {
        "qid": "",  # numbered once every record exists
        "paper_id": row.paper_id,
        "material_id": row.material_id,
        "question": "",  # written below from the other fields
        "property": row.property,
        "gold_value": float(row.value_num),  # LitXBench stores some values as int
        "gold_unit": row.unit,
        "qualifier": row.qualifier,
        "sibling_values": _sibling_values(row, lookup),
        "source": row.source,
        "source_type": row.source_type,
        "figure_only": row.source_type == "figure",
        "answerable": True,
        "split": "",  # filled by assign_split
        "composition": name,
        "composition_formula": row.composition,
        "alloy_name_source": how,
        "process_text": process_text(row),
        "conditions": condition_text(row),
        "wording": "template",
        "wording_note": "",  # why an LLM attempt failed, if one did; see wording.py
        "unanswerable_kind": "",
        "distractor_alloy_mentions": None,  # filled by count_distractor_mentions when the distractors exist
    }
    record["question"] = template_question(record)
    return record


def _sibling_values(row: GroundTruthRow, lookup: _Lookup) -> list[dict]:
    """Values of the same alloy and property in the same paper, from another process state or other conditions.

    The scorer uses them to catch the main failure in this field: a number taken from the wrong state.
    "Same alloy" means the same name in the paper, so alloys that share a name count as siblings too.
    """
    return [
        _sibling(other)
        for other in _same_alloy_and_property(row, lookup)
        if not (other.material_id == row.material_id and condition_text(other) == condition_text(row))
    ]


def _same_alloy_and_property(row: GroundTruthRow, lookup: _Lookup) -> list[GroundTruthRow]:
    return [other for other in lookup.in_scope_rows if lookup.same_alloy(other, row) and other.property == row.property]


def _sibling(row: GroundTruthRow) -> dict:
    return {
        "value": float(row.value_num),
        "unit": row.unit,
        "process_text": process_text(row),
        "conditions": condition_text(row),
    }


# --- Unanswerable questions ---


def _unanswerable_records(
    kept: list[GroundTruthRow], n: int, rng: random.Random, lookup: _Lookup, strict: bool = True
) -> list[dict]:
    """Make n questions that look real but have no answer: half move a process temperature, half swap the property.

    Each one starts from a real question and changes one thing. Its material_id keeps the material it was made
    from, so it can be traced. The gold paper has no answer to the changed question. The distractor papers are
    not checked: the collision rule only drops a paper that mentions a gold alloy 5 or more times, so a gold
    alloy can still appear in a few distractors (the distractor_alloy_mentions field counts them). Such a paper
    normally describes the alloy in another state, but it could, rarely, hold an answer to a made-up question.

    With strict false, a builder that finds too few candidates returns what it made instead of raising.
    """
    n_shift = n // 2
    shifted = _temperature_shift_records(kept, n_shift, rng, lookup, strict)
    swapped = _property_swap_records(kept, n - n_shift, rng, lookup, strict)
    return shifted + swapped


def _temperature_shift_records(
    kept: list[GroundTruthRow], n: int, rng: random.Random, lookup: _Lookup, strict: bool = True
) -> list[dict]:
    """Make n temperature-shift questions from different materials.

    With too few candidates it raises a ValueError when strict, and returns the fewer questions otherwise.
    """
    candidates = [row for row in kept if _shiftable_temperatures(_events(row))]
    records: list[dict] = []
    for row in _one_row_per_material(candidates, rng):
        if len(records) == n:
            break
        new_events = _shift_last_temperature(_events(row), _temperatures_of_alloy(row, lookup))
        if new_events is None:
            continue
        record = _temperature_shift_record(row, new_events, lookup)
        if not _same_question_exists(record, records):
            records.append(record)
    if strict and len(records) < n:
        raise ValueError(f"Only {len(records)} temperature-shift questions are possible, but {n} are needed")
    return records


def _property_swap_records(
    kept: list[GroundTruthRow], n: int, rng: random.Random, lookup: _Lookup, strict: bool = True
) -> list[dict]:
    """Make n property-swap questions from different materials.

    With too few candidates it raises a ValueError when strict, and returns the fewer questions otherwise.
    """
    records: list[dict] = []
    for row in _one_row_per_material(kept, rng):
        if len(records) == n:
            break
        measured = _properties_of_alloy(row, lookup)
        measured_families = {_family(prop) for prop in measured}
        unmeasured = [prop for prop in SWAP_PROPERTIES if _family(prop) not in measured_families]
        if not unmeasured:
            continue
        record = _property_swap_record(row, rng.choice(unmeasured), lookup)
        if not _same_question_exists(record, records):
            records.append(record)
    if strict and len(records) < n:
        raise ValueError(f"Only {len(records)} property-swap questions are possible, but {n} are needed")
    return records


def _family(prop: str) -> str:
    return PROPERTY_FAMILY.get(prop, prop)


def _one_row_per_material(rows: list[GroundTruthRow], rng: random.Random) -> list[GroundTruthRow]:
    """Shuffle the materials and take one random row of each, so no material gets two made-up questions."""
    by_material = defaultdict(list)
    for row in rows:
        by_material[row.material_id].append(row)
    material_ids = sorted(by_material)
    rng.shuffle(material_ids)
    return [rng.choice(by_material[material_id]) for material_id in material_ids]


def _same_question_exists(record: dict, records: list[dict]) -> bool:
    return any(other["question"] == record["question"] for other in records)


def _temperatures_of_alloy(row: GroundTruthRow, lookup: _Lookup) -> set[float]:
    """Every temperature written for this alloy in this paper, in process steps or as a test temperature."""
    temperatures = set()
    for other in lookup.all_rows:
        if lookup.same_alloy(other, row):
            temperatures |= {float(event["temperature"]) for event in _events(other) if event["temperature"]}
            if other.test_temperature:
                temperatures.add(float(other.test_temperature))
    return temperatures


def _properties_of_alloy(row: GroundTruthRow, lookup: _Lookup) -> set[str]:
    """Every property measured for this alloy in this paper, at any level and with any qualifier."""
    return {other.property for other in lookup.all_rows if lookup.same_alloy(other, row)}


def _is_melting_or_casting(event: dict) -> bool:
    """Melting and casting temperatures are not shifted: a changed melt temperature is not a realistic new state."""
    return "Melting" in event["kind"] or "Cast" in event["kind"] or event["kind"] == "VacuumFurnace"


def _shiftable_temperatures(events: list[dict]) -> list[float]:
    return [
        float(event["temperature"]) for event in events if event["temperature"] and not _is_melting_or_casting(event)
    ]


def _shift_last_temperature(events: list[dict], taken: set[float]) -> list[dict] | None:
    """Move the last non-melting process temperature to a nearby value that no material of this alloy has.

    Steps at that same temperature move with it, so a heat-up step and its hold stay at one temperature.
    Returns the changed events, or None when every offset lands on a temperature the paper already has.
    """
    old = _shiftable_temperatures(events)[-1]
    for offset in TEMPERATURE_OFFSETS:
        new = old + offset
        if new not in taken:
            return [_with_temperature(event, old, new) for event in events]
    return None


def _with_temperature(event: dict, old: float, new: float) -> dict:
    """Return a copy of the event, with its temperature set to `new` if it was `old`."""
    if event["temperature"] and float(event["temperature"]) == old and not _is_melting_or_casting(event):
        return {**event, "temperature": f"{new:g}"}
    return dict(event)


def _temperature_shift_record(row: GroundTruthRow, new_events: list[dict], lookup: _Lookup) -> dict:
    """A real question with one process temperature moved to a value the paper never used."""
    record = _answerable_record(row, lookup)
    record["process_text"] = events_text(new_events)
    # Every real value of this alloy and property comes from another state, so all of them are siblings.
    record["sibling_values"] = [_sibling(other) for other in _same_alloy_and_property(row, lookup)]
    _clear_answer(record, "temperature_shift")
    record["_source_row"], record["_shifted_events"] = row, new_events
    return record


def _property_swap_record(row: GroundTruthRow, new_property: str, lookup: _Lookup) -> dict:
    """A real question that asks for a property the paper never measured for this alloy."""
    record = _answerable_record(row, lookup)
    record["property"] = new_property
    record["gold_unit"] = SWAP_PROPERTIES[new_property]
    # The old conditions, such as a test temperature, belonged to the old property.
    record["conditions"] = ""
    # The property was never measured for this alloy, so no value can be confused with it.
    record["sibling_values"] = []
    _clear_answer(record, "property_swap")
    record["_source_row"] = row
    return record


def _clear_answer(record: dict, kind: str) -> None:
    """Mark a record as unanswerable: no gold value, no source, and the question rewritten from its new fields."""
    record.update(
        gold_value=None,
        qualifier="",
        source="",
        source_type="",
        figure_only=False,
        answerable=False,
        unanswerable_kind=kind,
    )
    record["question"] = template_question(record)


def _events(row: GroundTruthRow) -> list[dict]:
    return json.loads(row.process_events_json)


# --- Gold alloys in the distractor papers ---


def count_distractor_mentions(records: list[dict], distractor_texts: list[str]) -> None:
    """Set each record's distractor_alloy_mentions: the number of distractor papers that mention its alloy.

    A paper mentions the alloy when its text holds a formula with the same composition key, or a match of the
    alloy's name pattern in ALIAS_PATTERNS (for "Q235" and "Inconel 718", which their papers write in words).
    The collision rule keeps a paper that mentions a gold alloy fewer than 5 times, so this count is often not 0.
    A question with a count above 0 can find text about its alloy outside its own paper.
    """
    gold_keys = {composition_key(record["composition_formula"]) for record in records}
    mentions_per_paper = [gold_alloy_mentions(text, gold_keys) for text in distractor_texts]
    for record in records:
        key = composition_key(record["composition_formula"])
        record["distractor_alloy_mentions"] = sum(key in mentions for mentions in mentions_per_paper)


# --- Dev and test split ---


def split_papers(paper_ids: set[str], records: list[dict], seed: int) -> tuple[set[str], int]:
    """Pick 6 dev papers at random; the other papers are test.

    If the dev papers hold fewer than 80 answerable questions, try the next seed. Returns the dev paper ids
    and the seed that was used, so the same split can be rebuilt later.
    """
    papers = sorted(paper_ids)
    for seed_used in range(seed, seed + MAX_SPLIT_TRIES):
        dev = set(random.Random(seed_used).sample(papers, DEV_PAPER_COUNT))
        n_dev_answerable = sum(1 for r in records if r["answerable"] and r["paper_id"] in dev)
        if n_dev_answerable >= MIN_DEV_ANSWERABLE:
            return dev, seed_used
    raise ValueError(f"No seed from {seed} to {seed + MAX_SPLIT_TRIES - 1} gives {MIN_DEV_ANSWERABLE} dev questions")


def assign_split(records: list[dict], dev_paper_ids: set[str]) -> None:
    """Set each record's split from its paper: "dev" or "test"."""
    for record in records:
        record["split"] = "dev" if record["paper_id"] in dev_paper_ids else "test"


# --- Outputs ---


def count_summary(records: list[dict], dropped: list[dict], splits: tuple[str, ...] = ("dev", "test")) -> dict:
    """The counts for questions_meta.json and the printed summary, with one block of counts per split in `splits`."""
    summary = {}
    for split in splits:
        in_split = [r for r in records if r["split"] == split]
        summary[split] = {
            "answerable": sum(r["answerable"] for r in in_split),
            "unanswerable": sum(not r["answerable"] for r in in_split),
            "figure_only": sum(r["figure_only"] for r in in_split),
        }
    summary["unanswerable_kind"] = dict(Counter(r["unanswerable_kind"] for r in records if not r["answerable"]))
    reasons = Counter(d["reason"] for d in dropped)
    summary["dropped"] = {"ambiguous": reasons["ambiguous"], "no_process": reasons["no_process"]}
    summary["wording"] = dict(Counter(r["wording"] for r in records))
    summary["alloy_name_source"] = dict(Counter(r["alloy_name_source"] for r in records))
    # How many questions have their alloy mentioned in 0, 1, 2, ... distractor papers. None when not counted.
    mentions = [r["distractor_alloy_mentions"] for r in records]
    summary["distractor_alloy_mentions"] = None if None in mentions else dict(sorted(Counter(mentions).items()))
    return summary


def write_questions_jsonl(records: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_dropped_csv(dropped: list[dict], rows: list[GroundTruthRow], path: Path) -> None:
    """Write the dropped rows with their reason, plus enough of each row to check it by eye."""
    columns = ["row_id", "reason", "paper_id", "material_id", "property", "value_raw", "conditions", "process_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for item in dropped:
            row = rows[item["row_id"]]
            writer.writerow(
                {
                    "row_id": item["row_id"],
                    "reason": item["reason"],
                    "paper_id": row.paper_id,
                    "material_id": row.material_id,
                    "property": row.property,
                    "value_raw": row.value_raw,
                    "conditions": condition_text(row),
                    "process_text": process_text(row),
                }
            )


def write_review_csv(records: list[dict], path: Path, seed: int) -> None:
    """Write 50 random answerable questions for Aviad's hand check. The ok and note columns are left for him."""
    answerable = [r for r in records if r["answerable"]]
    sample = random.Random(seed).sample(answerable, min(REVIEW_SAMPLE_SIZE, len(answerable)))
    sample.sort(key=lambda r: r["qid"])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for record in sample:
            writer.writerow({**{column: record[column] for column in QUESTION_COLUMNS}, "ok": "", "note": ""})
