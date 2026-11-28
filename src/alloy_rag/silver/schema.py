"""The small JSON format that the silver extractor writes, and the code that turns it into LitXBench objects.

LitXBench's own annotations are Python dataclasses that check themselves in `__post_init__` and hold `pint` units and
pymatgen `Composition` objects. A model cannot write those, so the extractor writes this small JSON format instead.
It holds only what can become a question: materials (one per processing state of one composition), the process
events of each material in order, and the measurements of the whole material. Configurations (phase-level values),
lattice data, description groups, template process strings and intermediate materials are left out on purpose.

A worked example with one material, hot extruded at 1200 °C for 1 h, with a yield strength of about 400 MPa:

    {"materials": [{
        "name": "as_extruded", "composition": "CoCrFeNiMo0.2", "allow_unbalanced_composition": false,
        "process": [{"kind": "HotExtrusion", "temperature": 1200, "temperature_unit": "degC",
                     "duration": 1, "duration_unit": "hour", "description": "Extruded with a ratio of 6."}],
        "measurements": [{"property": "yield_strength_tension", "value": 400, "qualifier": "APPROXIMATE",
                          "unit": "MPa", "test_temperature": 23, "test_temperature_unit": "degC",
                          "statistic": null, "percentile": null, "measurement_group": null,
                          "source": "3.2. Mechanical Properties"}]}]}

This module has four parts:

- `build_experiments` turns the format into LitXBench `AlloyExperiment` objects, one per material, so that
  LitXBench's own checks run on the model's annotation.
- `annotation_from_experiments` (the writer) turns LitXBench's expert annotations into the format. It makes the
  worked examples of the extractor's prompt, and the tests use it to show that writer and builder fit together.
- `validate_annotation` returns the errors that are sent back to the model. Each error starts with the path of the
  field that is wrong, such as `materials[2].measurements[0].unit:`.
- `ANNOTATION_SCHEMA` is the JSON schema of the format, used as the input schema of the extractor's tools.

The model's JSON is only ever read as data. Units are read by pint's unit parser and compositions by pymatgen's
formula parser, and nothing the model writes is run as Python. A unit must first pass a strict pattern (see
_SAFE_UNIT), because pint would otherwise compute a number such as 10**10**10 and never return.
"""

import math
import re
import sys
import warnings
from collections.abc import Collection
from decimal import Decimal

from litxbench.core.models import MeasurementStatistic
from litxbench.core.units import ureg
from litxbench.litxalloy import papers as litxbench_papers
from litxbench.litxalloy.models import (
    AlloyExperiment,
    AlloyMaterial,
    AlloyMeasurementKind,
    CompMeasurement,
    Measurement,
    PhaseMeasurementKind,
    ProcessEvent,
    ProcessKind,
    Quantity,
    RawMaterial,
    RawMaterialKind,
)
from pymatgen.core import Composition, Element

from alloy_rag.data.ground_truth import (
    GroundTruthRow,
    _property_name,
    build_ground_truth,
    full_process_events,
    material_composition,
)
from alloy_rag.splits import GOLD_DEV_PAPER_IDS

# The names the model may use. They come from LitXBench's enums, so they can never drift from LitXBench.
PROCESS_KINDS: tuple[str, ...] = tuple(kind.name for kind in ProcessKind)
QUALIFIERS: tuple[str, ...] = ("EXACT", "APPROXIMATE")
STATISTICS: tuple[str, ...] = tuple(statistic.name for statistic in MeasurementStatistic)
KNOWN_PROPERTIES: tuple[str, ...] = tuple(kind.name for kind in AlloyMeasurementKind) + tuple(
    kind.name for kind in PhaseMeasurementKind
)

# A known property name becomes its LitXBench enum member. Any other name, such as "corrosion_potential", stays a
# plain string, which LitXBench allows.
_PROPERTY_KINDS = {kind.name: kind for kind in (*AlloyMeasurementKind, *PhaseMeasurementKind)}

# Every built experiment has one raw material with this name. The material's process events start from it.
_RAW_MATERIAL_NAME = "feedstock"

# LitXBench's CompMeasurement treats a composition with more than 50 atoms as atomic percent, and refuses it when the
# sum is more than 0.2001 away from 100. Worked example: Co20Cr20Fe20Ni20Mo19 has 99 atoms, so it is refused, while
# Co20Cr20Fe20Ni20Mo20 (100 atoms) and CoCrFeNiMo0.2 (4.2 atoms, a ratio) are accepted.
_PERCENT_ABOVE_ATOMS = 50
_PERCENT_TOLERANCE = 0.2001

_TEMPERATURE = ureg.kelvin.dimensionality
_TIME = ureg.second.dimensionality

# Pint reads a unit as an expression and computes number powers with Python ints, so a unit such as
# "meter*10**10**10" makes it build a number with ten billion digits, and it never returns. So a unit must pass this
# pattern before pint sees it: unit names joined by "*", "/", spaces and brackets, where a name or a closing bracket
# may carry one short power, with at most two digits on each side of the point. There is no number outside a power,
# and a power never follows another power, so pint never computes a large number.
# Worked examples that pass: "gram / centimeter ** 3", "megapascal * meter ** 0.5", "second ** -1", "degC", "HV",
# "%", "µm". Worked examples that are refused: "meter*10**10**10", "10**99999999 meter", "meter ** 2 ** 3", "1/s".
# The quantifiers are possessive (*+, ++, ?+), so the pattern never backtracks and checks any text in linear time.
_UNIT_NAME = r"[A-Za-z_°%µμΩÅ]++"
_UNIT_POWER = r"(?:\*\*|\^)\s*+-?\d{1,2}(?:\.\d{1,2})?+(?![\d.])"
_UNIT_TOKEN = rf"(?:{_UNIT_NAME}|\))(?:\s*+{_UNIT_POWER})?+|[(*/]"
_SAFE_UNIT = re.compile(rf"\s*+(?:(?:{_UNIT_TOKEN})\s*+)++", re.ASCII)
_MAX_UNIT_LENGTH = 100


# --- The tool input schema ---


def _nullable(schema: dict) -> dict:
    """Allow a value or null. The model writes null when the paper does not give the value."""
    return {"anyOf": [schema, {"type": "null"}]}


def _object(properties: dict) -> dict:
    """An object whose every property is required and that allows no other property.

    So the model always writes every field, with null where a value is not given, and never invents a field.
    """
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _number() -> dict:
    return {"type": "number"}


def _string() -> dict:
    return {"type": "string"}


_EVENT_SCHEMA = _object(
    {
        "kind": {"type": "string", "enum": list(PROCESS_KINDS)},
        "temperature": _nullable(_number()),
        "temperature_unit": _nullable(_string()),
        "duration": _nullable(_number()),
        "duration_unit": _nullable(_string()),
        "description": _nullable(_string()),
    }
)

_MEASUREMENT_SCHEMA = _object(
    {
        "property": {"type": "string", "minLength": 1},
        "value": _number(),
        "qualifier": {"type": "string", "enum": list(QUALIFIERS)},
        "unit": _string(),
        "test_temperature": _nullable(_number()),
        "test_temperature_unit": _nullable(_string()),
        "statistic": _nullable({"type": "string", "enum": list(STATISTICS)}),
        "percentile": _nullable(_number()),
        "measurement_group": _nullable(_string()),
        "source": _string(),
    }
)

_MATERIAL_SCHEMA = _object(
    {
        "name": _nullable(_string()),
        "composition": _string(),
        "allow_unbalanced_composition": {"type": "boolean"},
        "process": {"type": "array", "items": _EVENT_SCHEMA},
        "measurements": {"type": "array", "items": _MEASUREMENT_SCHEMA},
    }
)

ANNOTATION_SCHEMA: dict = _object({"materials": {"type": "array", "items": _MATERIAL_SCHEMA}})


# --- The builder: the format to LitXBench ---


def build_experiments(annotation: dict) -> list[AlloyExperiment]:
    """Build one LitXBench `AlloyExperiment` per material, so LitXBench's own checks run on each one.

    The annotation must already be valid (see `validate_annotation`). Any LitXBench check that fails raises here.
    """
    return [_experiment(material) for material in annotation["materials"]]


def _experiment(material: dict) -> AlloyExperiment:
    # The process is given as a plain list of events (LitXBench's list form), so the material has no process
    # string. LitXBench then starts the events from the one raw material.
    composition = CompMeasurement(
        material["composition"], validate_composition=not material["allow_unbalanced_composition"]
    )
    measurements = [composition, *(_measurement(entry) for entry in material["measurements"])]
    return AlloyExperiment(
        raw_materials={_RAW_MATERIAL_NAME: RawMaterial(kind=RawMaterialKind.Unspecified)},
        synthesis_groups=[_event(entry) for entry in material["process"]],
        output_materials=[AlloyMaterial(name=material["name"], measurements=measurements)],
    )


def _parse_unit(text: str):
    """Read a unit with LitXBench's pint registry, after checking that the text is safe to give to pint."""
    if not text.strip():
        raise ValueError('a unit cannot be empty; write "dimensionless" for a value without a unit')
    if len(text) > _MAX_UNIT_LENGTH or not _SAFE_UNIT.fullmatch(text):
        raise ValueError(
            "write unit names joined by *, / and spaces, with at most one short power such as ** 3 or ** -1"
        )
    return ureg.Unit(text)


def _quantity(value: float | None, unit: str | None) -> Quantity | None:
    return None if value is None else Quantity(value=value, unit=_parse_unit(unit))


def _event(entry: dict) -> ProcessEvent:
    return ProcessEvent(
        kind=ProcessKind[entry["kind"]],
        temperature=_quantity(entry["temperature"], entry["temperature_unit"]),
        duration=_quantity(entry["duration"], entry["duration_unit"]),
        description=entry["description"],
    )


def _measurement(entry: dict) -> Measurement:
    # An approximate value is written the way LitXBench's annotators write it, as the text "~400", so LitXBench's
    # own parser sets the qualifier to APPROXIMATE and the number to 400.0. An exact value stays a number.
    value = f"~{entry['value']}" if entry["qualifier"] == "APPROXIMATE" else entry["value"]
    statistic = entry["statistic"]
    return Measurement(
        kind=_PROPERTY_KINDS.get(entry["property"], entry["property"]),
        value=value,
        unit=_parse_unit(entry["unit"]),
        source=entry["source"],
        temperature=_quantity(entry["test_temperature"], entry["test_temperature_unit"]),
        measurement_statistic=None if statistic is None else MeasurementStatistic[statistic],
        percentile=entry["percentile"],
        group_name=entry["measurement_group"],
    )


def silver_rows(paper_id: str, annotation: dict) -> list[GroundTruthRow]:
    """Return the ground-truth rows of one silver paper, made by the same row builder as the LitXBench rows."""
    return build_ground_truth({paper_id: build_experiments(annotation)})


def annotation_counts(annotation: dict) -> dict[str, int]:
    """Count the materials, measurements and process events of a valid annotation."""
    materials = annotation["materials"]
    return {
        "materials": len(materials),
        "measurements": sum(len(material["measurements"]) for material in materials),
        "events": sum(len(material["process"]) for material in materials),
    }


# --- The writer: LitXBench to the format ---


def annotation_from_experiments(experiments: list) -> dict:
    """Write LitXBench experiments in the small format, one entry per output material and in the same order.

    Every output material is written, even one without a measurement in the format, so that material number i of
    the annotation is material number i of the experts (the row builder numbers them "<paper>#m<i>").
    Each material is flattened: its composition is its own or its first named input's, and its process is the whole
    chain of events from the raw material, with the events of every named input material first. For example a
    material made by "as_extruded->annealing[Temp=700]" gets the extrusion events and then the annealing at 700 °C.
    Only the material-level measurements with one exact or approximate number are written, because only those can
    become questions.
    """
    materials = []
    for experiment in experiments:
        for material in experiment.output_materials:
            materials.append(_material_entry(material, experiment))
    return {"materials": materials}


def _material_entry(material, experiment) -> dict:
    composition = material_composition(material, experiment)
    return {
        "name": material.name or None,
        "composition": _formula_text(composition),
        "allow_unbalanced_composition": _is_unbalanced(composition),
        "process": [_event_entry(event) for event in full_process_events(material, experiment)],
        "measurements": [_measurement_entry(m) for m in material.measurements if _in_format(m)],
    }


def _in_format(m) -> bool:
    return isinstance(m, Measurement) and m.value_qualifier.name in QUALIFIERS and m.numeric_value is not None


def _number_of(q: Quantity | None) -> float | None:
    return None if q is None else q.numeric_value


def _unit_of(q: Quantity | None) -> str | None:
    return None if q is None else str(q.unit)


def _event_entry(event: ProcessEvent) -> dict:
    return {
        "kind": event.kind.name,
        "temperature": _number_of(event.temperature),
        "temperature_unit": _unit_of(event.temperature),
        "duration": _number_of(event.duration),
        "duration_unit": _unit_of(event.duration),
        "description": event.description,
    }


def _measurement_entry(m: Measurement) -> dict:
    return {
        "property": _property_name(m.kind),
        "value": m.numeric_value,
        "qualifier": m.value_qualifier.name,
        "unit": str(m.unit),
        "test_temperature": _number_of(m.temperature),
        "test_temperature_unit": _unit_of(m.temperature),
        "statistic": m.measurement_statistic.name if m.measurement_statistic is not None else None,
        "percentile": m.percentile,
        "measurement_group": m.group_name,
        # Some expert measurements have no source. The writer keeps that as an empty string, and the validator
        # reports it, because a silver measurement must always say where its value comes from.
        "source": m.source or "",
    }


def _formula_text(comp: Composition) -> str:
    """Write a composition as a formula that pymatgen reads back to exactly the same amounts, in the same order.

    A count of 1 is left out, as in "CoCrFeNiMo0.2". Other counts are written as the shortest plain number that
    reads back as the same float, so 20.0 becomes "20" and 1e-05 becomes "0.00001" rather than an exponent.
    """
    parts = []
    for element, amount in comp.items():
        count = "" if amount == 1 else format(Decimal(repr(float(amount))).normalize(), "f")
        parts.append(f"{element.symbol}{count}")
    return "".join(parts)


def _is_unbalanced(comp: Composition) -> bool:
    """Say whether LitXBench's composition check would refuse this composition (see _PERCENT_ABOVE_ATOMS)."""
    atoms = comp.num_atoms
    return atoms > _PERCENT_ABOVE_ATOMS and abs(atoms - 100) > _PERCENT_TOLERANCE


# --- The validator ---


def _dev_expert_property_names() -> tuple[str, ...]:
    """The property names of the experts' material values in the 6 dev gold papers, sorted.

    They are read from LitXBench's own annotations, so the list cannot drift from them. Example: the experts give
    the dev paper coatings9010016 a "corrosion_potential", so that name is in the list.
    """
    names = {
        measurement["property"]
        for paper_id in GOLD_DEV_PAPER_IDS
        for material in annotation_from_experiments(litxbench_papers[paper_id])["materials"]
        for measurement in material["measurements"]
    }
    return tuple(sorted(names))


# The closed list of property names that the extractor may use for a material's value (calibration v2). It is
# LitXBench's alloy-level names, then the other names that the experts use in the 6 dev gold papers, such as
# "grain_size" and "corrosion_potential". It leaves out the phase-level names that the dev experts never use for a
# whole material, such as "volume_fraction" and "phase_size", because such a value belongs to one phase. grain_size
# is a phase-level name in LitXBench too, but the dev experts give it to whole materials (for example the mean grain
# size of the extruded alloy in e21050448), so it stays. No name comes from a test gold paper, because the 13 test
# papers decide the calibration. The extractor passes this list to validate_annotation, so a value with any other
# name is refused, and the model must use a listed name of the same property or leave the value out.
_ALLOY_PROPERTIES = tuple(kind.name for kind in AlloyMeasurementKind)
MATERIAL_PROPERTIES: tuple[str, ...] = _ALLOY_PROPERTIES + tuple(
    name for name in _dev_expert_property_names() if name not in _ALLOY_PROPERTIES
)


def validate_annotation(annotation: dict, allowed_properties: Collection[str] | None = None) -> list[str]:
    """Return every error of the annotation, each starting with the path of the field; `[]` means valid.

    With allowed_properties, a measurement whose property is not in it is an error too. The extractor passes
    MATERIAL_PROPERTIES; without a list, as for the experts' own annotations, any property name is accepted.
    Example: with MATERIAL_PROPERTIES, "volume_fraction" gives "materials[0].measurements[0].property:
    'volume_fraction' is not one of the allowed property names; use a listed name only if it means the same
    property; otherwise leave this value out".

    The checks run in this order: the JSON shape (types, required fields, no unknown fields, allowed names); every
    unit passes the safety pattern and parses with LitXBench's pint registry; a temperature unit is a temperature
    and a duration unit is a time; a temperature or duration and its unit are given together; a percentile only
    with the statistic "percentile"; every composition parses with pymatgen into real elements; every measurement
    has a non-empty source.
    Only when all of these pass is each material built on its own, and an error from LitXBench's own checks
    becomes "materials[i]: <message>". Worked example of an error:
    "materials[2].measurements[0].unit: cannot read 'megapascalz' as a unit ('megapascalz' is not defined ...)".
    """
    errors = _shape_errors(annotation, ANNOTATION_SCHEMA, "")
    units = _read_units(annotation)
    errors += _unit_parse_errors(units)
    errors += _unit_dimension_errors(units)
    errors += _pair_errors(annotation)
    errors += _percentile_errors(annotation)
    errors += _composition_errors(annotation)
    errors += _source_errors(annotation)
    if allowed_properties is not None:
        errors += _property_errors(annotation, allowed_properties)
    if errors:
        return errors
    for i, material in enumerate(annotation["materials"]):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _experiment(material)
        except Exception as exc:  # noqa: BLE001 - any LitXBench check that fails is a message for the model
            errors.append(f"materials[{i}]: {exc}")
    return errors


def _short(exc: Exception, limit: int = 120) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text if len(text) <= limit else text[: limit - 3] + "..."


# The JSON shape is checked against ANNOTATION_SCHEMA itself, so the schema and the validator cannot disagree.


def _shape_errors(value, schema: dict, path: str) -> list[str]:
    at = path or "annotation"
    nullable = "anyOf" in schema
    if nullable:
        if value is None:
            return []
        schema = next(option for option in schema["anyOf"] if option["type"] != "null")
    kind = schema["type"]
    if not _has_type(value, kind):
        expected = _TYPE_WORDS[kind] + (" or null" if nullable else "")
        return [f"{at}: must be {expected}, not {_type_word(value)}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{at}: {value!r} is not {_enum_words(schema['enum'])}"]
    if kind == "string" and schema.get("minLength") and not value.strip():
        return [f"{at}: must not be empty"]
    if kind == "array":
        return [e for i, item in enumerate(value) for e in _shape_errors(item, schema["items"], f"{path}[{i}]")]
    if kind != "object":
        return []
    errors = []
    properties = schema["properties"]
    for key in value:
        if key not in properties:
            errors.append(f"{_join(path, key)}: is not a field of this format; remove it")
    for key, child in properties.items():
        if key not in value:
            errors.append(f"{_join(path, key)}: is missing; every field is required (write null when not given)")
        else:
            errors += _shape_errors(value[key], child, _join(path, key))
    return errors


_TYPE_WORDS = {
    "object": "an object",
    "array": "a list",
    "string": "a string",
    "number": "a number",
    "boolean": "true or false",
}


def _has_type(value, kind: str) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "number":
        return _is_number(value)
    return isinstance(value, bool)


def _is_number(value) -> bool:
    """Say whether a value is a JSON number that fits in a float.

    True and False are ints in Python, but they are not numbers in JSON. NaN and infinity are not JSON numbers. An
    int such as 10**400 is too large for the float that the row builder makes of it. Comparing an int with
    sys.float_info.max is exact and never overflows, while float(10**400) and math.isfinite(10**400) would raise.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= sys.float_info.max
    return isinstance(value, float) and math.isfinite(value)


def _type_word(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, int | float):
        return "a number" if _is_number(value) else "a number that is not finite or is too large"
    for kind, word in _TYPE_WORDS.items():
        if _has_type(value, kind):
            return word
    return type(value).__name__


def _enum_words(names: list[str]) -> str:
    """Name the allowed values, unless the list is too long for one error (the 40 process kinds)."""
    if len(names) <= 8:
        return "one of " + ", ".join(names)
    return f"one of the {len(names)} allowed names"


def _join(path: str, key) -> str:
    return f"{path}.{key}" if path else str(key)


# The checks after the shape only look at the parts that have the right type, so a broken part of the annotation
# gets its shape error and is not reported again by them.


def _materials(annotation):
    """Yield (path, material) for every material that is an object."""
    materials = annotation.get("materials") if isinstance(annotation, dict) else None
    if not isinstance(materials, list):
        return
    for i, material in enumerate(materials):
        if isinstance(material, dict):
            yield f"materials[{i}]", material


def _entries(path: str, material: dict, key: str):
    """Yield (path, entry) for every process event or measurement of a material that is an object."""
    entries = material.get(key)
    if not isinstance(entries, list):
        return
    for j, entry in enumerate(entries):
        if isinstance(entry, dict):
            yield f"{path}.{key}[{j}]", entry


def _unit_fields(annotation):
    """Yield (path, text, dimensionality the unit must have, or None for any unit) for every unit string."""
    for path, material in _materials(annotation):
        for event_path, event in _entries(path, material, "process"):
            yield f"{event_path}.temperature_unit", event.get("temperature_unit"), _TEMPERATURE
            yield f"{event_path}.duration_unit", event.get("duration_unit"), _TIME
        for m_path, m in _entries(path, material, "measurements"):
            yield f"{m_path}.unit", m.get("unit"), None
            yield f"{m_path}.test_temperature_unit", m.get("test_temperature_unit"), _TEMPERATURE


def _read_units(annotation) -> list[tuple]:
    """Read every unit string once: (path, text, dimensionality it must have or None, unit or None, problem or None)."""
    readings = []
    for path, text, dimensionality in _unit_fields(annotation):
        if not isinstance(text, str):
            continue  # a unit of the wrong type already has its shape error
        try:
            readings.append((path, text, dimensionality, _parse_unit(text), None))
        except Exception as exc:  # noqa: BLE001 - pint raises several kinds of errors for text it cannot read
            readings.append((path, text, dimensionality, None, _short(exc)))
    return readings


def _unit_parse_errors(units: list[tuple]) -> list[str]:
    return [f"{path}: cannot read {text!r} as a unit ({problem})" for path, text, _, _, problem in units if problem]


def _unit_dimension_errors(units: list[tuple]) -> list[str]:
    errors = []
    for path, text, dimensionality, unit, _ in units:
        # A unit that could not be read has no dimensionality to check, and was already reported.
        if dimensionality is not None and unit is not None and unit.dimensionality != dimensionality:
            word = "temperature" if dimensionality == _TEMPERATURE else "time"
            errors.append(f"{path}: {text!r} is not a {word} unit")
    return errors


def _pair_errors(annotation) -> list[str]:
    """A temperature or a duration needs its unit, and a unit needs its value: both are given, or both are null."""
    errors = []
    for path, material in _materials(annotation):
        pairs = [(p, e, ("temperature", "duration")) for p, e in _entries(path, material, "process")]
        pairs += [(p, m, ("test_temperature",)) for p, m in _entries(path, material, "measurements")]
        for entry_path, entry, names in pairs:
            for name in names:
                unit_name = f"{name}_unit"
                if name not in entry or unit_name not in entry:
                    continue  # already reported as missing by the shape check
                if entry[name] is not None and entry[unit_name] is None:
                    errors.append(f"{entry_path}.{unit_name}: is required when {name} is given")
                elif entry[name] is None and entry[unit_name] is not None:
                    errors.append(f"{entry_path}.{unit_name}: is given without {name}; write null for both")
    return errors


def _percentile_errors(annotation) -> list[str]:
    errors = []
    for path, material in _materials(annotation):
        for m_path, m in _entries(path, material, "measurements"):
            statistic, percentile = m.get("statistic"), m.get("percentile")
            if percentile is not None and statistic != "percentile":
                errors.append(f'{m_path}.percentile: set it only when statistic is "percentile"; otherwise write null')
            elif statistic == "percentile" and "percentile" in m and percentile is None:
                errors.append(f'{m_path}.percentile: is required when statistic is "percentile"')
            elif _is_number(percentile) and not 0 <= percentile <= 100:
                errors.append(f"{m_path}.percentile: must be between 0 and 100")
    return errors


def _parse_composition(text: str) -> Composition:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Composition(text)


def _composition_errors(annotation) -> list[str]:
    errors = []
    for path, material in _materials(annotation):
        text = material.get("composition")
        if not isinstance(text, str):
            continue
        at = f"{path}.composition"
        try:
            comp = _parse_composition(text)
        except Exception as exc:  # noqa: BLE001 - pymatgen raises several kinds of errors for text it cannot read
            errors.append(f"{at}: cannot read {text!r} as a formula ({_short(exc)})")
            continue
        # pymatgen reads unknown symbols such as "Xq" as placeholder species, so real elements are checked here.
        unknown = [getattr(species, "symbol", str(species)) for species in comp if not isinstance(species, Element)]
        if unknown:
            errors.append(f"{at}: {', '.join(unknown)} in {text!r} is not a chemical element")
        elif comp.num_atoms <= 0:
            errors.append(f"{at}: {text!r} has no atoms")
        elif material.get("allow_unbalanced_composition") is False and _is_unbalanced(comp):
            errors.append(
                f"{at}: {text!r} reads as atomic percent but sums to {comp.num_atoms:g}, not 100; correct it, or set"
                " allow_unbalanced_composition to true when the paper's own numbers do not sum to 100"
            )
    return errors


def _property_errors(annotation, allowed_properties: Collection[str]) -> list[str]:
    errors = []
    for path, material in _materials(annotation):
        for m_path, m in _entries(path, material, "measurements"):
            name = m.get("property")
            # A missing or empty name is already a shape error, so it is not reported twice.
            if isinstance(name, str) and name and name not in allowed_properties:
                errors.append(
                    f"{m_path}.property: {name!r} is not one of the allowed property names; use a listed name"
                    " only if it means the same property; otherwise leave this value out"
                )
    return errors


def _source_errors(annotation) -> list[str]:
    errors = []
    for path, material in _materials(annotation):
        for m_path, m in _entries(path, material, "measurements"):
            source = m.get("source")
            if isinstance(source, str) and not source.strip():
                errors.append(
                    f'{m_path}.source: must not be empty; write "Table N", "Figure N", the section heading,'
                    " or a short exact quote"
                )
    return errors
