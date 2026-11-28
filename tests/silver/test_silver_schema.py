"""Tests for the small silver JSON format: the builder, the writer, the validator and the tool schema."""

import copy
import json
import re
from dataclasses import replace

import pytest
from litxbench.core.enums import ProcessKind
from litxbench.core.models import MeasurementStatistic
from litxbench.litxalloy import papers
from litxbench.litxalloy.models import AlloyMeasurementKind, PhaseMeasurementKind

from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.questions import select_rows
from alloy_rag.silver.schema import (
    ANNOTATION_SCHEMA,
    KNOWN_PROPERTIES,
    MATERIAL_PROPERTIES,
    PROCESS_KINDS,
    QUALIFIERS,
    STATISTICS,
    annotation_counts,
    annotation_from_experiments,
    build_experiments,
    silver_rows,
    validate_annotation,
)
from alloy_rag.splits import GOLD_DEV_PAPER_IDS

GOLD_IDS = sorted(papers)  # the 19 LitXBench papers

# One valid material: hot extruded at 1200 °C for 1 h, then water quenched, with one approximate yield strength.
ONE_MATERIAL = {
    "materials": [
        {
            "name": "as_extruded",
            "composition": "CoCrFeNiMo0.2",
            "allow_unbalanced_composition": False,
            "process": [
                {
                    "kind": "HotExtrusion",
                    "temperature": 1200,
                    "temperature_unit": "degC",
                    "duration": 1,
                    "duration_unit": "hour",
                    "description": "short text",
                },
                {
                    "kind": "WaterQuenching",
                    "temperature": None,
                    "temperature_unit": None,
                    "duration": None,
                    "duration_unit": None,
                    "description": None,
                },
            ],
            "measurements": [
                {
                    "property": "yield_strength_tension",
                    "value": 400,
                    "qualifier": "APPROXIMATE",
                    "unit": "MPa",
                    "test_temperature": 23,
                    "test_temperature_unit": "degC",
                    "statistic": None,
                    "percentile": None,
                    "measurement_group": None,
                    "source": "3.2. Mechanical Properties",
                }
            ],
        }
    ]
}

# An error about a missing source, for example "materials[3].measurements[0].source: must not be empty; ...".
SOURCE_ERROR = re.compile(r"materials\[\d+\]\.measurements\[\d+\]\.source: .+")


def changed(change: tuple) -> dict:
    """Copy ONE_MATERIAL and set one field of its material.

    The tuple is a path into the material followed by the new value. For example
    ("measurements", 0, "unit", "megapascalz") sets materials[0].measurements[0].unit to "megapascalz".
    """
    annotation = copy.deepcopy(ONE_MATERIAL)
    target = annotation["materials"][0]
    *path, key, value = change
    for step in path:
        target = target[step]
    target[key] = value
    return annotation


@pytest.mark.parametrize("paper_id", GOLD_IDS)
def test_writer_then_builder_gives_the_expert_question_rows(paper_id):
    # The annotation goes through JSON text, as a saved annotation file or a model's tool call does.
    annotation = json.loads(json.dumps(annotation_from_experiments(papers[paper_id])))
    rebuilt = select_rows(silver_rows(paper_id, annotation))
    expert = select_rows(build_ground_truth({paper_id: papers[paper_id]}))

    # LitXBench's experts left the source empty on some measurements (96 of the 311 question rows, in 12 papers).
    # The writer copies the empty source as it is, and the validator then reports it, because a silver
    # measurement must always say where its value comes from. So the only errors allowed here are source
    # errors, exactly one for each expert row without a source.
    errors = validate_annotation(annotation)
    assert all(SOURCE_ERROR.fullmatch(e) for e in errors), errors
    assert len(errors) == sum(1 for r in expert if not r.source)
    # With a stand-in source on those measurements, every check passes, LitXBench's own checks included (the
    # validator only builds the materials when no earlier check failed).
    filled = copy.deepcopy(annotation)
    for material in filled["materials"]:
        for measurement in material["measurements"]:
            measurement["source"] = measurement["source"] or "Table 1"
    assert validate_annotation(filled) == []

    drop = lambda r: replace(r, process="", value_raw="")  # LitXBench's process string and value spelling only
    assert [drop(r) for r in rebuilt] == [drop(r) for r in expert]


def test_an_approximate_value_keeps_its_qualifier():
    rows = silver_rows("PMC1", ONE_MATERIAL)
    assert len(rows) == 1
    assert rows[0].qualifier == "APPROXIMATE"
    assert rows[0].value_num == 400.0
    assert rows[0].paper_id == "PMC1" and rows[0].material_id == "PMC1#m0"


def test_the_valid_example_has_no_errors_and_builds_one_experiment_per_material():
    assert validate_annotation(ONE_MATERIAL) == []
    experiments = build_experiments(ONE_MATERIAL)
    assert len(experiments) == 1
    assert len(experiments[0].output_materials) == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (("measurements", 0, "unit", "megapascalz"), "measurements[0].unit"),
        (("composition", "Xq3Zz"), "composition"),
        (("measurements", 0, "source", ""), "source"),
        (("process", 0, "kind", "Baking"), "process[0].kind"),
        (("measurements", 0, "qualifier", "ABOVE"), "qualifier"),
        (("process", 0, "temperature_unit", "hour"), "temperature_unit"),
        (("measurements", 0, "percentile", 60), "percentile"),
        (("measurements", 0, "value", "400"), "measurements[0].value"),
        (("process", 0, "duration_unit", None), "process[0].duration_unit"),
        (("measurements", 0, "test_temperature_unit", "megapascal"), "test_temperature_unit"),
        (("measurements", 0, "property", ""), "measurements[0].property"),
    ],
)
def test_the_validator_names_the_field_that_is_wrong(change, message):
    errors = validate_annotation(changed(change))
    assert any(message in e for e in errors), errors
    assert all(e.startswith("materials[0].") for e in errors), errors


@pytest.mark.parametrize(
    "annotation",
    [
        [],
        {},
        {"materials": "none"},
        {"materials": [5]},
        {"materials": [{}]},
        {"materials": [{**ONE_MATERIAL["materials"][0], "notes": "extra"}]},
        changed(("measurements", 0, "value", 10**400)),
        changed(("measurements", 0, "value", float("nan"))),
        changed(("measurements", 0, "value", True)),
        # Pint would compute these number powers with Python ints and never return, so they must be refused first.
        changed(("measurements", 0, "unit", "meter*10**10**10")),
        changed(("measurements", 0, "unit", "10**99999999 meter")),
        changed(("process", 0, "temperature_unit", "degC ** 99 ** 99 ** 99")),
    ],
)
def test_any_json_gets_errors_and_never_raises(annotation):
    errors = validate_annotation(annotation)
    assert errors
    assert all(re.match(r"^(annotation|materials)[\w\[\].]*: ", e) for e in errors), errors


@pytest.mark.parametrize(
    "unit",
    [
        "gram / centimeter ** 3",
        "megapascal",
        "degC",
        "HV",
        "percent",
        "micrometer",
        "megapascal * meter ** 0.5",
        "second ** -1",
        "(meter / second) ** 2",
        "m^2",
        "µm",
        "%",
    ],
)
def test_ordinary_unit_spellings_are_accepted(unit):
    assert validate_annotation(changed(("measurements", 0, "unit", unit))) == []


@pytest.mark.parametrize("unit", ["meter*10**10**10", "10**99999999 meter", "meter ** 2 ** 3", "1/s", "m²"])
def test_a_unit_with_a_number_outside_a_short_power_is_refused(unit):
    errors = validate_annotation(changed(("measurements", 0, "unit", unit)))
    assert len(errors) == 1 and errors[0].startswith("materials[0].measurements[0].unit: cannot read"), errors


def test_an_unbalanced_composition_needs_the_flag():
    # Co20Cr20Fe20Ni20Mo19 sums to 99 atoms, so it reads as percentages that do not add up to 100.
    annotation = changed(("composition", "Co20Cr20Fe20Ni20Mo19"))
    assert any("allow_unbalanced_composition" in e for e in validate_annotation(annotation))
    annotation["materials"][0]["allow_unbalanced_composition"] = True
    assert validate_annotation(annotation) == []


def test_litxbench_checks_reach_the_validator():
    annotation = copy.deepcopy(ONE_MATERIAL)
    annotation["materials"][0]["process"] = [
        {**ONE_MATERIAL["materials"][0]["process"][1], "kind": "ArcMelting"},
        {**ONE_MATERIAL["materials"][0]["process"][1], "kind": "Annealing"},
    ]
    errors = validate_annotation(annotation)
    assert any(e.startswith("materials[0]: ") and "casting" in e for e in errors), errors


def _objects(schema: dict):
    """Yield every object schema inside `schema`, including the ones inside anyOf and array items."""
    if schema.get("type") == "object":
        yield schema
        for child in schema["properties"].values():
            yield from _objects(child)
    if schema.get("type") == "array":
        yield from _objects(schema["items"])
    for option in schema.get("anyOf", []):
        yield from _objects(option)


def test_the_tool_schema_requires_every_field_and_lists_the_process_kinds():
    objects = list(_objects(ANNOTATION_SCHEMA))
    assert len(objects) == 4  # the annotation, a material, a process event and a measurement
    for obj in objects:
        assert obj["required"] == list(obj["properties"])
        assert obj["additionalProperties"] is False
    material = ANNOTATION_SCHEMA["properties"]["materials"]["items"]
    event = material["properties"]["process"]["items"]
    measurement = material["properties"]["measurements"]["items"]
    assert event["properties"]["kind"]["enum"] == list(PROCESS_KINDS)
    assert measurement["properties"]["qualifier"]["enum"] == list(QUALIFIERS)


def test_the_name_lists_come_from_litxbench_enums():
    assert PROCESS_KINDS == tuple(k.name for k in ProcessKind)
    assert STATISTICS == tuple(s.name for s in MeasurementStatistic)
    assert KNOWN_PROPERTIES == tuple(k.name for k in AlloyMeasurementKind) + tuple(k.name for k in PhaseMeasurementKind)
    assert QUALIFIERS == ("EXACT", "APPROXIMATE")


def test_a_property_outside_the_known_names_stays_a_string():
    annotation = changed(("measurements", 0, "property", "corrosion_potential"))
    assert validate_annotation(annotation) == []
    assert silver_rows("PMC1", annotation)[0].property == "corrosion_potential"


# --- The closed property list of the extractor (calibration v2) ---


def test_the_material_properties_are_litxbench_alloy_names_and_the_dev_experts_names():
    # The list is LitXBench's alloy-level names, then the other names that the experts use for material values in
    # the 6 dev gold papers. No name comes from a test gold paper, because the test papers decide the calibration.
    alloy_names = tuple(k.name for k in AlloyMeasurementKind)
    assert MATERIAL_PROPERTIES[: len(alloy_names)] == alloy_names
    dev_names = {
        m["property"]
        for paper_id in GOLD_DEV_PAPER_IDS
        for material in annotation_from_experiments(papers[paper_id])["materials"]
        for m in material["measurements"]
    }
    assert set(MATERIAL_PROPERTIES[len(alloy_names) :]) == dev_names - set(alloy_names)
    assert len(MATERIAL_PROPERTIES) == len(set(MATERIAL_PROPERTIES)) == 41
    assert {"grain_size", "corrosion_potential", "friction_coefficient"} <= set(MATERIAL_PROPERTIES)
    # A volume fraction or a phase size belongs to one phase, and a lattice parameter is not a LitXBench name.
    assert not {"volume_fraction", "phase_size", "length", "lattice_parameter"} & set(MATERIAL_PROPERTIES)


def test_the_allow_list_refuses_a_name_outside_it_with_the_path():
    annotation = changed(("measurements", 0, "property", "volume_fraction"))
    error = (
        "materials[0].measurements[0].property: 'volume_fraction' is not one of the allowed property names; "
        "use a listed name only if it means the same property; otherwise leave this value out"
    )
    assert validate_annotation(annotation, allowed_properties=MATERIAL_PROPERTIES) == [error]


def test_the_allow_list_accepts_a_listed_free_name():
    annotation = changed(("measurements", 0, "property", "corrosion_potential"))
    assert validate_annotation(annotation, allowed_properties=MATERIAL_PROPERTIES) == []


def test_without_an_allow_list_any_name_is_still_accepted():
    # The expert round trips and the old callers use no list, so their behaviour does not change.
    annotation = changed(("measurements", 0, "property", "volume_fraction"))
    assert validate_annotation(annotation) == []


def test_counts():
    assert annotation_counts(ONE_MATERIAL) == {"materials": 1, "measurements": 1, "events": 2}
