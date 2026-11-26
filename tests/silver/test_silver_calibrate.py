"""Tests for the calibration of the silver extractor on the 19 gold papers. No model is called.

The row tests build GroundTruthRow objects by hand. The report tests write fake extract lines and annotations made
by the writer from LitXBench's own expert annotations into the data_v2 fixture, so the expected numbers are known.
"""

import copy
import json
from collections import Counter
from dataclasses import replace

import pytest
from litxbench.core.enums import ProcessKind
from litxbench.litxalloy import papers

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.data.ground_truth import GroundTruthRow, build_ground_truth
from alloy_rag.questions import select_rows
from alloy_rag.silver import extract
from alloy_rag.silver.calibrate import (
    PRECISION_STOP,
    PREP_KINDS,
    calibration_report,
    compare_rows,
    differing_fields,
    format_report,
    main,
    miss_reason,
    process_signature,
    rows_match,
    verdict_line,
)
from alloy_rag.silver.extract import ANNOTATION_DIR, CALIBRATION_FILE, EXTRACT_FILE, calibration_problem
from alloy_rag.silver.ledger import append_jsonl, silver_path
from alloy_rag.silver.schema import annotation_from_experiments

PAPER_A = "doi_10_3390__e21050448"  # 7 question rows
PAPER_B = "doi_10_3390__e21030288"  # 8 question rows


def event(kind: str, temperature: str = "", unit: str = "degree_Celsius") -> dict:
    """One process event as the row builder writes it. An event without a temperature has no unit either."""
    return {
        "kind": kind,
        "temperature": temperature,
        "temperature_unit": unit if temperature else "",
        "duration": "",
        "duration_unit": "",
        "description": "",
    }


def events(*items: dict) -> str:
    return json.dumps(list(items))


ARC_THEN_ANNEAL = events(event("ArcMelting"), event("Annealing", "700"))

BASE_ROW = GroundTruthRow(
    paper_id="P",
    material_id="P#m0",
    material_name="annealed",
    composition="CoCrFeNi",
    composition_key=composition_key("CoCrFeNi"),
    process="",
    process_events_json=ARC_THEN_ANNEAL,
    level="material",
    config_name="",
    property="yield_strength_tension",
    value_raw="400",
    value_num=400.0,
    qualifier="EXACT",
    unit="megapascal",
    source="Table 2",
    source_type="table",
)


def row(**changes) -> GroundTruthRow:
    """One material-level EXACT row: CoCrFeNi, a yield strength of 400 megapascal, arc melted and annealed at 700 °C,
    with no test temperature. The keyword arguments change single fields."""
    return replace(BASE_ROW, **changes)


# --- One row against another ---


def test_the_stop_value_is_the_one_the_extraction_gate_checks():
    assert PRECISION_STOP == 0.80
    assert PRECISION_STOP == extract.MIN_CALIBRATION_PRECISION


def test_a_value_in_another_unit_matches():
    assert rows_match(row(value_num=0.4, unit="gigapascal"), row())


def test_the_tolerance_is_the_scorers():
    # An exact expert value allows 0.5 %: 2 MPa around 400 MPa.
    assert rows_match(row(value_num=402.0), row())
    assert not rows_match(row(value_num=403.0), row())
    assert miss_reason(row(value_num=403.0), [row()]) == "value"
    # An approximate expert value allows 2 %: 8 MPa around 400 MPa.
    approximate = row(qualifier="APPROXIMATE")
    assert rows_match(row(value_num=408.0), approximate)
    assert not rows_match(row(value_num=409.0), approximate)


def test_a_unit_that_measures_something_else_is_a_value_miss():
    assert differing_fields(row(value_num=400.0, unit="micrometer"), row()) == ["value"]


def test_another_test_temperature_is_a_miss_on_that_field():
    extracted = row(test_temperature="25", test_temperature_unit="degree_Celsius")
    assert miss_reason(extracted, [row()]) == "test_temperature"
    assert miss_reason(extracted, [row()], strict=True) == "test_temperature"


def test_two_given_test_temperatures_must_agree_within_half_a_kelvin():
    expert = row(test_temperature="23.0", test_temperature_unit="degree_Celsius")
    # 296.5 K is 0.35 K from 23 °C (296.15 K), and 24 °C is 1 K from it.
    assert rows_match(row(test_temperature="296.5", test_temperature_unit="kelvin"), expert, strict=True)
    assert not rows_match(row(test_temperature="24", test_temperature_unit="degree_Celsius"), expert)


def test_a_cut_step_and_a_first_mixing_step_do_not_change_the_process_signature():
    assert process_signature(row()) == (("ArcMelting", None), ("Annealing", 973.0))
    with_cut = row(
        process_events_json=events(event("Mixing"), event("ArcMelting"), event("Cut"), event("Annealing", "700"))
    )
    assert process_signature(with_cut) == process_signature(row())
    assert rows_match(with_cut, row(), strict=True)


def test_a_mixing_step_that_is_not_first_stays_in_the_signature():
    mixing_later = row(process_events_json=events(event("ArcMelting"), event("Mixing"), event("Annealing", "700")))
    assert process_signature(mixing_later) == (("ArcMelting", None), ("Mixing", None), ("Annealing", 973.0))


def test_an_event_temperature_is_compared_in_kelvin_rounded_to_one_kelvin():
    # 700 °C is 973.15 K, which rounds to 973 K, so the paper's 973 K is the same temperature.
    in_kelvin = row(process_events_json=events(event("ArcMelting"), event("Annealing", "973", unit="kelvin")))
    assert rows_match(in_kelvin, row(), strict=True)


def test_another_annealing_temperature_is_a_process_miss():
    hotter = row(process_events_json=events(event("ArcMelting"), event("Annealing", "750")))
    assert miss_reason(hotter, [row()]) == "process"
    assert miss_reason(hotter, [row()], strict=True) == "process"


def test_another_event_kind_is_a_process_miss_even_when_lenient():
    other_kind = row(process_events_json=events(event("ArcMelting"), event("Homogenization", "700")))
    one_more = row(process_events_json=events(event("ArcMelting"), event("Annealing", "700"), event("WaterQuenching")))
    assert miss_reason(other_kind, [row()]) == "process"
    assert miss_reason(one_more, [row()]) == "process"


# --- Preparation steps (ruling R14) ---


def test_every_preparation_step_is_a_litxbench_process_kind():
    assert set(PREP_KINDS) <= {kind.name for kind in ProcessKind}


def test_preparation_steps_leave_the_signature_only_when_lenient():
    with_prep = row(
        process_events_json=events(
            event("Grinding"), event("ArcMelting"), event("Polishing"), event("Annealing", "700")
        )
    )
    assert process_signature(with_prep) == (("ArcMelting", None), ("Annealing", 973.0))
    assert process_signature(with_prep, strict=True) == (
        ("Grinding", None),
        ("ArcMelting", None),
        ("Polishing", None),
        ("Annealing", 973.0),
    )


def test_an_expert_chain_with_preparation_steps_matches_only_when_lenient():
    expert = row(
        process_events_json=events(event("ArcMelting"), event("AsCast"), event("Grinding"), event("Polishing"))
    )
    extracted = row(process_events_json=events(event("ArcMelting"), event("AsCast")))
    assert rows_match(extracted, expert)
    assert not rows_match(extracted, expert, strict=True)
    assert miss_reason(extracted, [expert], strict=True) == "process"


def test_a_missing_annealing_step_is_a_process_miss_in_both_modes():
    # The expert chain is arc melting, annealing at 700 °C, then grinding; the extracted chain has no annealing.
    expert = row(process_events_json=events(event("ArcMelting"), event("Annealing", "700"), event("Grinding")))
    extracted = row(process_events_json=events(event("ArcMelting"), event("Grinding")))
    assert miss_reason(extracted, [expert]) == "process"
    assert miss_reason(extracted, [expert], strict=True) == "process"


def test_no_expert_row_with_the_alloy_is_a_composition_miss():
    other_alloy = row(composition="CoCrFeNiMn", composition_key=composition_key("CoCrFeNiMn"))
    assert miss_reason(other_alloy, [row()]) == "composition"


def test_an_alloy_without_the_property_is_a_property_miss():
    assert miss_reason(row(property="vickers_hardness"), [row()]) == "property"


def test_the_closest_expert_row_names_the_fields():
    hot_test = {"test_temperature": "800", "test_temperature_unit": "degree_Celsius"}
    # The second expert row differs only in the value, so it is the closest.
    assert miss_reason(row(), [row(value_num=500.0, **hot_test), row(value_num=500.0)]) == "value"
    # Both expert rows differ in one field, so the first one in file order is taken.
    assert miss_reason(row(), [row(**hot_test), row(value_num=500.0)]) == "test_temperature"
    # Two fields of one row are joined by "+", in the order value, test_temperature, process.
    hotter_and_higher = row(value_num=500.0, process_events_json=events(event("ArcMelting"), event("Annealing", "750")))
    assert miss_reason(hotter_and_higher, [row()]) == "value+process"


# --- What the lenient match forgives (ruling R11) ---


def test_an_empty_expert_test_temperature_matches_room_temperature_only_when_lenient():
    room = row(test_temperature="23", test_temperature_unit="degree_Celsius")
    assert rows_match(room, row())
    assert not rows_match(room, row(), strict=True)
    assert miss_reason(room, [row()], strict=True) == "test_temperature"
    # 296.15 K is 23 °C too, and an empty extracted temperature matches an expert 23 °C the same way.
    assert rows_match(row(test_temperature="296.15", test_temperature_unit="kelvin"), row())
    assert rows_match(row(), room)


def test_an_empty_expert_event_temperature_matches_when_lenient():
    expert = row(process_events_json=events(event("ArcMelting"), event("Annealing")))
    assert rows_match(row(), expert)
    assert not rows_match(row(), expert, strict=True)
    assert miss_reason(row(), [expert], strict=True) == "process"
    assert differing_fields(row(), expert) == []
    assert differing_fields(row(), expert, strict=True) == ["process"]


# --- Many rows ---


def test_the_spec_worked_example():
    # The experts have 20 rows; the extractor writes 18, and 16 of them match.
    expert = [row(value_num=100.0 + 10 * i) for i in range(20)]
    extracted = [row(value_num=100.0 + 10 * i) for i in range(16)] + [row(value_num=9999.0), row(value_num=8888.0)]
    result = compare_rows(extracted, expert)
    assert result["precision"] == pytest.approx(16 / 18) and result["recall"] == pytest.approx(0.80)
    assert (result["n_extracted"], result["n_expert"]) == (18, 20)
    assert (result["matched_extracted"], result["matched_expert"]) == (16, 16)
    assert result["miss_reasons"] == Counter({"value": 2})


def test_an_empty_side_has_no_share():
    no_extracted = compare_rows([], [row()])
    assert no_extracted["precision"] is None and no_extracted["recall"] == 0.0
    no_expert = compare_rows([row()], [])
    assert no_expert["precision"] == 0.0 and no_expert["recall"] is None
    assert no_expert["miss_reasons"] == Counter({"composition": 1})


# --- The report on the gold papers ---


def write_extraction(data_dir, paper_id, annotation=None, stop="submitted", cost=1.0):
    """Write one extract line, and the annotation when the paper was submitted, as the extraction driver does."""
    ok = stop == "submitted"
    if ok:
        path = silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(annotation), encoding="utf-8")
    line = {"paper_id": paper_id, "kind": "gold", "ok": ok, "stop": stop, "n_turns": 3, "n_validations": 1}
    append_jsonl(silver_path(data_dir, EXTRACT_FILE), line | {"cost_usd": cost})


def writer_annotation(paper_id: str) -> dict:
    """The experts' own annotation of one gold paper, written in the small format."""
    return annotation_from_experiments(papers[paper_id])


def expert_rows(paper_id: str) -> list[GroundTruthRow]:
    return [r for r in select_rows(build_ground_truth()) if r.paper_id == paper_id]


def test_writer_annotations_calibrate_perfectly(data_v2):
    write_extraction(data_v2, PAPER_A, writer_annotation(PAPER_A), cost=0.5)
    write_extraction(data_v2, PAPER_B, writer_annotation(PAPER_B), cost=0.75)

    report = calibration_report(data_v2)

    paper = report["papers"][PAPER_A]
    assert paper["precision"] == 1.0 and paper["recall"] == 1.0
    assert paper["precision_strict"] == 1.0 and paper["recall_strict"] == 1.0
    assert (paper["n_extracted"], paper["n_expert"]) == (7, 7)
    assert len(report["papers"]) == 19
    assert len(report["failures"]) == 17
    assert {failure["stop"] for failure in report["failures"]} == {"not_run"}
    n_expert = sum(len(expert_rows(paper_id)) for paper_id in gold_paper_ids())
    assert report["n_expert"] == n_expert == 311
    assert report["precision"] == 1.0 and report["recall"] == pytest.approx(15 / 311)
    assert report["passed"] is True
    assert report["cost_usd"] == pytest.approx(1.25)


def test_a_failed_paper_counts_its_expert_rows_and_its_cost(data_v2):
    write_extraction(data_v2, PAPER_A, writer_annotation(PAPER_A), cost=0.5)
    write_extraction(data_v2, PAPER_B, stop="refusal", cost=2.0)
    # A candidate line is not part of the calibration, and its cost is not either.
    append_jsonl(
        silver_path(data_v2, EXTRACT_FILE),
        {"paper_id": "PMC1", "kind": "candidate", "ok": False, "stop": "refusal", "cost_usd": 5.0},
    )

    report = calibration_report(data_v2)

    refused = report["papers"][PAPER_B]
    assert (refused["ok"], refused["stop"], refused["cost_usd"]) == (False, "refusal", 2.0)
    assert (refused["n_extracted"], refused["n_expert"]) == (0, 8)
    assert refused["precision"] is None and refused["recall"] == 0.0
    assert {"paper_id": PAPER_B, "stop": "refusal"} in report["failures"]
    assert report["cost_usd"] == pytest.approx(2.5)
    assert report["matched_expert"] == 7 and report["recall"] == pytest.approx(7 / 311)


def test_an_ok_line_without_its_annotation_file_is_a_failure(data_v2):
    write_extraction(data_v2, PAPER_A, writer_annotation(PAPER_A))
    silver_path(data_v2, f"{ANNOTATION_DIR}/{PAPER_A}.json").unlink()

    report = calibration_report(data_v2)

    assert {"paper_id": PAPER_A, "stop": "annotation_missing"} in report["failures"]
    assert report["papers"][PAPER_A]["n_extracted"] == 0


def two_wrong_values(paper_id: str) -> dict:
    """The writer annotation of a paper, with the values of its first two measurements made wrong."""
    annotation = copy.deepcopy(writer_annotation(paper_id))
    measurements = [m for material in annotation["materials"] for m in material["measurements"]]
    for m in measurements[:2]:
        m["value"] = 123456.0
    return annotation


def test_the_stop_rule_and_the_json_file(data_v2, tmp_path, capsys):
    # PAPER_B has 8 question rows and 2 of them get a wrong value, so precision is 6/8 = 0.75.
    write_extraction(data_v2, PAPER_B, two_wrong_values(PAPER_B))
    out = tmp_path / "results" / "silver-calibration.md"

    main(["--data", str(data_v2), "--out", str(out)])

    printed = capsys.readouterr().out.strip().splitlines()
    assert printed[-1] == "STOP: precision 0.75 is under 0.80; do not run candidates"
    saved = json.loads(silver_path(data_v2, CALIBRATION_FILE).read_text(encoding="utf-8"))
    assert saved["precision"] == 0.75 and saved["passed"] is False
    assert saved["recall"] == pytest.approx(6 / 311)
    assert saved["miss_reasons"] == {"value": 2}
    assert {"precision_strict", "recall_strict", "miss_reasons_strict", "papers", "failures"} <= set(saved)
    assert "STOP: precision 0.75 is under 0.80" in out.read_text(encoding="utf-8")
    assert calibration_problem(data_v2) == "calibration precision 0.75 is under 0.80"


def test_a_perfect_calibration_passes_and_opens_the_gate(data_v2, tmp_path, capsys):
    for paper_id in gold_paper_ids():
        write_extraction(data_v2, paper_id, writer_annotation(paper_id))

    main(["--data", str(data_v2), "--out", str(tmp_path / "calibration.md")])

    assert capsys.readouterr().out.strip().splitlines()[-1] == "PASS"
    saved = json.loads(silver_path(data_v2, CALIBRATION_FILE).read_text(encoding="utf-8"))
    assert (saved["precision"], saved["recall"], saved["precision_strict"], saved["recall_strict"]) == (1, 1, 1, 1)
    assert saved["failures"] == []
    assert calibration_problem(data_v2) is None


def test_no_extracted_row_at_all_is_a_stop():
    report = {"precision": None, "passed": False}
    assert verdict_line(report) == "STOP: there is no extracted row, so there is no precision; do not run candidates"


def test_the_stop_line_never_rounds_a_share_up_to_the_stop_value():
    # 239 of 300 is 0.7967, which two decimals would write as 0.80.
    assert verdict_line({"precision": 239 / 300, "passed": False}) == (
        "STOP: precision 0.797 is under 0.80; do not run candidates"
    )
    assert verdict_line({"precision": 0.80, "passed": True}) == "PASS"


def test_the_report_shows_both_matches_and_holds_no_source_text(data_v2):
    for paper_id in gold_paper_ids():
        annotation = two_wrong_values(paper_id) if paper_id == PAPER_B else writer_annotation(paper_id)
        write_extraction(data_v2, paper_id, annotation)

    report = calibration_report(data_v2)
    markdown = format_report(report)

    quotes = [r.source for r in select_rows(build_ground_truth()) if r.source_type == "quote"]
    assert quotes, "the gold papers have quote sources, so this test checks something"
    for quote in quotes:
        assert quote not in markdown
        assert quote not in json.dumps(report, ensure_ascii=False)
    for paper_id in gold_paper_ids():
        assert f"| {paper_id} |" in markdown
    assert "Strict" in markdown and "23 °C" in markdown
    assert "| value | 2 |" in markdown
    assert "LitXBench was published in April 2026" in markdown
    assert all(kind in markdown for kind in PREP_KINDS)
