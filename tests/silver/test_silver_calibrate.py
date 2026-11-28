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
from alloy_rag.splits import GOLD_DEV_PAPER_IDS

PAPER_A = "doi_10_3390__e21050448"  # 7 question rows, a dev paper
PAPER_B = "doi_10_3390__e21030288"  # 8 question rows, a test paper
# The expert question rows: 311 in all, 118 in the 6 dev papers and 193 in the 13 test papers.
N_EXPERT, N_DEV_EXPERT, N_TEST_EXPERT = 311, 118, 193


def event(
    kind: str, temperature: str = "", unit: str = "degree_Celsius", duration: str = "", hours: str = "hour"
) -> dict:
    """One process event as the row builder writes it. An event without a temperature or a duration has no unit for
    it either. The duration unit is given by `hours`, such as "hour" or "minute"."""
    return {
        "kind": kind,
        "temperature": temperature,
        "temperature_unit": unit if temperature else "",
        "duration": duration,
        "duration_unit": hours if duration else "",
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
    """One material-level EXACT row: CoCrFeNi, a yield strength of 400 megapascal, arc melted and annealed at 700 °C
    (no duration), with no test temperature and no statistic. The keyword arguments change single fields."""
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
    assert process_signature(row()) == (("ArcMelting", None, None), ("Annealing", 973.0, None))
    with_cut = row(
        process_events_json=events(event("Mixing"), event("ArcMelting"), event("Cut"), event("Annealing", "700"))
    )
    assert process_signature(with_cut) == process_signature(row())
    assert rows_match(with_cut, row(), strict=True)


def test_a_mixing_step_that_is_not_first_stays_in_the_signature():
    mixing_later = row(process_events_json=events(event("ArcMelting"), event("Mixing"), event("Annealing", "700")))
    assert process_signature(mixing_later) == (
        ("ArcMelting", None, None),
        ("Mixing", None, None),
        ("Annealing", 973.0, None),
    )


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
    assert process_signature(with_prep) == (("ArcMelting", None, None), ("Annealing", 973.0, None))
    assert process_signature(with_prep, strict=True) == (
        ("Grinding", None, None),
        ("ArcMelting", None, None),
        ("Polishing", None, None),
        ("Annealing", 973.0, None),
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


# --- Durations and statistics (ruling R15) ---


def annealed_for(duration: str, hours: str = "hour") -> GroundTruthRow:
    return row(
        process_events_json=events(event("ArcMelting"), event("Annealing", "700", duration=duration, hours=hours))
    )


def test_an_event_duration_is_part_of_the_signature_in_hours():
    assert process_signature(annealed_for("72")) == (("ArcMelting", None, None), ("Annealing", 973.0, 72.0))
    assert process_signature(annealed_for("30", hours="minute"))[1] == ("Annealing", 973.0, 0.5)


def test_another_annealing_duration_is_a_process_miss_in_both_modes():
    assert miss_reason(annealed_for("72"), [annealed_for("24")]) == "process"
    assert miss_reason(annealed_for("72"), [annealed_for("24")], strict=True) == "process"


def test_two_durations_agree_within_one_percent_in_any_unit():
    # 4320 minutes is 72 h, and 72.5 h is 0.7 % from 72 h; 73 h is 1.4 % from it.
    assert rows_match(annealed_for("4320", hours="minute"), annealed_for("72"), strict=True)
    assert rows_match(annealed_for("72.5"), annealed_for("72"), strict=True)
    assert not rows_match(annealed_for("73"), annealed_for("72"))


def test_a_missing_duration_matches_only_when_lenient():
    assert rows_match(annealed_for("72"), row())
    assert rows_match(row(), annealed_for("72"))
    assert miss_reason(annealed_for("72"), [row()], strict=True) == "process"


def test_another_statistic_is_a_statistic_miss_in_both_modes():
    assert miss_reason(row(statistic="upper"), [row(statistic="lower")]) == "statistic"
    assert miss_reason(row(statistic="upper"), [row(statistic="lower")], strict=True) == "statistic"


def test_a_missing_statistic_matches_only_when_lenient():
    assert rows_match(row(statistic="mean"), row())
    assert rows_match(row(), row(statistic="mean"))
    assert not rows_match(row(statistic="mean"), row(), strict=True)
    assert differing_fields(row(statistic="mean"), row(), strict=True) == ["statistic"]


def test_another_percentile_is_a_statistic_miss_in_both_modes():
    # The row builder keeps the percentile in measurement_group, after the method name when there is one.
    p90 = row(statistic="percentile", measurement_group="ASTM E-112 optical comparison;p90")
    p50 = row(statistic="percentile", measurement_group="ASTM E-112 optical comparison;p50")
    assert miss_reason(p90, [p50]) == "statistic"
    assert miss_reason(p90, [p50], strict=True) == "statistic"
    assert rows_match(p90, row(statistic="percentile", measurement_group="p90"), strict=True)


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
    # Fields of one row are joined by "+", in the order value, test_temperature, process, statistic.
    hotter_and_higher = row(value_num=500.0, process_events_json=events(event("ArcMelting"), event("Annealing", "750")))
    assert miss_reason(hotter_and_higher, [row()]) == "value+process"
    assert miss_reason(replace(hotter_and_higher, statistic="upper"), [row(statistic="lower")]) == (
        "value+process+statistic"
    )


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


def test_writer_annotations_calibrate_perfectly_but_two_papers_are_an_incomplete_calibration(data_v2):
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
    n_dev = sum(len(expert_rows(paper_id)) for paper_id in GOLD_DEV_PAPER_IDS)
    assert (n_expert, n_dev, n_expert - n_dev) == (N_EXPERT, N_DEV_EXPERT, N_TEST_EXPERT)
    # The top level is the gate: the 13 test papers. PAPER_B is the only test paper with rows here.
    assert report["n_expert"] == N_TEST_EXPERT
    assert report["precision"] == 1.0 and report["recall"] == pytest.approx(8 / N_TEST_EXPERT)
    assert report["groups"]["all"]["n_expert"] == N_EXPERT
    assert report["groups"]["all"]["recall"] == pytest.approx(15 / N_EXPERT)
    assert report["groups"]["dev"]["recall"] == pytest.approx(7 / N_DEV_EXPERT)
    assert report["cost_usd"] == pytest.approx(1.25)
    # 17 gold papers have no extract line, so a precision of 1.0 still does not pass (ruling R16).
    assert report["n_incomplete"] == 17 and report["passed"] is False
    assert verdict_line(report) == (
        "STOP: calibration incomplete: 17 of 19 gold papers have no finished extraction; run the gold extraction again"
    )


def every_gold_paper(data_dir, annotations=None, stops=None):
    """Write one extract line for every gold paper: the writer annotation, unless annotations or stops say otherwise."""
    annotations, stops = annotations or {}, stops or {}
    for paper_id in gold_paper_ids():
        stop = stops.get(paper_id, "submitted")
        annotation = annotations.get(paper_id, writer_annotation(paper_id)) if stop == "submitted" else None
        write_extraction(data_dir, paper_id, annotation, stop=stop)


def test_real_extractor_failures_count_against_recall_and_do_not_block_a_pass(data_v2):
    every_gold_paper(data_v2, stops={PAPER_A: "turn_limit", PAPER_B: "refusal"})

    report = calibration_report(data_v2)

    assert report["n_incomplete"] == 0 and report["passed"] is True
    assert report["precision"] == 1.0 and report["recall"] == pytest.approx((N_TEST_EXPERT - 8) / N_TEST_EXPERT)
    assert report["groups"]["all"]["recall"] == pytest.approx((N_EXPERT - 15) / N_EXPERT)
    assert {failure["stop"] for failure in report["failures"]} == {"turn_limit", "refusal"}
    assert verdict_line(report) == "PASS"


def test_an_api_error_paper_makes_the_calibration_incomplete(data_v2):
    every_gold_paper(data_v2, stops={PAPER_A: "api_error"})

    report = calibration_report(data_v2)

    assert report["precision"] == 1.0 and report["passed"] is False
    assert verdict_line(report).startswith("STOP: calibration incomplete: 1 of 19 gold papers")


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
    # PAPER_A is a dev paper, so its 7 matches count in the dev and all groups, not in the gate.
    assert report["matched_expert"] == 0 and report["recall"] == 0.0
    assert report["groups"]["all"]["matched_expert"] == 7
    assert report["groups"]["all"]["recall"] == pytest.approx(7 / N_EXPERT)


def test_an_ok_line_without_its_annotation_file_is_a_failure(data_v2):
    write_extraction(data_v2, PAPER_A, writer_annotation(PAPER_A))
    silver_path(data_v2, f"{ANNOTATION_DIR}/{PAPER_A}.json").unlink()

    report = calibration_report(data_v2)

    assert {"paper_id": PAPER_A, "stop": "annotation_missing"} in report["failures"]
    assert report["papers"][PAPER_A]["n_extracted"] == 0
    assert report["n_incomplete"] == 19 and report["passed"] is False


def two_wrong_values(paper_id: str) -> dict:
    """The writer annotation of a paper, with the values of its first two measurements made wrong."""
    annotation = copy.deepcopy(writer_annotation(paper_id))
    measurements = [m for material in annotation["materials"] for m in material["measurements"]]
    for m in measurements[:2]:
        m["value"] = 123456.0
    return annotation


def test_the_stop_rule_and_the_json_file(data_v2, tmp_path, capsys):
    # PAPER_B has 8 question rows and 2 of them get a wrong value. Every other gold paper ends with a real extractor
    # failure, so the calibration is complete and precision is 6/8 = 0.75.
    stops = {paper_id: "turn_limit" for paper_id in gold_paper_ids() if paper_id != PAPER_B}
    every_gold_paper(data_v2, annotations={PAPER_B: two_wrong_values(PAPER_B)}, stops=stops)
    out = tmp_path / "results" / "silver-calibration.md"

    main(["--data", str(data_v2), "--out", str(out)])

    printed = capsys.readouterr().out.strip().splitlines()
    assert printed[-1] == "STOP: precision 0.75 is under 0.80; do not run candidates"
    saved = json.loads(silver_path(data_v2, CALIBRATION_FILE).read_text(encoding="utf-8"))
    assert saved["precision"] == 0.75 and saved["passed"] is False
    assert saved["recall"] == pytest.approx(6 / N_TEST_EXPERT)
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
    report = {"precision": None, "passed": False, "n_incomplete": 0, "n_papers": 19}
    assert verdict_line(report) == "STOP: there is no extracted row, so there is no precision; do not run candidates"


def test_the_stop_line_never_rounds_a_share_up_to_the_stop_value():
    # 239 of 300 is 0.7967, which two decimals would write as 0.80.
    complete = {"n_incomplete": 0, "n_papers": 19}
    assert verdict_line({"precision": 239 / 300, "passed": False} | complete) == (
        "STOP: precision 0.797 is under 0.80; do not run candidates"
    )
    assert verdict_line({"precision": 0.80, "passed": True} | complete) == "PASS"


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
    assert "duration" in markdown and "statistic" in markdown and "percentile" in markdown


# --- The gate: the 13 test gold papers (calibration v2) ---


def all_values_wrong(paper_id: str) -> dict:
    """The writer annotation of a paper with every value made wrong, so none of its rows matches."""
    annotation = copy.deepcopy(writer_annotation(paper_id))
    for material in annotation["materials"]:
        for m in material["measurements"]:
            m["value"] = 123456.0
    return annotation


def test_each_paper_knows_its_split(data_v2):
    every_gold_paper(data_v2)
    report = calibration_report(data_v2)
    dev_ids = {paper_id for paper_id, entry in report["papers"].items() if entry["split"] == "dev"}
    assert dev_ids == set(GOLD_DEV_PAPER_IDS)
    assert sum(entry["split"] == "test" for entry in report["papers"].values()) == 13
    assert report["gate_group"] == "test"


def test_the_gate_uses_the_test_papers_only(data_v2):
    # The dev papers tune the prompt, so even all-wrong dev papers do not block a pass.
    every_gold_paper(data_v2, annotations={paper_id: all_values_wrong(paper_id) for paper_id in GOLD_DEV_PAPER_IDS})

    report = calibration_report(data_v2)

    assert report["passed"] is True and report["precision"] == 1.0
    assert report["groups"]["test"]["precision"] == 1.0
    assert report["groups"]["dev"]["precision"] == 0.0
    assert report["groups"]["all"]["precision"] < PRECISION_STOP
    assert verdict_line(report) == "PASS"


def test_bad_test_papers_fail_even_with_perfect_dev_papers(data_v2):
    test_ids = [paper_id for paper_id in gold_paper_ids() if paper_id not in GOLD_DEV_PAPER_IDS]
    every_gold_paper(data_v2, annotations={paper_id: all_values_wrong(paper_id) for paper_id in test_ids})

    report = calibration_report(data_v2)

    assert report["passed"] is False and report["precision"] == 0.0
    assert report["groups"]["dev"]["precision"] == 1.0
    assert verdict_line(report) == "STOP: precision 0.00 is under 0.80; do not run candidates"


def test_an_incomplete_dev_paper_still_blocks_a_pass(data_v2):
    every_gold_paper(data_v2, stops={PAPER_A: "api_error"})

    report = calibration_report(data_v2)

    assert report["precision"] == 1.0 and report["n_incomplete"] == 1 and report["passed"] is False
    assert verdict_line(report).startswith("STOP: calibration incomplete: 1 of 19 gold papers")


def test_the_report_shows_the_gate_the_tuning_papers_and_all_papers(data_v2):
    every_gold_paper(data_v2, annotations={PAPER_A: all_values_wrong(PAPER_A)})

    markdown = format_report(calibration_report(data_v2))

    assert "| Gate (13 test papers) |" in markdown
    assert "| Tuning (6 dev papers, not the gate) |" in markdown
    assert "| All 19 papers |" in markdown
    assert "| Paper | Split | Stop |" in markdown
    assert f"| {PAPER_A} | dev | submitted |" in markdown and f"| {PAPER_B} | test | submitted |" in markdown
    assert "13 test gold papers" in markdown and "6 dev gold papers" in markdown
    # The misses of the dev papers have their own column, so a stop can be diagnosed without opening test rows.
    assert "| Reason | Lenient, gate (13 test papers) | Strict, gate | Lenient, tuning (6 dev papers) |" in markdown
    assert "| value | 0 | 0 | 7 |" in markdown


def test_the_printed_summary_names_the_gate_and_all_papers(data_v2, tmp_path, capsys):
    every_gold_paper(data_v2, annotations={PAPER_A: all_values_wrong(PAPER_A)})

    main(["--data", str(data_v2), "--out", str(tmp_path / "calibration.md")])

    summary = capsys.readouterr().out.strip().splitlines()[-2]
    assert summary.startswith("gate, 13 test papers: precision 1.00 (strict 1.00), recall 1.00 (strict 1.00); ")
    assert "all 19 papers: precision 0.98, recall 0.98; " in summary
    assert summary.endswith(f"report written to {tmp_path / 'calibration.md'}")
