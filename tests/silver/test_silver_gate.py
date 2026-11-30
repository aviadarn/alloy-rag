"""Tests of the silver answer gate. Hand-made rows test each comparison rule; real gold papers test the whole gate.

No model is called: the blind and judge runners are fake functions that read the question from the prompt.
"""

import json

import anthropic
import pytest
from litxbench.litxalloy import papers

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.ground_truth import GroundTruthRow
from alloy_rag.questions import gold_paper_text
from alloy_rag.silver import extract, gate
from alloy_rag.silver.extract import ANNOTATION_DIR, ANSWER_GATE_FILE, EXTRACT_FILE, answer_gate_problem
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path
from alloy_rag.silver.schema import annotation_from_experiments

ALLOY = "CoCrFeNi"


def events(*steps):
    """Process events as JSON: each step is (kind, temperature in °C or None)."""
    return json.dumps(
        [
            {
                "kind": kind,
                "temperature": None if t is None else str(t),
                "temperature_unit": None if t is None else "degree_Celsius",
                "duration": None,
                "duration_unit": None,
            }
            for kind, t in steps
        ]
    )


def row(value=400.0, prop="yield_strength_tension", process=(("ArcMelting", None),), temp="", unit="megapascal"):
    return GroundTruthRow(
        paper_id="P", material_id="m1", material_name=ALLOY, composition=ALLOY, composition_key=composition_key(ALLOY),
        process="", process_events_json=events(*process), level="material", config_name="", property=prop,
        value_raw=f"{value:g}", value_num=value, qualifier="EXACT", unit=unit, source="Table 1", source_type="table",
        test_temperature=temp, test_temperature_unit="degree_Celsius" if temp else "",
    )  # fmt: skip


ANSWERABLE = {"answerable": True, "unanswerable_kind": ""}


def test_the_same_value_of_the_same_state_agrees():
    assert gate.compare_question(ANSWERABLE, row(), [row()]) == "agree"


def test_another_value_of_the_same_state_disagrees():
    assert gate.compare_question(ANSWERABLE, row(410.0), [row(400.0)]) == "disagree"


def test_room_temperature_written_as_25_c_matches_an_empty_one():
    assert gate.compare_question(ANSWERABLE, row(temp="25"), [row()]) == "agree"


def test_no_expert_row_of_this_alloy_and_property_is_not_comparable():
    assert gate.compare_question(ANSWERABLE, row(), [row(prop="vickers_hardness")]) == "not_comparable"


ANNEALED_700 = (("ArcMelting", None), ("Annealing", 700))
ANNEALED_900 = (("ArcMelting", None), ("Annealing", 900))
ANNEALED_800 = (("ArcMelting", None), ("Annealing", 800))


def test_siblings_pick_the_expert_row_of_the_same_state():
    experts = [row(400.0, process=ANNEALED_700), row(500.0, process=ANNEALED_900)]
    assert gate.compare_question(ANSWERABLE, row(500.0, process=ANNEALED_900), experts) == "agree"
    # The value of the other state is a wrong-state answer.
    assert gate.compare_question(ANSWERABLE, row(400.0, process=ANNEALED_900), experts) == "disagree"


def test_siblings_with_no_row_of_the_same_state_are_unclear():
    experts = [row(400.0, process=ANNEALED_700), row(500.0, process=ANNEALED_900)]
    assert gate.compare_question(ANSWERABLE, row(500.0, process=ANNEALED_800), experts) == "unclear"


def test_one_expert_value_without_the_same_state_decides_alone():
    experts = [row(400.0, process=ANNEALED_700)]
    assert gate.compare_question(ANSWERABLE, row(400.0, process=ANNEALED_800), experts) == "agree"
    assert gate.compare_question(ANSWERABLE, row(450.0, process=ANNEALED_800), experts) == "disagree"


SWAP = {"answerable": False, "unanswerable_kind": "property_swap", "property": "vickers_hardness"}


def test_a_property_swap_that_the_experts_measured_disagrees():
    assert gate.compare_question(SWAP, row(), [row(), row(300.0, prop="vickers_hardness", unit="HV")]) == "disagree"
    assert gate.compare_question(SWAP, row(), [row()]) == "not_comparable"


def shift(new):
    return {
        "answerable": False,
        "unanswerable_kind": "temperature_shift",
        "property": "yield_strength_tension",
        "shifted_process_events_json": events(("ArcMelting", None), ("Annealing", new)),
    }


def test_a_temperature_shift_disagrees_only_when_the_experts_give_the_shifted_temperature():
    silver = row(process=ANNEALED_700)
    assert gate.compare_question(shift(750), silver, [row(process=(("ArcMelting", None), ("Annealing", 750)))]) == (
        "disagree"
    )
    # An expert annealing without a temperature does not say the paper reports 750 °C.
    assert gate.compare_question(shift(750), silver, [row(process=(("ArcMelting", None), ("Annealing", None)))]) == (
        "not_comparable"
    )
    # The original, unshifted row never counts.
    assert gate.compare_question(shift(750), silver, [row(process=ANNEALED_700)]) == "not_comparable"


@pytest.mark.parametrize(
    ("pending", "missing", "comparable", "agree", "passed"),
    [
        (0, 0, 60, 57, True),  # exactly 0.95
        (0, 0, 60, 56, False),
        (0, 0, 59, 59, False),  # too few to decide
        (1, 0, 100, 100, False),  # a pending question blocks a pass
        (0, 1, 100, 100, False),  # a test paper without a finished extraction blocks a pass
    ],
)
def test_the_bar(pending, missing, comparable, agree, passed):
    assert gate.decide_gate(pending, missing, comparable, agree) is passed


# --- The whole gate on real gold papers, whose silver annotation is the experts' own ---

DEV_PAPER = "doi_10_3390__e21020122"
TEST_PAPERS = ["doi_10_3390__e21020114", "doi_10_3390__e21010015"]


def add_gold_extraction(data_dir, paper_id):
    append_jsonl(
        silver_path(data_dir, EXTRACT_FILE),
        {"paper_id": paper_id, "kind": "gold", "ok": True, "stop": "submitted", "cost_usd": 0.2},
    )
    path = silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(annotation_from_experiments(papers[paper_id])), encoding="utf-8")
    (data_dir / "papers" / "gold" / f"{paper_id}.md").write_text(gold_paper_text(paper_id), encoding="utf-8")


def fake_runners(records):
    """A blind runner that answers each question's gold value, and a judge that confirms every question."""
    by_text = {r["question"]: r for r in records}

    def asked(prompt):
        return next(r for text, r in by_text.items() if prompt.rstrip().endswith(text) or f"\n{text}\n" in prompt)

    def blind(prompt, schema):
        q = asked(prompt)
        if not q["answerable"]:
            return {"value": None, "unit": None, "not_found": True, "where": ""}
        return {"value": q["gold_value"], "unit": q["gold_unit"], "not_found": False, "where": "Table 1"}

    def judge(prompt, schema):
        q = asked(prompt)
        return {"reported_exactly": q["answerable"], "sibling_risk": False, "wording_changes_answer": False, "note": ""}

    return blind, judge


def build_and_check(data_dir, split, worded=True):
    records = gate.build_gate_questions(data_dir, split)
    if worded:
        for record in records:
            record["wording"] = "llm"  # as if the model worded every question
    gate.write_gate_questions(data_dir, split, records)
    blind, judge = fake_runners(records)
    gate.run_gate_checks(data_dir, split, blind, judge, workers=2)
    return records


def test_gate_questions_get_their_own_qids_split_and_files(data_v2):
    add_gold_extraction(data_v2, DEV_PAPER)
    records = gate.build_gate_questions(data_v2, "dev")
    assert records and {r["paper_id"] for r in records} == {DEV_PAPER}
    assert min(r["qid"] for r in records) == "g0001" and {r["split"] for r in records} == {"gate_dev"}
    assert all("row_id" in r for r in records)
    assert not silver_path(data_v2, "qids.jsonl").exists()  # the test2 registry is untouched


def test_the_dev_gate_reports_but_never_writes_the_answer_gate_file(data_v2):
    add_gold_extraction(data_v2, DEV_PAPER)
    build_and_check(data_v2, "dev")

    report = gate.gate_report(data_v2, "dev")

    assert report["n_pending"] == 0 and report["n_kept"] > 0
    assert report["agree"] == report["comparable"] > 0 and report["accuracy"] == 1.0
    assert report["passed"] is None
    gate.main(["--data", str(data_v2), "--split", "dev", "--report", "--out", str(data_v2 / "dev.md")])
    assert not silver_path(data_v2, ANSWER_GATE_FILE).exists()
    assert "# Silver answer gate" in (data_v2 / "dev.md").read_text(encoding="utf-8")


def test_pending_questions_block_the_test_gate(data_v2, monkeypatch):
    monkeypatch.setattr(gate, "split_papers", lambda split: TEST_PAPERS)
    for paper_id in TEST_PAPERS:
        add_gold_extraction(data_v2, paper_id)
    gate.write_gate_questions(data_v2, "test", gate.build_gate_questions(data_v2, "test"))

    report = gate.gate_report(data_v2, "test")

    assert report["n_pending"] > 0 and report["passed"] is False


def test_the_test_gate_opens_the_candidates(data_v2, monkeypatch, capsys):
    monkeypatch.setattr(gate, "split_papers", lambda split: TEST_PAPERS)
    for paper_id in TEST_PAPERS:
        add_gold_extraction(data_v2, paper_id)
    build_and_check(data_v2, "test")

    gate.main(["--data", str(data_v2), "--split", "test", "--report", "--out", str(data_v2 / "gate.md")])

    saved = json.loads(silver_path(data_v2, ANSWER_GATE_FILE).read_text(encoding="utf-8"))
    assert saved["split"] == "test" and saved["comparable"] >= 60 and saved["accuracy"] == 1.0
    assert saved["passed"] is True and answer_gate_problem(data_v2) is None
    assert "PASS" in capsys.readouterr().out


def test_candidates_need_a_passed_answer_gate_not_the_old_calibration(data_v2, monkeypatch, capsys):
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: object())
    monkeypatch.setattr(
        extract,
        "run_extractor",
        lambda *a, **k: ({"ok": False, "stop": "refusal", "n_turns": 1, "n_validations": 0, "cost_usd": 0.5}, None),
    )
    # The old calibration stopped the pipeline; it no longer decides.
    silver_path(data_v2, extract.CALIBRATION_FILE).write_text(json.dumps({"precision": 0.69, "passed": False}))
    args = ["--data", str(data_v2), "--candidates", "--budget-usd", "5"]

    assert "answer_gate.json is missing" in answer_gate_problem(data_v2)
    with pytest.raises(SystemExit):
        extract.main(args)
    assert "refused" in capsys.readouterr().out

    silver_path(data_v2, ANSWER_GATE_FILE).write_text(json.dumps({"split": "test", "passed": False, "accuracy": 0.9}))
    assert "did not pass" in answer_gate_problem(data_v2)

    silver_path(data_v2, ANSWER_GATE_FILE).write_text(json.dumps({"split": "dev", "passed": True}))
    assert "test" in answer_gate_problem(data_v2)

    silver_path(data_v2, ANSWER_GATE_FILE).write_text(json.dumps({"split": "test", "passed": True, "accuracy": 1.0}))
    assert answer_gate_problem(data_v2) is None
    extract.main(args)  # no candidates scored, so nothing runs, but it is not refused
    assert "refused" not in capsys.readouterr().out
    assert read_jsonl(silver_path(data_v2, EXTRACT_FILE)) == []


def test_an_empty_silver_temperature_that_fits_siblings_of_different_values_is_unclear():
    # The silver annealing has no temperature, so it fits both expert states leniently; the value cannot pick one.
    experts = [row(400.0, process=ANNEALED_700), row(500.0, process=ANNEALED_900)]
    silver_process = (("ArcMelting", None), ("Annealing", None))
    assert gate.compare_question(ANSWERABLE, row(400.0, process=silver_process), experts) == "unclear"
    assert gate.compare_question(ANSWERABLE, row(500.0, process=silver_process), experts) == "unclear"


def test_unworded_questions_keep_the_test_gate_pending(data_v2, monkeypatch):
    monkeypatch.setattr(gate, "split_papers", lambda split: TEST_PAPERS)
    for paper_id in TEST_PAPERS:
        add_gold_extraction(data_v2, paper_id)
    build_and_check(data_v2, "test", worded=False)

    report = gate.gate_report(data_v2, "test")

    assert report["n_pending"] == report["n_questions"] > 0 and report["passed"] is False
    # Nothing was sent to GPT: an unworded question is not the question the candidates would get.
    assert read_jsonl(gate.gate_path(data_v2, gate.CHECK_FILE)) == []


def test_an_exact_state_match_wins_over_a_loose_one():
    # The silver row is exactly the 700 °C expert row; an expert row without a temperature also fits loosely.
    experts = [row(400.0, process=ANNEALED_700), row(500.0, process=(("ArcMelting", None), ("Annealing", None)))]
    assert gate.compare_question(ANSWERABLE, row(400.0, process=ANNEALED_700), experts) == "agree"
    assert gate.compare_question(ANSWERABLE, row(500.0, process=ANNEALED_700), experts) == "disagree"


def test_the_gate_check_needs_an_openai_budget(data_v2):
    with pytest.raises(SystemExit):
        gate.main(["--data", str(data_v2), "--split", "dev", "--check"])


def test_the_gate_checks_stop_at_the_openai_budget(data_v2):
    add_gold_extraction(data_v2, DEV_PAPER)
    records = gate.build_gate_questions(data_v2, "dev")
    for record in records:
        record["wording"] = "llm"
    gate.write_gate_questions(data_v2, "dev", records)
    blind, judge = fake_runners(records)
    dollars_8 = {"input_tokens": 1_000_000, "cached_input_tokens": 0, "output_tokens": 0}

    def paid(runner):
        return lambda prompt, schema: runner(prompt, schema) | {"_usage": dict(dollars_8)}

    result = gate.run_gate_checks(
        data_v2, "dev", paid(blind), paid(judge), workers=1, should_stop=gate.openai_budget_stop(data_v2, 16.0)
    )

    assert result["blind"]["stopped"] == "budget" and result["blind"]["passed"] + result["blind"]["failed"] == 2
    # The budget is spent before the judge starts, so no judge call is made.
    assert result["judge"]["stopped"] == "budget" and result["judge"]["passed"] + result["judge"]["failed"] == 0
    assert gate.openai_spent_total(data_v2) == pytest.approx(16.0)
