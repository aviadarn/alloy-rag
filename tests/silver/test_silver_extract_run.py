"""Tests for silver step 2, the driver: order, budget, resume and the calibration gate. No client is ever built."""

import json

import anthropic
import pytest

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.silver import extract
from alloy_rag.silver.collision import PROMOTED_FILE
from alloy_rag.silver.extract import (
    ANNOTATION_DIR,
    CALIBRATION_FILE,
    EXTRACT_FILE,
    SKIPPED_COLLISION_STOP,
    SKIPPED_STOP,
    calibration_problem,
    candidate_plan,
    gold_jobs,
    plan_skips,
    run_extraction,
)
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path, write_json
from alloy_rag.silver.score import SCORES_FILE

ANNOTATION = {"materials": []}


def fake_extractor(cost=1.0, stops=None, calls=None):
    """An extractor that returns a finished record. stops maps a paper id to a stop other than "submitted"."""
    stops = stops or {}

    def extractor(paper_id, text):
        if calls is not None:
            calls.append(paper_id)
        stop = stops.get(paper_id, "submitted")
        record = {
            "ok": stop == "submitted",
            "stop": stop,
            "n_turns": 4,
            "n_validations": 2,
            "cost_usd": cost,
        }
        return record, (ANNOTATION if stop == "submitted" else None)

    return extractor


def add_scores(data_dir, candidates):
    """Write scores.jsonl with one gold line (total 7) and the given candidates as {pmcid: (total, text)}."""
    path = silver_path(data_dir, SCORES_FILE)
    append_jsonl(path, {"paper_id": gold_paper_ids()[0], "kind": "gold", "rule": None, "total": 7})
    for pmcid, (total, text) in candidates.items():
        append_jsonl(path, {"paper_id": pmcid, "kind": "candidate", "rule": None, "total": total})
        candidate_file = silver_path(data_dir, f"candidates/{pmcid}.md")
        candidate_file.parent.mkdir(parents=True, exist_ok=True)
        candidate_file.write_text(text, encoding="utf-8")


def write_calibration(data_dir, precision, passed=None, **more):
    """Write a minimal calibration.json. passed is precision >= 0.80 unless it is given."""
    passed = precision >= 0.80 if passed is None else passed
    data = {"precision": precision, "passed": passed, **more}
    silver_path(data_dir, CALIBRATION_FILE).write_text(json.dumps(data), encoding="utf-8")


def test_a_gold_run_writes_one_line_and_one_annotation_per_paper(data_v2):
    jobs = gold_jobs(data_v2)
    assert [paper_id for paper_id, _ in jobs] == gold_paper_ids()

    summary = run_extraction(jobs, "gold", data_v2, 100.0, fake_extractor())

    lines = read_jsonl(silver_path(data_v2, EXTRACT_FILE))
    assert [line["paper_id"] for line in lines] == gold_paper_ids()
    assert all(line["kind"] == "gold" and line["stop"] == "submitted" for line in lines)
    annotations = sorted((silver_path(data_v2, ANNOTATION_DIR)).glob("*.json"))
    assert len(annotations) == len(gold_paper_ids())
    assert json.loads(annotations[0].read_text(encoding="utf-8")) == ANNOTATION
    assert summary["total_usd"] == pytest.approx(len(gold_paper_ids()))
    cost = json.loads(silver_path(data_v2, "cost_extract_gold.json").read_text(encoding="utf-8"))
    assert cost["budget_usd"] == 100.0


def test_a_failed_paper_has_a_line_but_no_annotation(data_v2):
    first = gold_paper_ids()[0]
    run_extraction(gold_jobs(data_v2)[:2], "gold", data_v2, 100.0, fake_extractor(stops={first: "refusal"}))

    assert not (silver_path(data_v2, ANNOTATION_DIR) / f"{first}.json").exists()
    assert len(list(silver_path(data_v2, ANNOTATION_DIR).glob("*.json"))) == 1


def test_a_rerun_skips_finished_papers_and_retries_api_errors(data_v2):
    jobs = gold_jobs(data_v2)[:3]
    first, second, third = (paper_id for paper_id, _ in jobs)
    run_extraction(jobs, "gold", data_v2, 100.0, fake_extractor(stops={first: "api_error", second: "refusal"}))

    calls = []
    run_extraction(jobs, "gold", data_v2, 100.0, fake_extractor(calls=calls))

    assert calls == [first]  # the refusal is final, the api_error is tried again
    lines = read_jsonl(silver_path(data_v2, EXTRACT_FILE))
    assert [line["stop"] for line in lines if line["paper_id"] == first] == ["api_error", "submitted"]
    assert third in {line["paper_id"] for line in lines}


def test_the_budget_stops_before_the_next_paper(data_v2):
    summary = run_extraction(gold_jobs(data_v2), "gold", data_v2, 1.5, fake_extractor(cost=1.0))

    assert len(read_jsonl(silver_path(data_v2, EXTRACT_FILE))) == 2
    assert summary["stopped"] == "budget"

    # The old lines count, so a rerun with the same budget starts nothing.
    calls = []
    run_extraction(gold_jobs(data_v2), "gold", data_v2, 1.5, fake_extractor(calls=calls))
    assert calls == []


def test_max_new_limits_the_papers_of_one_run(data_v2):
    summary = run_extraction(gold_jobs(data_v2), "gold", data_v2, 100.0, fake_extractor(), max_new=3)

    assert summary["n_run"] == 3
    assert len(read_jsonl(silver_path(data_v2, EXTRACT_FILE))) == 3


def test_candidates_go_in_order_of_fewest_removed_distractors(data_v2):
    # PMC101 writes Al0.5CoCrFeNi six times, so a paper on that alloy removes it (1). The other paper removes none.
    on_collision = "We made Al0.5CoCrFeNi here. " * 5
    on_new_alloy = "We made Al0.3CoCrFeNi here. " * 5
    add_scores(data_v2, {"PMC300": (10, on_collision), "PMC301": (8, on_new_alloy)})

    plan = candidate_plan(data_v2)

    assert [(e["paper_id"], e["removed_estimate"], e["total"]) for e in plan] == [("PMC301", 0, 8), ("PMC300", 1, 10)]
    assert plan[1]["likely_alloys"]


def test_a_candidate_that_would_remove_more_than_5_distractors_is_skipped_for_free(data_v2):
    text = "We made Al0.7CoCrFeNi here. " * 5
    for n in range(6):
        (data_v2 / "papers" / "distractors" / f"PMC9{n}.md").write_text(text, encoding="utf-8")
    add_scores(data_v2, {"PMC300": (9, text)})
    plan = candidate_plan(data_v2)
    assert plan[0]["removed_estimate"] == 6

    assert plan[0]["skip"] == SKIPPED_STOP

    calls = []
    run_extraction([("PMC300", text)], "candidate", data_v2, 100.0, fake_extractor(calls=calls), skip=plan_skips(plan))

    (line,) = read_jsonl(silver_path(data_v2, EXTRACT_FILE))
    assert (line["stop"], line["cost_usd"], line["removed_estimate"]) == ("skipped_collision_cost", 0.0, 6)
    assert calls == []


def run_candidates(data_dir, calls):
    """One candidate run as main does it: the plan is computed again from the files of now."""
    plan = candidate_plan(data_dir)
    jobs = [(e["paper_id"], silver_path(data_dir, f"candidates/{e['paper_id']}.md").read_text()) for e in plan]
    return run_extraction(jobs, "candidate", data_dir, 100.0, fake_extractor(calls=calls), skip=plan_skips(plan))


def candidate_stops(data_dir):
    return [(line["stop"], line.get("removed_estimate")) for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE))]


def test_a_skip_is_recomputed_on_every_run_and_written_again_only_when_it_changes(data_v2):
    text = "We made Al0.7CoCrFeNi here. " * 5
    distractors = data_v2 / "papers" / "distractors"
    for n in range(6):
        (distractors / f"PMC9{n}.md").write_text(text, encoding="utf-8")
    add_scores(data_v2, {"PMC300": (9, text)})
    calls = []

    run_candidates(data_v2, calls)
    run_candidates(data_v2, calls)
    # Nothing changed, so the second run wrote no second skip line, and the skip line did not count as done.
    assert candidate_stops(data_v2) == [(SKIPPED_STOP, 6)]

    (distractors / "PMC96.md").write_text(text, encoding="utf-8")
    run_candidates(data_v2, calls)
    assert candidate_stops(data_v2) == [(SKIPPED_STOP, 6), (SKIPPED_STOP, 7)]
    assert calls == []

    # Two distractors leave the corpus (a promote removed them), so the estimate drops to 5 and the paper runs.
    (distractors / "PMC95.md").unlink()
    (distractors / "PMC96.md").unlink()
    summary = run_candidates(data_v2, calls)
    assert calls == ["PMC300"] and summary["n_run"] == 1
    assert candidate_stops(data_v2)[-1] == ("submitted", None)

    # A received reply is final: a later skip does not replace it, and nothing runs again.
    for n in range(5, 9):
        (distractors / f"PMC9{n}.md").write_text(text, encoding="utf-8")
    run_candidates(data_v2, calls)
    assert calls == ["PMC300"] and len(candidate_stops(data_v2)) == 3


def test_an_api_error_line_is_replaced_by_a_skip_when_the_paper_would_now_be_skipped(data_v2):
    text = "We made Al0.7CoCrFeNi here. " * 5
    for n in range(6):
        (data_v2 / "papers" / "distractors" / f"PMC9{n}.md").write_text(text, encoding="utf-8")
    add_scores(data_v2, {"PMC300": (9, text)})
    append_jsonl(silver_path(data_v2, EXTRACT_FILE),
                 {"paper_id": "PMC300", "kind": "candidate", "ok": False, "stop": "api_error", "cost_usd": 0.4})  # fmt: skip
    calls = []
    summary = run_candidates(data_v2, calls)
    assert calls == [] and candidate_stops(data_v2)[-1] == (SKIPPED_STOP, 6)
    # The old api_error line still counts for the budget.
    assert summary["total_usd"] == pytest.approx(0.4)


def write_promoted(data_dir, alloys):
    write_json(silver_path(data_dir, PROMOTED_FILE),
               {"target": 20, "promoted": [{"paper_id": "PMC1", "alloys": alloys, "removed": {}}], "removed_total": 0})  # fmt: skip


def test_a_candidate_that_studies_a_promoted_alloy_is_skipped_until_it_no_longer_does(data_v2):
    text = "We made Al0.3CoCrFeNi here. " * 5
    key = composition_key("Al0.3CoCrFeNi")
    add_scores(data_v2, {"PMC301": (8, text)})
    write_promoted(data_v2, [key])

    plan = candidate_plan(data_v2)
    assert (plan[0]["skip"], plan[0]["studies_promoted"], plan[0]["removed_estimate"]) == (
        SKIPPED_COLLISION_STOP, [key, 5], 0
    )  # fmt: skip
    calls = []
    run_candidates(data_v2, calls)
    run_candidates(data_v2, calls)
    (line,) = read_jsonl(silver_path(data_v2, EXTRACT_FILE))
    assert (line["stop"], line["ok"], line["cost_usd"], line["studies_promoted"]) == (
        "skipped_collision", False, 0.0, [key, 5]
    )  # fmt: skip
    assert calls == []

    # The promoted paper that had this alloy is no longer promoted, so the candidate is extracted.
    write_promoted(data_v2, [composition_key("Al0.9CoCrFeNi")])
    assert candidate_plan(data_v2)[0]["skip"] is None
    run_candidates(data_v2, calls)
    assert calls == ["PMC301"]


def test_a_promoted_alloy_skip_comes_before_a_cost_skip(data_v2):
    text = "We made Al0.7CoCrFeNi here. " * 5
    for n in range(6):
        (data_v2 / "papers" / "distractors" / f"PMC9{n}.md").write_text(text, encoding="utf-8")
    add_scores(data_v2, {"PMC300": (9, text)})
    write_promoted(data_v2, [composition_key("Al0.7CoCrFeNi")])
    (entry,) = candidate_plan(data_v2)
    assert (entry["skip"], entry["removed_estimate"]) == (SKIPPED_COLLISION_STOP, 6)


def test_candidates_are_refused_without_a_passing_calibration(data_v2, capsys, monkeypatch):
    add_scores(data_v2, {"PMC301": (8, "We made Al0.3CoCrFeNi here. " * 5)})
    built = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: built.append(1) or object())
    monkeypatch.setattr(
        extract,
        "run_extractor",
        lambda *a, **k: ({"ok": False, "stop": "refusal", "n_turns": 1, "n_validations": 0, "cost_usd": 0.5}, None),
    )
    args = ["--data", str(data_v2), "--candidates", "--budget-usd", "5"]

    assert calibration_problem(data_v2) is not None
    with pytest.raises(SystemExit):
        extract.main(args)
    assert "missing" in capsys.readouterr().out

    write_calibration(data_v2, 0.79)
    assert "0.79" in calibration_problem(data_v2)
    with pytest.raises(SystemExit):
        extract.main(args)
    assert built == []

    # A precision over 0.80 is still refused when the calibration did not pass, for example when it is incomplete.
    write_calibration(data_v2, 0.85, passed=False)
    assert calibration_problem(data_v2) is not None
    with pytest.raises(SystemExit):
        extract.main(args)
    assert "refused" in capsys.readouterr().out
    assert built == []

    write_calibration(data_v2, 0.80)
    assert calibration_problem(data_v2) is None
    extract.main(args)
    out = capsys.readouterr().out
    assert "PMC301: refusal after 1 turns, 0 validations, $0.50" in out
    assert "cost: $0.50 this run" in out
    assert built == [1]


def test_dry_run_calls_nothing_and_prints_the_plan(data_v2, capsys, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the client must not be built under --dry-run")

    monkeypatch.setattr(anthropic, "Anthropic", refuse)
    add_scores(
        data_v2, {"PMC300": (10, "We made Al0.5CoCrFeNi here. " * 5), "PMC301": (8, "We made Al0.3CoCrFeNi here. " * 5)}
    )
    args = ["--data", str(data_v2), "--candidates", "--dry-run"]

    extract.main(args)
    out = capsys.readouterr().out
    assert out.index("PMC301") < out.index("PMC300")
    assert "estimated cost: unknown" in out

    append_jsonl(
        silver_path(data_v2, EXTRACT_FILE), {"paper_id": "g1", "kind": "gold", "stop": "submitted", "cost_usd": 0.5}
    )
    append_jsonl(
        silver_path(data_v2, EXTRACT_FILE), {"paper_id": "g2", "kind": "gold", "stop": "submitted", "cost_usd": 1.5}
    )
    extract.main(args)
    assert "estimated cost: $2.00" in capsys.readouterr().out  # mean 1.0 times 2 planned papers
    assert not silver_path(data_v2, "cost_extract_candidate.json").exists()


def test_dry_run_counts_the_skips_and_never_calls_a_skip_line_done(data_v2, capsys):
    costly = "We made Al0.7CoCrFeNi here. " * 5
    for n in range(6):
        (data_v2 / "papers" / "distractors" / f"PMC9{n}.md").write_text(costly, encoding="utf-8")
    on_promoted = "We made Al0.3CoCrFeNi here. " * 5
    add_scores(
        data_v2, {"PMC300": (9, costly), "PMC301": (8, on_promoted), "PMC302": (8, "We made Al0.2CoCrFeNi. " * 5)}
    )
    write_promoted(data_v2, [composition_key("Al0.3CoCrFeNi")])
    append_jsonl(silver_path(data_v2, EXTRACT_FILE),
                 {"paper_id": "PMC300", "kind": "candidate", "ok": False, "stop": SKIPPED_STOP, "cost_usd": 0.0,
                  "removed_estimate": 6})  # fmt: skip

    extract.main(["--data", str(data_v2), "--candidates", "--dry-run"])
    out = capsys.readouterr().out
    assert "PMC300 (total 9, would remove 6): skipped, it would remove 6 distractors" in out
    key = composition_key("Al0.3CoCrFeNi")
    assert f"PMC301 (total 8, would remove 0): skipped, it studies the promoted alloy {key} (5 mentions)" in out
    assert "PMC302 (total 8, would remove 0): planned" in out
    assert "papers skipped: 2 (1 would remove more than 5 distractors, 1 studies a promoted alloy)" in out
    assert "papers to extract: 1" in out


def test_budget_flag_is_required_without_dry_run(data_v2):
    with pytest.raises(SystemExit):
        extract.main(["--data", str(data_v2), "--gold"])


def test_the_calibration_reason_names_the_problem(data_v2):
    # 239 of 300 is 0.7967, which two decimals would write as "0.80 is under 0.80".
    write_calibration(data_v2, 239 / 300)
    assert calibration_problem(data_v2) == "calibration precision 0.797 is under 0.80"
    write_calibration(data_v2, 1.0, passed=False, n_incomplete=17, n_papers=19)
    assert calibration_problem(data_v2) == (
        "calibration incomplete: 17 of 19 gold papers have no finished extraction; run the gold extraction again"
    )
    write_calibration(data_v2, 0.85, passed=False)
    assert calibration_problem(data_v2) == "the calibration did not pass (passed is false in calibration.json)"
