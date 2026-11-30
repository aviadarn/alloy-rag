"""Tests of the automated silver run: the pure decision of the next action, and the pre-registered row commands."""

import pytest

from alloy_rag.silver import autorun
from alloy_rag.silver.autorun import CAPS, TEST2_ROWS, next_action, row_command


def state(**changes):
    """The state right after the gate passed, before any candidate was extracted."""
    base = {
        "gate_passed": True,
        "promoted": 0,
        "candidates_left": 100,
        "extract_spent": 0.0,
        "open_papers": 0,
        "promote_fresh": True,
        "check_rounds": 0,
        "contexts_done": False,
        "frozen": False,
        "runs_done": [],
        "answer_spent": 0.0,
        "scored": False,
        "repeated_api_errors": 0,
        "question_scale": 1.0,
        "runs_incomplete": [],
        "openai_spent": 0.0,
        "openai_cap": 150.0,
    }
    return base | changes


def test_nothing_runs_before_the_gate_passed():
    assert next_action(state(gate_passed=False)) == "stop_gate"


def test_the_first_action_extracts_a_batch():
    assert next_action(state()) == "extract_batch"


def test_new_papers_are_questioned_and_checked_before_promote():
    assert next_action(state(open_papers=3, promote_fresh=False)) == "questions_and_checks"
    assert next_action(state(open_papers=0, promote_fresh=False)) == "promote"


def test_checks_that_keep_failing_stop_after_five_rounds():
    assert next_action(state(open_papers=1, check_rounds=5)) == "stop_checks"


def test_twenty_promoted_papers_go_to_the_contexts():
    assert next_action(state(promoted=20)) == "contexts"


def test_the_extraction_cap_with_twelve_papers_goes_on_and_with_nine_stops():
    spent = CAPS["extract"]
    assert next_action(state(promoted=12, extract_spent=spent)) == "contexts"
    assert next_action(state(promoted=9, extract_spent=spent)) == "stop_too_few"


def test_no_candidates_left_with_fifteen_papers_goes_on():
    assert next_action(state(promoted=15, candidates_left=0)) == "contexts"


def test_the_pre_registration_is_frozen_before_any_answer_run():
    assert next_action(state(promoted=20, contexts_done=True)) == "freeze"


def test_the_five_rows_run_in_the_pre_registered_order_then_score_then_done():
    done: list[str] = []
    for row in TEST2_ROWS:
        assert next_action(state(promoted=20, contexts_done=True, frozen=True, runs_done=done)) == f"test2_run:{row}"
        done = [*done, row]
    assert next_action(state(promoted=20, contexts_done=True, frozen=True, runs_done=done)) == "score"
    assert next_action(state(promoted=20, contexts_done=True, frozen=True, runs_done=done, scored=True)) == "done"


def test_answer_spend_at_the_cap_stops_before_the_next_run():
    s = state(
        promoted=20, contexts_done=True, frozen=True, runs_done=list(TEST2_ROWS[:2]), answer_spent=CAPS["answers"]
    )
    assert next_action(s) == "stop_budget"


def test_the_rows_are_the_pre_registered_five():
    assert TEST2_ROWS == (
        "test2-closed-book",
        "test2-hybrid-ctx",
        "test2-hybrid-ctx-aa",
        "test2-v2-best",
        "test2-whole-paper",
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("test2-closed-book", ["--retriever", "none"]),
        ("test2-hybrid-ctx", ["--retriever", "hybrid", "--contexts", "C.jsonl"]),
        ("test2-hybrid-ctx-aa", ["--retriever", "hybrid", "--contexts", "C.jsonl"]),
        ("test2-whole-paper", ["--retriever", "whole_paper"]),
    ],
)
def test_row_commands(row, expected, tmp_path):
    argv = row_command(row, tmp_path, "C.jsonl")
    assert argv[:2] == ["--data", str(tmp_path)]
    assert all(token in argv for token in ["--split", "test2", "--k", "10", "--llm", "--run-id", row])
    for a, b in zip(expected[::2], expected[1::2], strict=True):
        assert argv[argv.index(a) + 1] == b


def test_the_v2_row_uses_the_pre_registered_settings_and_the_file(tmp_path):
    argv = row_command("test2-v2-best", tmp_path, "C.jsonl")
    assert argv[argv.index("--retriever") + 1] == "v2"
    assert argv[argv.index("--v2") + 1] == autorun.V2_BEST
    assert argv[argv.index("--prereg") + 1] == "analysis/PREREGISTRATION-test2.md"
    assert argv[argv.index("--device") + 1] == "mps" and argv[argv.index("--chunking") + 1] == "section"


REPO = autorun.Path(__file__).resolve().parents[2]


def test_the_v2_settings_are_the_pre_registered_ones():
    assert autorun.V2_BEST in (REPO / autorun.PREREG).read_text(encoding="utf-8")


def test_the_state_of_a_fresh_data_folder(data_v2, tmp_path):
    import json

    from alloy_rag.silver.extract import ANSWER_GATE_FILE
    from alloy_rag.silver.ledger import silver_path

    before = autorun.read_state(data_v2, tmp_path / "runs", tmp_path / "results", REPO)
    assert before["gate_passed"] is False and next_action(before) == "stop_gate"

    silver_path(data_v2, ANSWER_GATE_FILE).write_text(json.dumps({"split": "test", "passed": True}), encoding="utf-8")
    after = autorun.read_state(data_v2, tmp_path / "runs", tmp_path / "results", REPO)
    assert after["gate_passed"] is True and after["promoted"] == 0 and after["candidates_left"] == 0
    assert after["open_papers"] == 0 and after["frozen"] is False and after["runs_done"] == []
    # Nothing promoted yet, so promote runs first; with no candidate left and none promoted, the run then stops.
    assert next_action(after) == "promote"
    assert next_action(after | {"promote_fresh": True}) == "stop_too_few"


def test_a_paper_that_fails_twice_with_an_api_error_stops_the_run():
    assert next_action(state(repeated_api_errors=1)) == "stop_extract_errors"


def test_a_row_whose_projected_cost_would_pass_the_cap_does_not_start():
    done = list(TEST2_ROWS[:3])
    ready = state(promoted=20, contexts_done=True, frozen=True, runs_done=done)
    # The v2 row is projected at about $10.50 for 190 questions.
    assert next_action(ready | {"answer_spent": CAPS["answers"] - 11}) == "test2_run:test2-v2-best"
    assert next_action(ready | {"answer_spent": CAPS["answers"] - 10}) == "stop_budget"
    assert next_action(ready | {"answer_spent": CAPS["answers"] - 11, "question_scale": 1.5}) == "stop_budget"


def test_a_run_that_started_and_did_not_finish_stops_the_run():
    ready = state(promoted=20, contexts_done=True, frozen=True, runs_done=["test2-closed-book"])
    assert next_action(ready | {"runs_incomplete": ["test2-hybrid-ctx"]}) == "stop_run_incomplete"


@pytest.mark.parametrize(
    ("committed", "worktree", "frozen"),
    [
        ("hash-a hash-b", "hash-a hash-b", True),
        ("hash-a", "hash-a hash-b", False),  # pasted but not committed
        (None, "hash-a hash-b", False),  # not tracked by git
        ("hash-a hash-b", "hash-a hash-b changed", False),  # committed, then changed
    ],
)
def test_frozen_means_committed_with_every_hash(committed, worktree, frozen):
    assert autorun.is_frozen({"x": "hash-a", "y": "hash-b"}, committed, worktree) is frozen


def test_a_paper_built_with_no_questions_is_not_open(data_v2):
    from alloy_rag.silver.extract import EXTRACT_FILE
    from alloy_rag.silver.ledger import append_jsonl, silver_path

    append_jsonl(
        silver_path(data_v2, EXTRACT_FILE),
        {"paper_id": "PMC500", "kind": "candidate", "ok": True, "stop": "submitted", "cost_usd": 0.3},
    )
    assert autorun.open_papers(data_v2) == 1  # extracted, questions not built yet
    autorun._save(data_v2, built_for=["PMC500"])  # the questions step ran; it made no question for PMC500
    assert autorun.open_papers(data_v2) == 0


def test_a_failed_command_leaves_no_output_file(tmp_path):
    import subprocess

    out = tmp_path / "results" / "test2-compare.txt"
    with pytest.raises(subprocess.CalledProcessError):
        autorun._module("alloy_rag.no_such_module", [], out)
    assert not out.exists()


def test_the_openai_cap_stops_the_candidate_checks():
    assert next_action(state(open_papers=2, openai_spent=150.0)) == "stop_openai_budget"
    assert next_action(state(open_papers=2, openai_spent=149.0)) == "questions_and_checks"
