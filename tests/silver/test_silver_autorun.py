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
