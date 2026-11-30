"""Tests of silver step 4. The runner is a fake function; subprocess.run is monkeypatched for codex_runner."""

import hashlib
import json
import subprocess
import threading

import pytest

from alloy_rag.silver import check
from alloy_rag.silver.check import (
    ANSWER_SCHEMA,
    CHECK_FILE,
    CheckError,
    build_check_prompt,
    codex_command,
    codex_runner,
    run_checks,
    verdict,
)
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path
from alloy_rag.silver.pool import CANDIDATE_DIR
from alloy_rag.silver.questions import QUESTIONS_FILE

SECRET = 987.654  # a gold value that is in no paper text, so it can only leak from the record
SIBLING = 123.456


def question(qid="q0400", paper="PMC1", gold=400.0, unit="megapascal", answerable=True, qualifier="EXACT", text=None):
    return {
        "qid": qid,
        "paper_id": paper,
        "question": text or f"What is the yield strength of alloy {qid}?",
        "answerable": answerable,
        "gold_value": gold if answerable else None,
        "gold_unit": unit if answerable else None,
        "qualifier": qualifier,
    }


def setup_questions(data_dir, questions, papers=("PMC1",)):
    for paper_id in papers:
        path = silver_path(data_dir, f"{CANDIDATE_DIR}/{paper_id}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Paper {paper_id}\n\nThe yield strength is given in the text.\n", encoding="utf-8")
    for q in questions:
        append_jsonl(silver_path(data_dir, QUESTIONS_FILE), q)


def paper_questions(n_answerable=5, paper="PMC1", start=400, **kw):
    return [question(qid=f"q{start + i:04d}", paper=paper, **kw) for i in range(n_answerable)]


def found(value=400, unit="MPa"):
    return {"value": value, "unit": unit, "not_found": False, "where": "Table 1"}


def test_the_prompt_never_holds_the_gold_value_or_a_sibling(data_v2):
    qs = paper_questions(4) + [question(qid="q0404", gold=SECRET, text="What is the hardness of alloy Z?")]
    qs.append(question(qid="q0405", gold=SIBLING, qualifier="APPROXIMATE", text="What is the density of alloy Y?"))
    setup_questions(data_v2, qs)
    prompts = []
    run_checks(data_v2, lambda prompt, schema: prompts.append(prompt) or found(), workers=1)
    assert len(prompts) == 6
    for prompt in prompts:
        assert "987.654" not in prompt and "123.456" not in prompt
        assert "megapascal" not in prompt and "APPROXIMATE" not in prompt and "EXACT" not in prompt
    # Each prompt holds its own question and none of the others.
    hardness = next(p for p in prompts if "hardness of alloy Z" in p)
    assert "density of alloy Y" not in hardness and "alloy q0400" not in hardness
    assert "not_found" in hardness


def test_the_prompt_holds_the_paper_the_question_and_the_value_rules():
    prompt = build_check_prompt("PAPER BODY", "What is X?")
    assert "PAPER BODY" in prompt and "What is X?" in prompt
    assert all(rule in prompt for rule in check.VALUE_RULES)
    rule = "Answer only from the paper text in this prompt. Do not run commands, and do not read or search any files."
    assert rule in prompt
    # The rules come before the paper, so no rule may point to the paper as "above".
    assert "above" not in prompt.split("PAPER\n=====")[0]
    assert prompt.index(rule) < prompt.index("PAPER BODY")


def test_the_spec_worked_example_fails():
    passed, reason = verdict(question(gold=39.5, unit="micrometer"), {"value": 127, "unit": "μm", "not_found": False})
    assert not passed and "127" in reason
    assert reason == "GPT answered 127 micrometer; gold 39.5 micrometer"


@pytest.mark.parametrize(
    "answer, passed, reason",
    [
        ({"value": 0.4, "unit": "GPa", "not_found": False}, True, "matches the gold value"),
        ({"value": None, "unit": None, "not_found": True}, False, "GPT found no value"),
        ({"value": None, "unit": None, "not_found": False}, False, "GPT found no value"),
        ({"value": 400, "unit": "furlongs", "not_found": False}, False, "GPT's unit cannot be converted"),
    ],
)
def test_answerable_verdicts(answer, passed, reason):
    assert verdict(question(), answer) == (passed, reason)


def test_an_unanswerable_question_passes_only_with_not_found():
    unanswerable = question(answerable=False)
    assert verdict(unanswerable, {"value": None, "unit": None, "not_found": True})[0] is True
    passed, reason = verdict(unanswerable, found())
    assert not passed and reason == "GPT gave a value to an unanswerable question"


def test_an_approximate_gold_value_gets_the_wider_tolerance():
    q = question(gold=100.0, unit="megapascal", qualifier="APPROXIMATE")
    assert verdict(q, found(101.5))[0] is True
    assert verdict(question(gold=100.0, qualifier="EXACT"), found(101.5))[0] is False


def test_a_runner_failure_is_an_error_line_and_is_asked_again(data_v2):
    setup_questions(data_v2, paper_questions(5))
    calls = []

    def flaky(prompt, schema):
        calls.append(prompt)
        if "q0401" in prompt:
            raise CheckError("codex exited with code 1")
        return found()

    first = run_checks(data_v2, flaky, workers=1)
    assert (first["passed"], first["failed"], first["errors"]) == (4, 0, 1)
    bad = next(line for line in read_jsonl(silver_path(data_v2, CHECK_FILE)) if line["qid"] == "q0401")
    assert bad["passed"] is None and "exit" in bad["error"]
    calls.clear()
    second = run_checks(data_v2, lambda prompt, schema: found(), workers=1)
    assert second["asked"] == 1 and second["passed"] == 1
    lines = read_jsonl(silver_path(data_v2, CHECK_FILE))
    assert len(lines) == 6 and lines[-1]["qid"] == "q0401" and lines[-1]["error"] is None


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rewrite_questions(data_dir, change):
    """Write questions.jsonl again, with change(record) applied to every record."""
    path = silver_path(data_dir, QUESTIONS_FILE)
    records = [change(dict(q)) for q in read_jsonl(path)]
    path.write_text("".join(json.dumps(q) + "\n" for q in records), encoding="utf-8")


def test_a_check_line_records_the_hash_of_the_question_text_it_checked(data_v2):
    qs = paper_questions(5)
    setup_questions(data_v2, qs)
    prompts = []
    run_checks(data_v2, lambda prompt, schema: prompts.append(prompt) or found(), workers=1)
    lines = {line["qid"]: line for line in read_jsonl(silver_path(data_v2, CHECK_FILE))}
    for q in qs:
        assert lines[q["qid"]]["question_sha256"] == sha256(q["question"])
        # The hashed text is exactly the question that GPT got: it ends the prompt.
        assert any(prompt.endswith("\n" + q["question"]) for prompt in prompts)


def test_a_reworded_question_is_asked_again(data_v2):
    setup_questions(data_v2, paper_questions(5))
    run_checks(data_v2, lambda prompt, schema: found(), workers=1)

    def reword(q):
        if q["qid"] == "q0402":
            q["question"] = "What tensile yield strength did alloy q0402 reach?"
        return q

    rewrite_questions(data_v2, reword)
    prompts = []
    second = run_checks(data_v2, lambda prompt, schema: prompts.append(prompt) or found(), workers=1)
    assert second["asked"] == 1 and prompts[0].endswith("What tensile yield strength did alloy q0402 reach?")
    assert read_jsonl(silver_path(data_v2, CHECK_FILE))[-1]["question_sha256"] == sha256(
        "What tensile yield strength did alloy q0402 reach?"
    )
    # Nothing changed since, so a third run asks nothing.
    assert run_checks(data_v2, lambda prompt, schema: found(), workers=1)["asked"] == 0


def test_a_changed_gold_value_or_unit_is_asked_again(data_v2):
    setup_questions(data_v2, paper_questions(5))
    run_checks(data_v2, lambda prompt, schema: found(), workers=1)

    def change_gold(q):
        if q["qid"] == "q0401":
            q["gold_value"] = 410.0
        if q["qid"] == "q0403":
            q["gold_unit"] = "gigapascal"
        return q

    rewrite_questions(data_v2, change_gold)
    asked = []
    second = run_checks(data_v2, lambda prompt, schema: asked.append(prompt) or found(), workers=1)
    assert second["asked"] == 2
    assert sorted(line["qid"] for line in read_jsonl(silver_path(data_v2, CHECK_FILE))[-2:]) == ["q0401", "q0403"]


def test_an_old_check_line_without_a_hash_is_asked_again(data_v2):
    qs = paper_questions(5)
    setup_questions(data_v2, qs)
    for q in qs:
        old = {"qid": q["qid"], "paper_id": q["paper_id"], "answerable": True, "gold_value": q["gold_value"],
               "gold_unit": q["gold_unit"], "passed": True, "error": None}  # fmt: skip
        append_jsonl(silver_path(data_v2, CHECK_FILE), old)
    assert run_checks(data_v2, lambda prompt, schema: found(), workers=1)["asked"] == 5


def test_an_answer_that_does_not_fit_the_schema_is_an_error_line(data_v2):
    setup_questions(data_v2, paper_questions(5))
    result = run_checks(data_v2, lambda prompt, schema: {"value": "400", "unit": "MPa"}, workers=1)
    assert result["errors"] == 5 and result["failed"] == 0
    assert all(line["passed"] is None and line["error"] for line in read_jsonl(silver_path(data_v2, CHECK_FILE)))


def test_five_workers_write_every_question_once(data_v2):
    # Five papers, so five workers can each take one paper at the same time.
    papers = [f"PMC{i}" for i in range(1, 6)]
    qs = [q for i, paper in enumerate(papers) for q in paper_questions(5, paper=paper, start=400 + 10 * i)]
    setup_questions(data_v2, qs, papers=papers)
    seen = set()
    barrier = threading.Barrier(5, timeout=10)

    def runner(prompt, schema):
        if len(seen) < 5:
            seen.add(threading.get_ident())
            barrier.wait()  # proves that five calls are in flight at the same time
        return found()

    result = run_checks(data_v2, runner, workers=5)
    lines = read_jsonl(silver_path(data_v2, CHECK_FILE))
    assert sorted(line["qid"] for line in lines) == sorted(q["qid"] for q in qs)
    assert result["passed"] == 25 and len(seen) == 5
    assert set(lines[0]) == {
        "qid", "paper_id", "question_sha256", "answerable", "gold_value", "gold_unit", "qualifier",
        "value", "unit", "not_found", "where", "passed", "reason", "seconds", "usage", "error",
    }  # fmt: skip


def test_limit_asks_at_most_n_questions(data_v2):
    setup_questions(data_v2, paper_questions(8))
    assert run_checks(data_v2, lambda prompt, schema: found(), workers=1, limit=3)["asked"] == 3


def test_only_eligible_papers_are_checked(data_v2):
    # PMC2 has only 4 answerable questions, so it is not eligible and is never asked.
    setup_questions(data_v2, paper_questions(5) + paper_questions(4, paper="PMC2", start=500), papers=("PMC1", "PMC2"))
    prompts = []
    run_checks(data_v2, lambda prompt, schema: prompts.append(prompt) or found(), workers=1)
    assert len(prompts) == 5 and all("Paper PMC1" in p for p in prompts)


def test_the_codex_command_is_blind_read_only_and_ephemeral(tmp_path):
    cmd = codex_command(tmp_path, tmp_path / "s.json", tmp_path / "o.json")
    assert cmd[:4] == ["codex", "exec", "-m", "gpt-6.2-astra"]
    assert ["-s", "read-only"] == cmd[cmd.index("-s") : cmd.index("-s") + 2]
    assert "--ephemeral" in cmd and "--output-schema" in cmd and cmd[-1] == "-"
    assert 'model_reasoning_effort="max"' in cmd


def fake_codex(monkeypatch, behaviour):
    """Replace subprocess.run. behaviour(command, kwargs) may write the -o file and returns the exit code."""
    seen = {}

    def run(command, **kwargs):
        seen["command"], seen["kwargs"] = command, kwargs
        code = behaviour(command, kwargs)
        return subprocess.CompletedProcess(command, code, stdout="", stderr="boom")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def write_output(command, text):
    from pathlib import Path

    Path(command[command.index("-o") + 1]).write_text(text, encoding="utf-8")


def test_codex_runner_reads_the_output_file(monkeypatch):
    def behaviour(command, kwargs):
        write_output(command, json.dumps(found()))
        return 0

    seen = fake_codex(monkeypatch, behaviour)
    assert codex_runner("the prompt", ANSWER_SCHEMA) == found()
    assert seen["kwargs"]["input"] == "the prompt" and seen["kwargs"]["timeout"] == check.TIMEOUT_S
    work = seen["command"][seen["command"].index("-C") + 1]
    from pathlib import Path

    assert not Path(work).exists()  # the temporary folder is removed afterwards


def test_codex_runner_raises_on_every_failure(monkeypatch):
    fake_codex(monkeypatch, lambda command, kwargs: 1)
    with pytest.raises(CheckError, match="code 1"):
        codex_runner("p", ANSWER_SCHEMA)

    fake_codex(monkeypatch, lambda command, kwargs: 0)
    with pytest.raises(CheckError, match="no output file"):
        codex_runner("p", ANSWER_SCHEMA)

    def not_json(command, kwargs):
        write_output(command, "not json")
        return 0

    fake_codex(monkeypatch, not_json)
    with pytest.raises(CheckError, match="not JSON"):
        codex_runner("p", ANSWER_SCHEMA)

    def wrong_shape(command, kwargs):
        write_output(command, json.dumps({"value": 1}))
        return 0

    fake_codex(monkeypatch, wrong_shape)
    with pytest.raises(CheckError, match="keys"):
        codex_runner("p", ANSWER_SCHEMA)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(CheckError, match="timed out"):
        codex_runner("p", ANSWER_SCHEMA, timeout_s=5)


def test_main_prints_counts_by_paper(data_v2, monkeypatch, capsys):
    setup_questions(data_v2, paper_questions(5))
    monkeypatch.setattr(check, "codex_runner", lambda prompt, schema, reasoning=None: found())
    check.main(["--data", str(data_v2), "--workers", "2"])
    out = capsys.readouterr().out
    assert "PMC1: 5 passed, 0 failed, 0 errors" in out and "total: 5 passed" in out


def test_any_runner_exception_is_an_error_line(data_v2):
    setup_questions(data_v2, paper_questions(5))

    def broken(prompt, schema):
        raise RuntimeError("boom")

    result = run_checks(data_v2, broken, workers=1)
    assert result["errors"] == 5 and result["failed"] == 0
    assert all("RuntimeError" in line["error"] for line in read_jsonl(silver_path(data_v2, CHECK_FILE)))


def test_a_bug_in_verdict_raises_and_is_not_written_as_an_error_line(data_v2):
    broken = [{k: v for k, v in q.items() if k != "gold_unit"} for q in paper_questions(5)]
    setup_questions(data_v2, broken)
    with pytest.raises(KeyError):
        run_checks(data_v2, lambda prompt, schema: found(), workers=1)
    assert read_jsonl(silver_path(data_v2, CHECK_FILE)) == []


def test_queued_questions_never_start_when_the_main_thread_fails(data_v2, monkeypatch):
    setup_questions(data_v2, paper_questions(10))
    calls = []

    def runner(prompt, schema):
        calls.append(prompt)
        return found()

    def failing_append(path, record):
        raise OSError("disk full")

    monkeypatch.setattr(check, "append_jsonl", failing_append)
    with pytest.raises(OSError):
        run_checks(data_v2, runner, workers=1)
    assert len(calls) < 10


def test_run_checks_with_explicit_questions_file_and_texts_reads_nothing_of_test2(data_v2, tmp_path):
    qs = paper_questions(5, paper="GOLD1")
    texts = []
    out = tmp_path / "gate" / "check.jsonl"

    def text_of(paper_id):
        texts.append(paper_id)
        return "GOLD PAPER TEXT"

    prompts = []
    result = run_checks(
        data_v2,
        lambda prompt, schema: prompts.append(prompt) or found(),
        workers=1,
        questions=qs,
        check_path=out,
        text_of=text_of,
    )

    assert result["passed"] == 5 and texts == ["GOLD1"]
    assert all("GOLD PAPER TEXT" in p for p in prompts)
    assert len(read_jsonl(out)) == 5 and not silver_path(data_v2, CHECK_FILE).exists()


def test_only_asks_the_named_questions_but_eligibility_counts_them_all(data_v2):
    # Five answerable questions make the paper eligible; asking only two of them must still ask those two.
    qs = paper_questions(5)
    setup_questions(data_v2, qs)
    result = run_checks(data_v2, lambda prompt, schema: found(), workers=1, only={"q0400", "q0401"})
    assert result["asked"] == 2
    assert {line["qid"] for line in read_jsonl(silver_path(data_v2, CHECK_FILE))} == {"q0400", "q0401"}


USAGE_EVENTS = "\n".join(
    [
        json.dumps({"type": "thread.started"}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 21000, "cached_input_tokens": 18000,
                                                        "output_tokens": 9000}}),
    ]
)  # fmt: skip


def test_the_codex_command_prints_its_events_as_json(tmp_path):
    assert "--json" in codex_command(tmp_path, tmp_path / "s.json", tmp_path / "o.json")


def test_codex_runner_returns_the_token_usage_of_the_call(monkeypatch):
    def run(command, **kwargs):
        write_output(command, json.dumps(found()))
        return subprocess.CompletedProcess(command, 0, stdout=USAGE_EVENTS, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    answer = codex_runner("the prompt", ANSWER_SCHEMA)
    assert answer["_usage"] == {"input_tokens": 21000, "cached_input_tokens": 18000, "output_tokens": 9000}


def test_a_check_line_records_the_usage_and_the_run_adds_it_up(data_v2):
    setup_questions(data_v2, paper_questions(5))
    usage = {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10}
    result = run_checks(data_v2, lambda prompt, schema: found() | {"_usage": usage}, workers=1)
    lines = read_jsonl(silver_path(data_v2, CHECK_FILE))
    assert all(line["usage"] == usage and line["passed"] for line in lines)
    assert result["usage"] == {"input_tokens": 500, "cached_input_tokens": 0, "output_tokens": 50}


def test_the_questions_of_one_paper_are_asked_one_after_another(data_v2):
    # Two papers and two workers: the papers run at the same time, the questions of one paper never do, so each
    # call can reuse the cached paper text of the call before it.
    import time

    qs = paper_questions(5, paper="PMC1") + paper_questions(5, paper="PMC2", start=500)
    setup_questions(data_v2, qs, papers=("PMC1", "PMC2"))
    lock = threading.Lock()
    running: dict[str, int] = {}
    overlap = {"same": 0, "other": 0}

    def runner(prompt, schema):
        paper = "PMC1" if "Paper PMC1" in prompt else "PMC2"
        with lock:
            running[paper] = running.get(paper, 0) + 1
            if running[paper] > 1:
                overlap["same"] += 1
            if all(running.get(p, 0) for p in ("PMC1", "PMC2")):
                overlap["other"] += 1
        time.sleep(0.02)
        with lock:
            running[paper] -= 1
        return found()

    result = run_checks(data_v2, runner, workers=2)
    assert result["passed"] == 10 and overlap["same"] == 0 and overlap["other"] > 0


def test_a_run_stops_when_its_budget_check_says_so(data_v2):
    setup_questions(data_v2, paper_questions(10))
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 0, "output_tokens": 0}
    result = run_checks(
        data_v2,
        lambda prompt, schema: found() | {"_usage": dict(usage)},
        workers=1,
        should_stop=lambda running: check.openai_cost(running["usage"]) >= 16.0,
    )
    # $8 a call: the second call reaches $16, so no third question starts.
    assert result["asked"] == 10 and result["passed"] == 2 and result["stopped"] == "budget"
    assert len(read_jsonl(silver_path(data_v2, CHECK_FILE))) == 2


def test_the_openai_cost_of_a_usage():
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 500_000, "output_tokens": 100_000}
    # 0.5 M fresh input at $8, 0.5 M cached at $0.40 and 0.1 M output at $40 per million.
    assert check.openai_cost(usage) == pytest.approx(4.0 + 0.2 + 4.0)
    assert check.openai_cost({}) == 0.0
