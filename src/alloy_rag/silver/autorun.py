"""The automated silver run after the answer gate: candidates, checks, promote, contexts, the test2 runs, the scores.

Aviad asked for this to run without a person (2026-11-30); his approval of the design is the go for the paid steps
up to CAPS. The run is a loop: read the state from the files, decide the next action (next_action, a pure function),
do it with the existing commands, and read the state again. So a stopped run picks up where it was.

The order and the stops (design, "The automated run after the gate"):
- nothing runs before silver/answer_gate.json says the test gate passed;
- candidates are extracted in batches of BATCH in the extract plan's order; after each batch their questions are
  built and worded, then checked (text, blind, judge), then promote decides the papers;
- this repeats until TARGET papers are promoted; when the extraction cap is reached or no candidate is left before
  that, the run goes on with at least MIN_PROMOTED papers and stops with fewer (Aviad's decision, 2026-11-30);
- checks that still have Codex errors after MAX_CHECK_ROUNDS rounds stop the run;
- then contexts for the new corpus, then a pause ("freeze") until the controller fills in and commits the Frozen
  data section of analysis/PREREGISTRATION-test2.md, then the five pre-registered rows, then the scores;
- an answer run does not start once the answer runs have spent CAPS["answers"].
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from alloy_rag.silver import check, collision, extract, gate, judge, kept, questions
from alloy_rag.silver.ledger import latest_by, read_jsonl, silver_path, spent_usd, write_json
from alloy_rag.silver.pool import candidate_text

CAPS = {"extract": 20.0, "wording": 5.0, "answers": 35.0}  # plus about $1 of contexts, which has no budget flag
BATCH = 15
TARGET = 20
MIN_PROMOTED = 10
MAX_CHECK_ROUNDS = 5
PREREG = "analysis/PREREGISTRATION-test2.md"
V2_BEST = "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1"
TEST2_ROWS = ("test2-closed-book", "test2-hybrid-ctx", "test2-hybrid-ctx-aa", "test2-v2-best", "test2-whole-paper")
STATE_FILE = "autorun.json"
STOPS = ("stop_gate", "stop_too_few", "stop_checks", "stop_extract_errors", "stop_openai_budget", "stop_budget",
         "stop_run_incomplete", "freeze", "done")  # fmt: skip
# What each row cost on the 190 headline questions of the LitXBench test split, rounded up by about 10 %. A row may
# start only when the money already spent plus its projection, scaled by the number of test2 headline questions,
# stays within CAPS["answers"]. Worked example: with $24 spent and 190 questions, the v2 row ($10.50) may start; with
# $25 it may not, because $35.50 would pass the $35 cap.
PROJECTED_USD = {"test2-closed-book": 1.0, "test2-hybrid-ctx": 7.5, "test2-hybrid-ctx-aa": 7.5, "test2-v2-best": 10.5,
                 "test2-whole-paper": 2.5}  # fmt: skip
LITXBENCH_TEST_HEADLINE = 190
SCORED_FILE = "paired-test2-hybrid-ctx-vs-test2-v2-best.txt"  # the last score file; it exists only when all ran


def next_action(state: dict) -> str:
    """The next action from the state. Worked examples: with the gate not passed, "stop_gate"; with 12 papers
    promoted and the extraction cap spent, "contexts"; with 9, "stop_too_few"; with every row run, "score"."""
    if not state["gate_passed"]:
        return "stop_gate"
    if not state["contexts_done"]:
        if state["repeated_api_errors"] > 0:
            return "stop_extract_errors"
        if state["open_papers"] > 0:
            if state["openai_spent"] >= state["openai_cap"]:
                return "stop_openai_budget"
            return "stop_checks" if state["check_rounds"] >= MAX_CHECK_ROUNDS else "questions_and_checks"
        if not state["promote_fresh"]:
            return "promote"
        if state["promoted"] >= TARGET:
            return "contexts"
        if state["candidates_left"] > 0 and state["extract_spent"] < CAPS["extract"]:
            return "extract_batch"
        return "contexts" if state["promoted"] >= MIN_PROMOTED else "stop_too_few"
    if not state["frozen"]:
        return "freeze"
    if state["runs_incomplete"]:
        return "stop_run_incomplete"
    for row in TEST2_ROWS:
        if row not in state["runs_done"]:
            projected = PROJECTED_USD[row] * state["question_scale"]
            return "stop_budget" if state["answer_spent"] + projected > CAPS["answers"] else f"test2_run:{row}"
    return "done" if state["scored"] else "score"


def row_command(row: str, data_dir: Path, contexts: str) -> list[str]:
    """The run_slice arguments of one pre-registered test2 row (analysis/PREREGISTRATION-test2.md, "The rows")."""
    common = ["--data", str(data_dir), "--split", "test2", "--k", "10", "--llm", "--run-id", row]
    by_row = {
        "test2-closed-book": ["--retriever", "none"],
        "test2-hybrid-ctx": ["--retriever", "hybrid", "--contexts", contexts],
        "test2-hybrid-ctx-aa": ["--retriever", "hybrid", "--contexts", contexts],
        "test2-v2-best": ["--retriever", "v2", "--v2", V2_BEST, "--contexts", contexts, "--chunking", "section",
                          "--device", "mps", "--prereg", PREREG],
        "test2-whole-paper": ["--retriever", "whole_paper"],
    }  # fmt: skip
    return common + by_row[row]


# --- Reading the state from the files ---


def _saved(data_dir: Path) -> dict:
    path = silver_path(data_dir, STATE_FILE)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"promote_fresh": False, "check_rounds": 0, "contexts": None, "built_for": []} | saved


def _save(data_dir: Path, **changes) -> None:
    write_json(silver_path(data_dir, STATE_FILE), _saved(data_dir) | changes)


def _candidate_combined(data_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    records = read_jsonl(silver_path(data_dir, questions.QUESTIONS_FILE))
    by_qid = {q["qid"]: q for q in records}
    combined = kept.combined_checks(
        by_qid,
        read_jsonl(silver_path(data_dir, check.CHECK_FILE)),
        read_jsonl(silver_path(data_dir, judge.JUDGE_FILE)),
        lambda paper_id: candidate_text(data_dir, paper_id),
    )
    return records, combined


def _ok_candidates(data_dir: Path) -> set[str]:
    lines = [line for line in read_jsonl(silver_path(data_dir, extract.EXTRACT_FILE)) if line["kind"] == "candidate"]
    return {paper_id for paper_id, line in latest_by(lines).items() if line["ok"]}


def open_papers(data_dir: Path) -> int:
    """Candidates with an ok extraction that still need the questions step or a check.

    A paper is open when the questions step has not run since it was extracted (it is not in built_for and has no
    question yet), or when one of its eligible questions is unworded ("template") or still pending on a check. A
    paper whose rows made no question at all is built once the questions step has run, so it never stays open.
    """
    records, combined = _candidate_combined(data_dir)
    built = {q["paper_id"] for q in records} | set(_saved(data_dir)["built_for"])
    eligible = questions.eligible_papers(records)
    pending = {
        q["paper_id"]
        for q in records
        if q["paper_id"] in eligible and (combined[q["qid"]]["error"] or q.get("wording") == "template")
    }
    return len((_ok_candidates(data_dir) - built) | pending)


def candidates_left(data_dir: Path) -> int:
    """Planned candidates (not skipped) with no line yet, or whose last line was an API error."""
    lines = [line for line in read_jsonl(silver_path(data_dir, extract.EXTRACT_FILE)) if line["kind"] == "candidate"]
    latest = latest_by(lines)
    plan = extract.candidate_plan(data_dir)
    return sum(
        1
        for entry in plan
        if entry["skip"] is None
        and (entry["paper_id"] not in latest or latest[entry["paper_id"]]["stop"] == "api_error")
    )


def repeated_api_errors(data_dir: Path) -> int:
    """Candidates with two or more api_error lines: a step that failed twice stops the run (design)."""
    lines = [line for line in read_jsonl(silver_path(data_dir, extract.EXTRACT_FILE)) if line["kind"] == "candidate"]
    counts: dict[str, int] = {}
    for line in lines:
        if line.get("stop") == "api_error":
            counts[line["paper_id"]] = counts.get(line["paper_id"], 0) + 1
    return sum(1 for n in counts.values() if n >= 2)


def is_frozen(hashes: dict[str, str], committed: str | None, worktree: str) -> bool:
    """True when the committed pre-registration names every corpus hash and the file has no uncommitted change.

    Worked example: hashes pasted into the file but not committed are not frozen; neither is a committed file that
    was changed afterwards, nor a file that git does not track (committed is None).
    """
    return (
        bool(hashes)
        and committed is not None
        and committed == worktree
        and all(digest in committed for digest in hashes.values())
    )


def _committed_text(repo: Path, name: str) -> str | None:
    """The file as it is in HEAD, or None when git does not track it."""
    done = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{name}"], capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else None


def _question_scale(data_dir: Path) -> float:
    """The test2 headline questions (not figure-only) over the 190 of LitXBench test; 1.0 before any exists."""
    path = data_dir / "questions.jsonl"
    test2 = (
        [q for q in read_jsonl(path) if q.get("split") == "test2" and not q.get("figure_only")] if path.exists() else []
    )
    return len(test2) / LITXBENCH_TEST_HEADLINE if test2 else 1.0


def corpus_hashes(data_dir: Path) -> dict[str, str]:
    """The sha256 of the files the Frozen data section of the test2 pre-registration must name."""
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("data-v2/questions.jsonl", data_dir / "questions.jsonl"),
            ("data/silver/test2_questions.jsonl", data_dir / "test2_questions.jsonl"),
        )
        if path.exists()
    }


def read_state(data_dir: Path, runs_dir: Path, results_dir: Path, repo: Path, openai_cap: float = 0.0) -> dict:
    saved = _saved(data_dir)
    promoted_path = silver_path(data_dir, collision.PROMOTED_FILE)
    promoted = json.loads(promoted_path.read_text(encoding="utf-8"))["promoted"] if promoted_path.exists() else []
    lines = [line for line in read_jsonl(silver_path(data_dir, extract.EXTRACT_FILE)) if line["kind"] == "candidate"]
    hashes = corpus_hashes(data_dir)
    runs_done = [row for row in TEST2_ROWS if (runs_dir / row / "cost.json").exists()]
    runs_incomplete = [row for row in TEST2_ROWS if (runs_dir / row).exists() and row not in runs_done]
    answer_spent = sum(
        json.loads((runs_dir / row / "cost.json").read_text(encoding="utf-8")).get("est_usd", 0.0) for row in runs_done
    )
    return {
        "gate_passed": extract.answer_gate_problem(data_dir) is None,
        "promoted": len(promoted),
        "candidates_left": candidates_left(data_dir),
        "extract_spent": spent_usd(lines),
        "open_papers": open_papers(data_dir),
        "promote_fresh": saved["promote_fresh"],
        "check_rounds": saved["check_rounds"],
        "contexts_done": saved["contexts"] is not None,
        "frozen": is_frozen(hashes, _committed_text(repo, PREREG), (repo / PREREG).read_text(encoding="utf-8")),
        "runs_done": runs_done,
        "answer_spent": answer_spent,
        "scored": (results_dir / SCORED_FILE).exists(),
        "repeated_api_errors": repeated_api_errors(data_dir),
        "question_scale": _question_scale(data_dir),
        "runs_incomplete": runs_incomplete,
        "openai_spent": gate.openai_spent_total(data_dir),
        "openai_cap": openai_cap,
    }


# --- Doing the actions ---


def _module(name: str, args: list[str], out: Path | None = None) -> None:
    """Run one project module as `python -m`, so each step is the same command a person would type."""
    command = [sys.executable, "-m", name, *args]
    print("+ " + " ".join(command), flush=True)
    if out is None:
        subprocess.run(command, check=True)
        return
    # The output goes to a temporary file that replaces out only when the command succeeded, so a failed score
    # step never leaves a file that looks finished.
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".part")
    try:
        with temporary.open("w", encoding="utf-8") as f:
            subprocess.run(command, check=True, stdout=f)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(out)


def _run_candidate_checks(data_dir: Path, reasoning: str, workers: int, openai_cap: float) -> None:
    """The blind check, then the judge check, of the candidate questions that still need them."""

    def pending_on(which: str) -> set[str]:
        records, combined = _candidate_combined(data_dir)
        worded = {q["qid"] for q in records if q.get("wording") != "template"}
        return {qid for qid, line in combined.items() if line["error"] == f"pending: {which} check" and qid in worded}

    stop = gate.openai_budget_stop(data_dir, openai_cap)
    check.run_checks(
        data_dir,
        lambda p, s: check.codex_runner(p, s, reasoning=reasoning),
        workers,
        only=pending_on("blind"),
        should_stop=stop,
    )
    judge.run_judge(data_dir, judge.codex_judge_runner(reasoning), workers, only=pending_on("judge"), should_stop=stop)


def act(action: str, data_dir: Path, base_dir: Path, runs_dir: Path, results_dir: Path, args) -> None:
    data = str(data_dir)
    if action == "extract_batch":
        _module("alloy_rag.silver.extract", ["--data", data, "--candidates", "--budget-usd", str(CAPS["extract"]),
                                             "--max-new", str(BATCH)])  # fmt: skip
        _save(data_dir, promote_fresh=False, check_rounds=0)
    elif action == "questions_and_checks":
        _module("alloy_rag.silver.questions", ["--data", data, "--llm", "--budget-usd", str(CAPS["wording"])])
        _save(data_dir, built_for=sorted(_ok_candidates(data_dir)))
        _run_candidate_checks(data_dir, args.reasoning, args.workers, args.openai_budget_usd)
        _save(data_dir, promote_fresh=False, check_rounds=_saved(data_dir)["check_rounds"] + 1)
    elif action == "promote":
        _module("alloy_rag.silver.promote", ["--data", data, "--base", str(base_dir), "--target", str(TARGET)])
        _save(data_dir, promote_fresh=True)
    elif action == "contexts":
        before = set((data_dir / "cache" / "contexts").glob("*.jsonl"))
        _module("alloy_rag.contextualize", ["--data", data])
        new = sorted(set((data_dir / "cache" / "contexts").glob("*.jsonl")) - before)
        if len(new) != 1:
            raise RuntimeError(f"expected one new contexts file, found {len(new)}")
        _save(data_dir, contexts=str(new[0]))
    elif action.startswith("test2_run:"):
        row = action.removeprefix("test2_run:")
        _module("alloy_rag.run_slice", row_command(row, data_dir, _saved(data_dir)["contexts"]) + ["--runs-dir",
                str(runs_dir)])  # fmt: skip
    elif action == "score":
        for row in TEST2_ROWS:
            _module("alloy_rag.score", ["--run", str(runs_dir / row), "--data", data], results_dir / f"{row}-score.txt")
        _module("alloy_rag.score", ["--compare", *(str(runs_dir / row) for row in TEST2_ROWS), "--ci"],
                results_dir / "test2-compare.txt")  # fmt: skip
        _module("alloy_rag.score", ["--paired", str(runs_dir / "test2-hybrid-ctx"), str(runs_dir / "test2-v2-best"),
                                    "--aa", str(runs_dir / "test2-hybrid-ctx"), str(runs_dir / "test2-hybrid-ctx-aa"),
                                    "--loo", "--data", data],
                results_dir / "paired-test2-hybrid-ctx-vs-test2-v2-best.txt")  # fmt: skip
    else:
        raise ValueError(f"not an action: {action}")


def run(data_dir: Path, base_dir: Path, runs_dir: Path, results_dir: Path, repo: Path, args,
        do: Callable[..., None] = act, max_steps: int = 200) -> str:  # fmt: skip
    """Loop: read the state, print it and the next action, and do it, until a stop. Returns the final action."""
    for _ in range(max_steps):
        state = read_state(data_dir, runs_dir, results_dir, repo, args.openai_budget_usd)
        action = next_action(state)
        print(f"autorun: {action} (promoted {state['promoted']}, extraction ${state['extract_spent']:.2f}, "
              f"answers ${state['answer_spent']:.2f})", flush=True)  # fmt: skip
        if action in STOPS:
            if action == "freeze":
                print("autorun: fill in the Frozen data section of the test2 pre-registration, commit it, run again:")
                for name, digest in corpus_hashes(data_dir).items():
                    print(f"  {name}: {digest}")
            return action
        do(action, data_dir, base_dir, runs_dir, results_dir, args)
    raise RuntimeError(f"autorun did not stop within {max_steps} steps")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The automated silver run after the answer gate.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--base", type=Path, required=True, help="the untouched data/ folder")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=check.WORKERS)
    parser.add_argument("--reasoning", default=check.CODEX_REASONING)
    parser.add_argument("--openai-budget-usd", type=float, required=True,
                        help="stop once the recorded OpenAI cost of all silver Codex calls reaches this")  # fmt: skip
    args = parser.parse_args(argv)
    final = run(args.data, args.base, args.runs_dir, args.results, Path.cwd(), args)
    print(f"autorun: stopped at {final}")


if __name__ == "__main__":
    main()
