"""The harm test of --family-names together with --retry-k 20. The run costs money.

    uv run python -m alloy_rag.second_try_harm run --prereg analysis/PLAN-second-try-harm.md
    uv run python -m alloy_rag.second_try_harm report

The plan and its rules are in analysis/PLAN-second-try-harm.md. The first tries are the saved ones of family_names_answers, with the
switch and 10 chunks. There only the family questions were asked again after "not found". This test asks the others again, with the
20 chunks that were saved then: the questions without an answer first, then those of other papers. Nothing is searched again.

The questions, the papers and the saved answers are local only, and the run refuses to start with any others than the frozen ones.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import anthropic

from alloy_rag import family_names_answers as first_test
from alloy_rag.chunking import Chunk
from alloy_rag.corpus_scale_answers import BudgetClient
from alloy_rag.corpus_scale_test import blocked
from alloy_rag.family_names_answers import MIN_RIGHT_SHARE, OTHERS, Call, ask, call_of, read_answers, scored, table
from alloy_rag.retry_not_found import changed_files
from alloy_rag.run_slice import _read_lines, cost_summary, load_questions

OUT = Path("runs/pair-harm/result")
ROWS, FIRST_ANSWERS = first_test.OUT / "rows.json", first_test.OUT / "answers.jsonl"
BUDGET_USD = 6.0
FROZEN = first_test.FROZEN | {
    ROWS: "7466412d89a968c877aba255b1bb7b2a5f28c272ca639a100299d7d8b159f067",
    FIRST_ANSWERS: "a821ee5367fe8d8559064d2e075119cfc453a27f20114829cc8c21ea8c3e79b8",
}
TRAPS = ("no answer",)
# The caps of the answer test. There they were a change against the row without the switch. Here every question was
# answered "not found" before, so the count is the change.
MAX_MADE_UP, MAX_WRONG = first_test.MAX_MORE_MADE_UP, first_test.MAX_MORE_WRONG


def asked_again(rows: dict[str, list[dict]], first: dict[Call, dict]) -> list[dict]:
    """The 20-chunk rows of the questions that are asked: no family question, and "not found" with 10 chunks."""
    pairs = zip(rows["switch@10"], rows["switch@20"], strict=True)
    unsure = [
        twenty
        for ten, twenty in pairs
        if ten["group"] in TRAPS + OTHERS and first.get(call_of(ten), {}).get("not_found") is True
    ]
    return sorted(unsure, key=lambda row: row["group"] not in TRAPS)  # a budget stop first cuts the other papers


def judge(again: list[dict], answers: dict[Call, dict], questions: dict[str, dict], by_id: dict[str, Chunk]) -> dict:
    """The rules of the plan. A failed call counts as a bad value, because nobody knows what it would have said."""
    rows = scored(again, [answers[call_of(row)] for row in again], questions, by_id)
    bad = [row for row in rows if row["wrong"] or row["error"]]
    made_up = sum(row["group"] in TRAPS for row in bad)
    values = [row for row in rows if row["group"] in OTHERS and row["gave"]]
    right = sum(row["correct"] for row in values)
    checks = {
        "made-up values": made_up <= MAX_MADE_UP,
        "wrong values": len(bad) <= MAX_WRONG,
        "right values": right >= MIN_RIGHT_SHARE * len(values),
    }
    passes = all(checks.values())
    return {
        "bad": {"made-up values": made_up, "wrong values": len(bad)},
        "others": {"values": len(values), "right": right},
        "rules": checks,
        "passes": passes,
        "outcome": outcome(passes),
        "rows": rows,
    }


def outcome(passes: bool) -> str:
    if passes:
        return (
            "Harm from the second try was not found at this size. Both options together can be suggested for papers "
            "with a family name, with the limits of the plan."
        )
    return (
        "Harm from the second try is not ruled out. Both options together are not suggested. "
        "--retry-k without --family-names is untested on such questions."
    )


def report(again, answers, questions, by_id) -> tuple[str, dict | None]:
    """The text of the report, and all numbers once every answer is there."""
    done = [row for row in again if call_of(row) in answers]
    if len(done) < len(again):
        return f"The run is incomplete: {len(done)} of {len(again)} answers. Nothing is judged.", None
    result = judge(again, answers, questions, by_id)
    rows = result["rows"]
    papers = Counter(row["paper_id"] for row in rows if row["group"] in OTHERS)
    parts = [("no answer", [row for row in rows if row["group"] in TRAPS])]
    parts += [("other papers", [row for row in rows if row["group"] in OTHERS])]
    parts += [(f"- {paper}", [row for row in rows if row["paper_id"] == paper]) for paper, _ in papers.most_common()]
    cells = []
    for name, part in parts:
        counts = [sum(bool(row[field]) for row in part) for field in ("hit_ctx", "gave", "correct", "wrong")]
        if name == "no answer":
            counts[0] = counts[2] = "-"
        counts += [sum(row[field] for row in part) for field in ("abstained", "refusal", "error")]
        usd = cost_summary([answers[call_of(row)] for row in part])["est_usd"]
        cells.append([name, len(part), *counts, f"${usd:.2f}"])
    header = ("part", "asked again", "passage passed", "values", "right", "wrong", "not found", "refused", "failed")
    text = ["# The second try where it can do harm", "", *table((*header, "cost"), cells)[1:]]
    numbers = [f"{n} (at most {cap})" for n, cap in zip(result["bad"].values(), (MAX_MADE_UP, MAX_WRONG), strict=True)]
    numbers.append(f"{result['others']['right']} of {result['others']['values']} (at least {MIN_RIGHT_SHARE:.0%})")
    checks = zip(result["rules"].items(), numbers, strict=True)
    text += table(
        ("rule", "number", "verdict"), [[n, number, "passes" if ok else "FAILS"] for (n, ok), number in checks]
    )
    given = [row for row in rows if row["gave"]]
    lines = [(row, answers[call_of(row)], questions[row["qid"]]) for row in given]
    values = [[r["qid"], r["paper_id"], a["value"], a["unit"], q["gold_value"], r["correct"]] for r, a, q in lines]
    text += table(("question", "paper", "value", "unit", "right value", "right"), values)
    return "\n".join([*text, "", result["outcome"]]), result


def paid_so_far(out: Path) -> float:
    return cost_summary(_read_lines(out / "answers.jsonl"))["est_usd"]


def run(again: list[dict], questions: dict[str, dict], by_id: dict[str, Chunk], out: Path, client) -> str:
    """Ask what is not asked yet, and write the report."""
    out.mkdir(parents=True, exist_ok=True)
    ask(client, [call_of(row) for row in again], questions, by_id, out / "answers.jsonl")
    return write_report(again, questions, by_id, out)


def write_report(again: list[dict], questions: dict[str, dict], by_id: dict[str, Chunk], out: Path) -> str:
    text, result = report(again, read_answers(out / "answers.jsonl"), questions, by_id)
    if result:  # test.json also says that the one run of the plan is over
        (out / "report.md").write_text(text + "\n", encoding="utf-8")
        (out / "test.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--prereg", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.step == "run":
        if args.prereg is None:
            parser.error("run needs --prereg")
        if problem := blocked(args.prereg, OUT):
            raise SystemExit(f"run refused: {problem}")
    if changed := changed_files(FROZEN):
        raise SystemExit(f"not the files of the plan: {', '.join(changed)}; stopped")
    by_id = {chunk.chunk_id: chunk for chunk in first_test.load_chunks()}
    questions = {q["qid"]: q for path in first_test.GROUPS.values() for q in load_questions(path, "test", None)}
    again = asked_again(json.loads(ROWS.read_text(encoding="utf-8")), read_answers(FIRST_ANSWERS))
    if args.step == "report":
        print(write_report(again, questions, by_id, OUT))
        return
    print(f"{len(again)} questions are asked again", flush=True)
    client = BudgetClient(anthropic.Anthropic(), BUDGET_USD, paid_so_far(OUT))
    print(run(again, questions, by_id, OUT, client))
    print(f"spent on this test: ${client.spent:.2f} of ${BUDGET_USD:.2f}")


if __name__ == "__main__":
    main()
