"""The test of family_names on the answers: 10 chunks, with and without the switch. The smoke run and the run cost money.

    uv run python -m alloy_rag.family_names_answers smoke
    uv run python -m alloy_rag.family_names_answers run --prereg analysis/PLAN-family-names-answers.md
    uv run python -m alloy_rag.family_names_answers report

The plan and its rules are in analysis/PLAN-family-names-answers.md. The search is the one of family_names_test, and the prompt, the answer
model and the scorer are those of the published rows. Three steps, each saved, so a run that stops can go on:
1. rows.json: both searches on every question, at no cost. It is not searched again.
2. answers.jsonl: one line for each list of chunks that a question is asked with. A list that both searches give is asked once. The family
   questions come first and the second try last, so a budget stop first cuts the part without a vote.
3. report.md and test.json: the rules of the plan. A part with a missing answer is not compared.

The questions and the papers are local only, and the run refuses to start with any others than the frozen ones.
"""

import argparse
import json
from pathlib import Path

import anthropic

from alloy_rag import family_names_test as search_test
from alloy_rag.chunking import Chunk, corpus_hash, load_corpus
from alloy_rag.corpus_scale_answers import BudgetClient
from alloy_rag.corpus_scale_test import blocked, compare_rows
from alloy_rag.family_names_dev import DEPTHS
from alloy_rag.family_names_test import MAX_NET_LOSS, MIN_GAIN, search_group
from alloy_rag.retry_not_found import changed_files, comparison_line, gave_value, merge, percent, spent
from alloy_rag.run_slice import _append_line, _read_lines, add_contexts, cost_summary, load_questions, question_line
from alloy_rag.scoring import score_answer
from alloy_rag.sweep_metrics import rate

HERE = Path("runs/family-answers")
OUT, SMOKE = HERE / "result", HERE / "smoke"
NEW_PAPERS = HERE / "new"
REMOVED = HERE / "removed.json"
CONTEXTS = Path("data-big/contexts-family.jsonl")
PRACTICE = Path("data-big/questions.jsonl")
GROUPS = {
    "known": search_test.GROUPS["family"],
    "new": HERE / "questions-new.jsonl",
    "no answer": HERE / "questions-no-answer.jsonl",
    "plain": search_test.GROUPS["plain"],
    "common": search_test.GROUPS["common"],
}
FAMILY, OTHERS = ("known", "new"), ("plain", "common")
SEARCHES = ("plain", "switch")
BUDGET_USD = 30.0
# The files that the plan froze before the run. Those of the search test did not change.
FROZEN = {
    path: search_test.FROZEN[path]
    for path in (GROUPS["known"], GROUPS["plain"], GROUPS["common"], Path("src/alloy_rag/family_names.py"))
} | {
    GROUPS["new"]: "a79a874853f2ece5fe1c0b7dfdfc8084d15b5fe8f52c1f1fd383d366d4343f11",
    GROUPS["no answer"]: "b6a8451e596bb062d45a1b5c339a57798d25adb9ff6ab135ed96a44f435aa655",
    REMOVED: "4d1ea02765c7a2c55d802ed7edd2ee12d5788762d4706b276836f71f9af53a36",
    CONTEXTS: "e2745f520dbd2fe26ba0ac0380ddea96d737083cfa6cf5517ed417c012d50237",
}
FROZEN_CORPUS = "88cd496ead796f0e"
# Harm: the share of the values only the switch brings that must be right, and how many bad answers more are allowed.
MIN_RIGHT_SHARE = 0.8
MAX_MORE_MADE_UP = 2
MAX_MORE_WRONG = 3

Call = tuple[str, tuple[str, ...]]  # a question and the chunks it is asked with


def call_of(row: dict) -> Call:
    return row["qid"], tuple(row["passed"])


def first_calls(rows: dict[str, list[dict]]) -> list[Call]:
    """Every question with the 10 chunks of each search. A question of another paper only when the chunks differ."""
    calls = []
    for pair in zip(*(rows[f"{name}@10"] for name in SEARCHES), strict=True):
        plain, switch = map(call_of, pair)
        if pair[0]["group"] not in OTHERS or set(plain[1]) != set(switch[1]):
            calls += [plain, switch]
    return list(dict.fromkeys(calls))


def second_calls(rows: dict[str, list[dict]], answers: dict[Call, dict]) -> list[Call]:
    """The family questions answered with "not found", with the 20 chunks of the same search."""
    calls = []
    for found in zip(*(rows[f"{name}@{k}"] for name in SEARCHES for k in DEPTHS), strict=True):
        for ten, twenty in (found[:2], found[2:]):
            if ten["group"] in FAMILY and answers[call_of(ten)]["not_found"] is True:
                calls.append(call_of(twenty))
    return list(dict.fromkeys(calls))


def read_answers(path: Path) -> dict[Call, dict]:
    return {(line["qid"], tuple(line["retrieved_chunk_ids"])): line for line in _read_lines(path)}


def ask(client, calls: list[Call], questions: dict[str, dict], by_id: dict[str, Chunk], path: Path) -> dict[Call, dict]:
    """Ask every call without a saved answer, and save each answer at once. Returns all saved answers."""
    answers = read_answers(path)
    for qid, ids in calls:
        if (qid, ids) not in answers:
            line = question_line(questions[qid], [(by_id[chunk_id], 0.0) for chunk_id in ids], client, "low")
            del line["retrieved_scores"]  # the fused scores are not kept, only the order
            _append_line(line, path)
            answers[qid, ids] = line
    return answers


def scored(found: list[dict], lines: list[dict], questions: dict[str, dict], by_id: dict[str, Chunk]) -> list[dict]:
    """The search rows with the scores of their answers. "gave": the answer is a value. "wrong": it is one and not the
    right one. For a question without an answer every value is wrong."""
    rows = []
    for row, line in zip(found, lines, strict=True):
        score = score_answer(questions[row["qid"]], line, by_id, row["gold_chunk_ids"])
        gave = gave_value(score)
        rows.append(row | score | {"gave": gave, "wrong": gave and not score["correct"]})
    return rows


def rules(plain: list[dict], switch: list[dict]) -> dict:
    """The rules of the plan, from the scored answers without and with the switch, in the same order."""
    paper_of = {row["qid"]: row["paper_id"] for row in plain}
    family = [[row for row in rows if row["group"] in FAMILY] for rows in (plain, switch)]
    gain = compare_rows(*family, "correct", paper_of)
    brought = [after for before, after in zip(plain, switch, strict=True) if after["gave"] and not before["gave"]]
    right = sum(row["correct"] for row in brought)

    def more(field: str, groups: tuple[str, ...]) -> int:
        before, after = (sum(row[field] for row in rows if row["group"] in groups) for rows in (plain, switch))
        return after - before

    harm = {
        "right values": right >= MIN_RIGHT_SHARE * len(brought),
        "made-up values": more("wrong", ("no answer",)) <= MAX_MORE_MADE_UP,
        "wrong values": more("wrong", tuple(GROUPS)) <= MAX_MORE_WRONG,
        "other papers": -more("correct", OTHERS) <= MAX_NET_LOSS,
    }
    return {
        "gain": gain,
        "brought": {"values": len(brought), "right": right},
        "more": {
            "made-up values": more("wrong", ("no answer",)),
            "wrong values": more("wrong", tuple(GROUPS)),
            "right answers on other papers": more("correct", OTHERS),
        },
        "harm": harm,
        "harm_passes": all(harm.values()),
        "outcome": outcome(gain["clear"], gain["diff"], all(harm.values())),
    }


def outcome(clear: bool, diff: float, harm_passes: bool) -> str:
    """The sentence of the plan for each case."""
    if clear and diff < 0:
        return "The answers get worse on papers with a family name. The switch stays off."
    if clear and diff > MIN_GAIN:
        if harm_passes:
            return (
                "The answers get better on papers with a family name. Turning the switch on is suggested for 10 chunks."
            )
        return "There are more right answers, but harm is not ruled out. The switch stays off."
    if harm_passes:
        return "The search result stands, better answers are not shown. The switch stays off."
    return "Better answers are not shown, and harm is not ruled out. The switch stays off."


def second_try(rows, answers, questions, by_id) -> dict[str, list[dict]]:
    """The family questions with a second try after "not found", for each search. The tokens are those of both tries."""
    result = {}
    for name in SEARCHES:
        ten, twenty = ([row for row in rows[f"{name}@{k}"] if row["group"] in FAMILY] for k in DEPTHS)
        second = [answers[call_of(row)] for row in twenty if call_of(row) in answers]
        lines = merge([answers[call_of(row)] for row in ten], second)
        found = [b if line["tries"] == 2 else a for a, b, line in zip(ten, twenty, lines, strict=True)]
        result[name] = [row | {"line": line} for row, line in zip(scored(found, lines, questions, by_id), lines)]
    return result


def table(header: tuple[str, ...], rows: list[list]) -> list[str]:
    lines = [header, ("---",) * len(header), *rows]
    return ["", *("| " + " | ".join(map(str, cells)) + " |" for cells in lines)]


def counts_row(name: str, rows: list[dict], lines: list[dict]) -> list:
    """One line of the table of rows. A rate is over the questions with an answer, a count over all of the group."""
    answerable = [row for row in rows if row["answerable"]]
    cells = [percent(rate(answerable, field)) if answerable else "-" for field in ("correct", "hit_ctx", "value_ctx")]
    failed = sum(row["error"] or row["refusal"] for row in rows)
    counts = [sum(row[field] for row in rows) for field in ("wrong", "abstained")]
    return [name, len(rows), *cells, *counts, failed, f"${cost_summary(lines)['est_usd']:.2f}"]


ROW_HEADER = ("row", "n", "accuracy", "hit@ctx", "value@ctx", "wrong values", "not found", "failed", "cost")
PAIR_HEADER = ("comparison", "n", "without", "with", "diff [95 % CI]", "won/lost", "one paper left out", "verdict")


def pair_lines(pairs: list[tuple[str, list[dict], list[dict], str]], paper_of: dict[str, str]) -> list[str]:
    """One comparison a line. A group of one paper has no interval and is left out."""
    big = [pair for pair in pairs if len({row["paper_id"] for row in pair[1] if row[pair[3]] is not None}) > 1]
    return table(PAIR_HEADER, []) + [comparison_line(name, a, b, field, paper_of) for name, a, b, field in big]


def report(rows, answers, questions, by_id) -> tuple[str, dict | None]:
    """The text of the report, and all numbers once every answer is there."""
    calls = first_calls(rows)
    if missing := [call for call in calls if call not in answers]:
        return (
            f"The first tries are incomplete: {len(calls) - len(missing)} of {len(calls)}. Nothing is compared.",
            None,
        )
    asked = {qid for qid, _ in calls}
    found = {name: [row for row in rows[f"{name}@10"] if row["qid"] in asked] for name in SEARCHES}
    lines = {name: [answers[call_of(row)] for row in found[name]] for name in SEARCHES}
    first = {name: scored(found[name], lines[name], questions, by_id) for name in SEARCHES}
    paper_of = {row["qid"]: row["paper_id"] for row in rows["plain@10"]}
    result = rules(first["plain"], first["switch"])

    def part(name: str, groups: tuple[str, ...], act: bool | None = None) -> list[dict]:
        return [row for row in first[name] if row["group"] in groups and act in (None, row["can_act"])]

    text = ["# Answers with and without the switch", "", f"Calls for the first tries: {len(calls)}."]
    cells = []
    for title, groups in (("family", FAMILY), ("no answer", ("no answer",)), ("other papers", OTHERS)):
        for name in SEARCHES:
            paid = [line for row, line in zip(first[name], lines[name], strict=True) if row["group"] in groups]
            cells.append(counts_row(f"{title}, {name}", part(name, groups), paid))
    pairs = [("GAIN: accuracy, family", *(part(name, FAMILY) for name in SEARCHES), "correct")]
    for title, groups, act, field in (
        ("accuracy, known papers", ("known",), None, "correct"),
        ("accuracy, new papers", ("new",), None, "correct"),
        ("accuracy, family, can act", FAMILY, True, "correct"),
        ("accuracy, family, cannot act", FAMILY, False, "correct"),
        ("accuracy, other papers", OTHERS, None, "correct"),
        ("wrong values, all questions", tuple(GROUPS), None, "wrong"),
        ("hit@ctx, family", FAMILY, None, "hit_ctx"),
        ("hit@ctx, new papers", ("new",), None, "hit_ctx"),
        ("value@ctx, family", FAMILY, None, "value_ctx"),
        ("value@ctx, new papers", ("new",), None, "value_ctx"),
    ):
        pairs.append((title, *(part(name, groups, act) for name in SEARCHES), field))
    brought, more = result["brought"], result["more"]
    numbers = [f"{brought['right']} of {brought['values']} right", *(f"{n:+d}" for n in more.values())]
    harm = [
        [name, number, "passes" if ok else "FAILS"]
        for (name, ok), number in zip(result["harm"].items(), numbers, strict=True)
    ]
    again = second_calls(rows, answers)
    done = [call for call in again if call in answers]
    complete = len(done) == len(again)
    if complete:
        tries = second_try(rows, answers, questions, by_id)
        for name in SEARCHES:
            cells.append(counts_row(f"family, {name}, second try", tries[name], [row["line"] for row in tries[name]]))
        pairs.append(("accuracy, family, second try", tries["plain"], tries["switch"], "correct"))
        result["second try"] = compare_rows(tries["plain"], tries["switch"], "correct", paper_of)
    paid = cost_summary([answers[call] for call in [*calls, *done]])["est_usd"]
    text += table(ROW_HEADER, cells)
    text += [
        "",
        f"All answers cost ${paid:.2f}. The rows add up to more, because an answer that both use is paid once.",
    ]
    text += pair_lines(pairs, paper_of)
    text += table(("harm: values only the switch brings, and the change with it", "number", "rule"), harm)
    text += ["", result["outcome"]]
    if not complete:
        text += ["", f"The second try is incomplete: {len(done)} of {len(again)}. It is not compared."]
    return "\n".join(text), result if complete else None


def check_contexts(chunks: list[Chunk], papers: set[str]) -> None:
    """add_contexts lets 1 % of the chunks pass without a context. Here that could be every chunk of the new papers."""
    if bare := [chunk.chunk_id for chunk in chunks if chunk.paper_id in papers and not chunk.context]:
        raise SystemExit(f"{len(bare)} chunks of the test papers have no context, such as {bare[0]}; stopped")


def load_chunks() -> list[Chunk]:
    """The corpus of the plan with its contexts: the large corpus, the new papers, and no paper on an asked alloy."""
    removed = set(json.loads(REMOVED.read_text(encoding="utf-8")))
    everything = load_corpus(search_test.DATA) + load_corpus(NEW_PAPERS)
    chunks = [chunk for chunk in everything if chunk.paper_id not in removed]
    if corpus_hash(chunks) != FROZEN_CORPUS:
        raise SystemExit(f"not the corpus of the plan: {corpus_hash(chunks)}; stopped")
    return add_contexts(chunks, CONTEXTS)[0]


def smoke_groups(practice: list[dict]) -> dict[str, list[dict]]:
    """A few practice questions of different papers in place of every group, so that all of the code runs."""
    usable = [q for q in practice if not q["figure_only"]]
    first = {q["paper_id"]: q for q in reversed(usable) if q["answerable"]}  # the first question of each paper
    picked = [q for q in usable if first.get(q["paper_id"]) is q]
    no_answer = [q for q in usable if not q["answerable"]]
    return {"known": picked[:2], "new": picked[2:3], "no answer": no_answer[:2], "plain": picked[3:5]}


def run(groups: dict[str, list[dict]], chunks: list[Chunk], out: Path, client, device: str) -> str:
    """Search once, ask what is not asked yet, and write the report."""
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "rows.json").exists():
        rows = search_group(chunks, groups, device)
        (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    questions = {q["qid"]: q for group in groups.values() for q in group}
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    calls = first_calls(rows)
    print(f"{len(calls)} calls for the first tries", flush=True)
    answers = ask(client, calls, questions, by_id, out / "answers.jsonl")
    calls = second_calls(rows, answers)
    print(f"{len(calls)} calls for the second tries", flush=True)
    ask(client, calls, questions, by_id, out / "answers.jsonl")
    return write_report(groups, chunks, out)


def write_report(groups: dict[str, list[dict]], chunks: list[Chunk], out: Path) -> str:
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    questions = {q["qid"]: q for group in groups.values() for q in group}
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    text, result = report(rows, read_answers(out / "answers.jsonl"), questions, by_id)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    if result:  # this file also says that the one run of the plan is over
        (out / "test.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["smoke", "run", "report"])
    parser.add_argument("--prereg", type=Path, default=None)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args(argv)
    if args.step == "run":
        if args.prereg is None:
            parser.error("run needs --prereg")
        if problem := blocked(args.prereg, OUT):
            raise SystemExit(f"run refused: {problem}")
    if changed := changed_files(FROZEN):
        raise SystemExit(f"not the files of the plan: {', '.join(changed)}; stopped")
    chunks = load_chunks()
    if args.step == "smoke":
        groups, out = smoke_groups(load_questions(PRACTICE, "dev", None)), SMOKE
    else:
        groups, out = {name: load_questions(path, "test", None) for name, path in GROUPS.items()}, OUT
    check_contexts(chunks, {q["paper_id"] for group in groups.values() for q in group})
    if args.step == "report":
        print(write_report(groups, chunks, out))
        return
    before = spent(HERE, CONTEXTS, search_test.CONTEXTS, HERE / "no-wording.jsonl")
    client = BudgetClient(anthropic.Anthropic(), BUDGET_USD, before)
    print(run(groups, chunks, out, client, args.device))
    print(f"spent on this test so far: ${client.spent:.2f} of ${BUDGET_USD:.2f}")


if __name__ == "__main__":
    main()
