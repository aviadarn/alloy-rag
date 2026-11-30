"""Step 3 of the silver pipeline: the test2 questions of the candidate papers, with stable qids.

Questions are built one paper at a time. The question builder looks at the rows of the papers it is given, and its
output (which rows are ambiguous, which unanswerable questions are drawn) can change when other papers are added.
So the questions of one paper come from that paper's rows alone. Worked example: round one extracts PMC1 and PMC2.
Round two adds PMC3. Because PMC1 and PMC2 are built alone, adding PMC3 changes none of their questions.

The qids come from a registry, silver/qids.jsonl, one line per question: {"paper_id", "question", "qid"}. The key
of a question is its paper id and its template question, the plain text the template writes before any model words
it. A key that is in the registry keeps its qid for ever. A new key gets the next free number and a new line.
Worked example: the LitXBench questions end at q0321, so the first silver question is q0322. Say round one gave PMC1
the numbers q0322 to q0330 and PMC2 q0331 to q0345. Round two starts at q0346, so PMC3 gets q0346 and up, and
no question of PMC1 or PMC2 moves, even if a later extraction of PMC1 would list its questions in another order.

Wording uses wording.py. The model words only the papers that have at least MIN_ANSWERABLE answerable questions,
because a paper with fewer is too small to say anything about. It goes one paper at a time and stops before the
next paper once the recorded wording cost has reached the budget. A reply that was received is paid for once:
wording.py saves it in silver/wording_progress.jsonl, and a rerun reuses it (ruling R10).

No paper text is written to any file here. The questions name alloys and conditions, the way the template does.
"""

import argparse
import csv
import json
from pathlib import Path

import anthropic

from alloy_rag.questions import (
    build_question_records,
    condition_text,
    count_summary,
    process_text,
    write_questions_jsonl,
)
from alloy_rag.silver.extract import ANNOTATION_DIR, EXTRACT_FILE
from alloy_rag.silver.ledger import append_jsonl, cost_line, latest_by, read_jsonl, silver_path, write_json
from alloy_rag.silver.pool import candidate_text
from alloy_rag.silver.schema import silver_rows
from alloy_rag.wording import cost_summary, reuse_saved_wordings, word_questions

SPLIT = "test2"
LABELS = "silver"
MIN_ANSWERABLE = 5
QUESTIONS_FILE = "questions.jsonl"
QIDS_FILE = "qids.jsonl"
WORDING_FILE = "wording_progress.jsonl"
BUILD_DROPPED_FILE = "questions_build_dropped.csv"
COST_FILE = "cost_questions.json"
DROPPED_COLUMNS = ["row_id", "reason", "paper_id", "material_id", "property", "value_raw", "conditions", "process_text"]


def paper_questions(paper_id: str, annotation: dict, paper_text: str, seed: int) -> tuple[list[dict], list[dict]]:
    """Build the questions of one paper. Returns (records, dropped), with the qids still empty.

    The records have the template wording, split "test2" and labels "silver". Each dropped row is a dict with the
    columns of questions.write_dropped_csv, and its row_id counts within this paper (the first row is 0).
    Unlike the LitXBench build, a paper that cannot make all its unanswerable questions just gets fewer of them.
    """
    rows = silver_rows(paper_id, annotation)
    records, dropped = build_question_records(
        rows, seed, paper_text=lambda _paper_id: paper_text, strict_unanswerable=False, with_row_ids=True
    )
    for record in records:
        record["split"] = SPLIT
        record["labels"] = LABELS
    dropped_rows = []
    for item in dropped:
        row = rows[item["row_id"]]
        dropped_rows.append(
            {
                "row_id": item["row_id"],
                "reason": item["reason"],
                "paper_id": row.paper_id,
                "material_id": row.material_id,
                "property": row.property,
                "value_raw": row.value_raw,
                "conditions": condition_text(row),
                "process_text": process_text(row),
            }
        )
    return records, dropped_rows


def _qid_number(qid: str) -> int:
    """The number of a qid: "q0321" is 321."""
    return int(qid.removeprefix("q"))


def next_qid_number(data_dir: Path) -> int:
    """One more than the highest qid in the registry and in the non-test2 questions of the base questions.jsonl.

    The test2 lines of the base file are left out on purpose: they may come from an older build, and the registry
    is the one place that owns the silver numbers. With the base ending at q0321 and no registry, this is 322.
    """
    numbers = [_qid_number(line["qid"]) for line in read_jsonl(silver_path(data_dir, QIDS_FILE))]
    numbers += [_qid_number(q["qid"]) for q in read_jsonl(data_dir / "questions.jsonl") if q["split"] != SPLIT]
    return max(numbers, default=0) + 1


def assign_qids(records: list[dict], registry: Path, next_number: int, prefix: str = "q") -> None:
    """Give every record its qid from the registry, in place. The key is (paper_id, template question).

    A known key keeps its qid. A new key gets the next number, in the order of the records, and a registry line is
    appended at once. Two records with the same key would share a qid, so that is an error. The prefix starts each
    new qid: the test2 questions use "q", and the answer gate's own gold-paper questions use "g", as in "g0001".
    """
    known = {(line["paper_id"], line["question"]): line["qid"] for line in read_jsonl(registry)}
    seen = set()
    for record in records:
        key = (record["paper_id"], record["question"])
        if key in seen:
            raise ValueError(f"two questions of {record['paper_id']} have the same text: {record['question']}")
        seen.add(key)
        if key not in known:
            known[key] = f"{prefix}{next_number:04d}"
            next_number += 1
            append_jsonl(registry, {"paper_id": key[0], "question": key[1], "qid": known[key]})
        record["qid"] = known[key]


def eligible_papers(records: list[dict]) -> set[str]:
    """The papers with at least MIN_ANSWERABLE answerable questions."""
    counts: dict[str, int] = {}
    for record in records:
        counts[record["paper_id"]] = counts.get(record["paper_id"], 0) + record["answerable"]
    return {paper_id for paper_id, n in counts.items() if n >= MIN_ANSWERABLE}


def _papers_in_extraction_order(data_dir: Path) -> list[str]:
    """The candidates whose latest extract line is ok, in the order of their first candidate line."""
    lines = [line for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE)) if line["kind"] == "candidate"]
    latest = latest_by(lines)
    order = list(dict.fromkeys(line["paper_id"] for line in lines))
    return [paper_id for paper_id in order if latest[paper_id]["ok"]]


def build_all(data_dir: Path, seed: int) -> tuple[list[dict], list[dict]]:
    """Build every candidate paper's questions one paper at a time. Returns (records sorted by qid, dropped rows)."""
    registry = silver_path(data_dir, QIDS_FILE)
    records, dropped = [], []
    for paper_id in _papers_in_extraction_order(data_dir):
        annotation = json.loads(silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json").read_text(encoding="utf-8"))
        paper_records, paper_dropped = paper_questions(paper_id, annotation, candidate_text(data_dir, paper_id), seed)
        # The next free number is read again for each paper, because the previous paper added lines to the registry.
        assign_qids(paper_records, registry, next_qid_number(data_dir))
        records += paper_records
        dropped += paper_dropped
    return sorted(records, key=lambda r: r["qid"]), dropped


def build_silver_questions(data_dir: Path, seed: int) -> list[dict]:
    """Every candidate with an ok extraction, built in extraction order, one paper at a time, sorted by qid."""
    return build_all(data_dir, seed)[0]


def _saved_cost(progress: Path) -> dict:
    """The cost of every wording saved in the progress file, earlier runs included. One line counts once per qid."""
    return cost_summary([line["usage"] for line in latest_by(read_jsonl(progress), "qid").values()])


def word_silver_questions(
    client,
    records: list[dict],
    data_dir: Path,
    budget_usd: float,
    limit: int | None = None,
    progress: Path | None = None,
) -> dict:
    """Word the questions of the eligible papers with the model, one paper at a time, under a budget.

    Before each paper, the run stops when the recorded wording cost (every saved usage, earlier runs included)
    has reached budget_usd. Worked example: with a budget of $2.00 and $1.90 recorded, one more paper is worded,
    and it may take the total to $2.60, as the check runs only between papers. limit is the most papers worded in
    this run. A paper that is not worded in this run still takes its saved wordings, so none is lost.

    Returns {"stopped": "" | "budget" | "limit", "papers_worded", "papers_eligible", "this_run_usd",
    "total_usd", "cost"}, where cost is the cost_summary of all saved usages.
    progress is the file that saves the wordings and their cost; None means the test2 file, silver/WORDING_FILE.
    The answer gate passes its own file, so its wordings and its budget never mix with the test2 ones.
    """
    progress = progress or silver_path(data_dir, WORDING_FILE)
    progress.parent.mkdir(parents=True, exist_ok=True)
    eligible = eligible_papers(records)
    by_paper: dict[str, list[dict]] = {}
    for record in records:
        if record["paper_id"] in eligible:
            by_paper.setdefault(record["paper_id"], []).append(record)
    before = _saved_cost(progress)["est_usd"]
    stopped, worded = "", 0
    for paper_records in by_paper.values():
        if limit is not None and worded >= limit:
            stopped = "limit"
        elif _saved_cost(progress)["est_usd"] >= budget_usd:
            stopped = "budget"
        if stopped:
            reuse_saved_wordings([r for rest in list(by_paper.values())[worded:] for r in rest], progress)
            break
        word_questions(client, paper_records, progress)
        worded += 1
    cost = _saved_cost(progress)
    return {
        "stopped": stopped,
        "papers_worded": worded,
        "papers_eligible": len(by_paper),
        "this_run_usd": round(cost["est_usd"] - before, 4),
        "total_usd": cost["est_usd"],
        "cost": cost,
    }


def _write_dropped(dropped: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DROPPED_COLUMNS)
        writer.writeheader()
        writer.writerows(dropped)


def _paper_counts(records: list[dict]) -> list[str]:
    """One line per paper: its answerable and unanswerable questions, and whether the model words it."""
    eligible = eligible_papers(records)
    lines = [f"  {'paper':<14}{'answerable':>11}{'unanswerable':>13}  eligible"]
    for paper_id in dict.fromkeys(r["paper_id"] for r in records):
        own = [r for r in records if r["paper_id"] == paper_id]
        n_answerable = sum(r["answerable"] for r in own)
        lines.append(
            f"  {paper_id:<14}{n_answerable:>11}{len(own) - n_answerable:>13}  {'yes' if paper_id in eligible else 'no'}"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Silver step 3: build the test2 questions of the candidate papers.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--seed", type=int, default=0, help="seed for the unanswerable questions")
    parser.add_argument("--llm", action="store_true", help="word the questions with the model (costs money)")
    parser.add_argument("--budget-usd", type=float, default=None, help="with --llm, the wording budget in US dollars")
    parser.add_argument("--limit", type=int, default=None, help="with --llm, word at most N papers in this run")
    args = parser.parse_args(argv)
    if args.llm and args.budget_usd is None:
        parser.error("--llm needs --budget-usd")
    if (args.budget_usd is not None or args.limit is not None) and not args.llm:
        parser.error("--budget-usd and --limit only apply with --llm")

    records, dropped = build_all(args.data, args.seed)
    progress = silver_path(args.data, WORDING_FILE)
    this_run = 0.0
    if args.llm:
        # The only place a real client is built. Tests call word_silver_questions with a fake one.
        result = word_silver_questions(anthropic.Anthropic(), records, args.data, args.budget_usd, args.limit)
        this_run, total = result["this_run_usd"], result["total_usd"]
        print(
            f"wording: {result['papers_worded']} of {result['papers_eligible']} eligible papers this run"
            + (f", stopped by the {result['stopped']}" if result["stopped"] else "")
        )
    else:
        _, reused, left = reuse_saved_wordings(records, progress)
        total = _saved_cost(progress)["est_usd"]
        print(f"saved wordings: {reused} reused, {left} left as template")

    silver_path(args.data, QUESTIONS_FILE).parent.mkdir(parents=True, exist_ok=True)
    write_questions_jsonl(records, silver_path(args.data, QUESTIONS_FILE))
    _write_dropped(dropped, silver_path(args.data, BUILD_DROPPED_FILE))
    counts = count_summary(records, dropped, splits=(SPLIT,))
    write_json(
        silver_path(args.data, COST_FILE), {"cost": _saved_cost(progress), "this_run_usd": this_run, "counts": counts}
    )
    print("\n".join(_paper_counts(records)))
    print(f"total: {counts[SPLIT]['answerable']} answerable, {counts[SPLIT]['unanswerable']} unanswerable")
    if args.llm:
        print(cost_line(this_run, total, args.budget_usd))
    else:
        print(f"recorded wording cost: ${total:.2f}")


if __name__ == "__main__":
    main()
