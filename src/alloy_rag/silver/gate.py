"""The silver answer gate: do the questions that survive the three checks have the experts' answers?

The calibration gate asked the extractor to write the LitXBench experts' whole labelling style, and it stopped the
pipeline twice (0.37, then 0.69 against a bar of 0.80). A second human team, the MPEA dataset, matches the same
experts on only 0.70 of the values (RESULTS.md section 9), so that bar asked for more than human agreement. This gate
asks what a test question needs instead: is its answer right as worded?

It runs the same question process as the candidates, on the gold papers, whose v2 extraction is already paid for:
the silver questions are built from the v2 annotation, worded by the model, and checked by the text check, the blind
check and the judge check (kept.py). Every kept question is then compared with the expert rows of its paper
(compare_question). The 6 dev gold papers come first, as tuning; the 13 test gold papers decide, once:
kept-answer accuracy = agree / comparable, with unclear cases counted as disagree (Aviad's decision, 2026-11-30),
must be at least MIN_ACCURACY with at least MIN_COMPARABLE comparable questions, no question pending, and every test
paper extracted. Then silver/answer_gate.json says passed, and extract opens the candidates.

The gate's questions live under silver/gate/ with their own qids ("g0001" and up), registry, wordings and check
files, so nothing of it ever mixes with test2 or reaches a corpus. No paper text is written to any file here.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import anthropic

from alloy_rag.bootstrap import wilson_interval
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.data.ground_truth import GroundTruthRow, build_ground_truth
from alloy_rag.questions import select_rows, write_questions_jsonl
from alloy_rag.silver.calibrate import (
    _kelvin,
    _same_duration,
    _same_process,
    _same_statistic,
    _same_test_temperature,
    _same_value,
    process_signature,
)
from alloy_rag.silver.check import CODEX_REASONING, WORKERS, Runner, codex_runner, openai_spent, run_checks
from alloy_rag.silver.extract import ANNOTATION_DIR, ANSWER_GATE_FILE, EXTRACT_FILE
from alloy_rag.silver.judge import codex_judge_runner, run_judge
from alloy_rag.silver.kept import combined_checks
from alloy_rag.silver.ledger import cost_line, latest_by, read_jsonl, silver_path, write_json
from alloy_rag.silver.promote import paper_verdict
from alloy_rag.silver.questions import assign_qids, eligible_papers, paper_questions, word_silver_questions
from alloy_rag.silver.schema import silver_rows
from alloy_rag.splits import GOLD_DEV_PAPER_IDS
from alloy_rag.wording import reuse_saved_wordings

GATE_DIR = "gate"
# Every file whose lines record a billed Codex call: the test2 checks and the gate's checks. The OpenAI budget of a
# run counts all of them, so one cap covers the gate and the candidates together.
OPENAI_FILES = ("check.jsonl", "judge.jsonl", "gate/check.jsonl", "gate/judge.jsonl")
SPLITS = ("dev", "test")
QIDS_FILE = "qids.jsonl"
WORDING_FILE = "wording_progress.jsonl"
CHECK_FILE = "check.jsonl"
JUDGE_FILE = "judge.jsonl"
MIN_ACCURACY = 0.95  # MPEA and the experts agree on 108 of 114 values (0.947) where both labelled one alloy+property
MIN_COMPARABLE = 60
# 19.5 °C to 27.5 °C is room temperature on every side, because papers write 20 °C or 25 °C where the experts often
# leave the test temperature empty, and the project writes room temperature as 23 °C.
ROOM_K = (292.65, 300.65)
AGREE, DISAGREE, UNCLEAR, NOT_COMPARABLE = "agree", "disagree", "unclear", "not_comparable"


# --- Files and papers ---


def gate_path(data_dir: Path, name: str) -> Path:
    return silver_path(data_dir, f"{GATE_DIR}/{name}")


def questions_path(data_dir: Path, split: str) -> Path:
    return gate_path(data_dir, f"questions_{split}.jsonl")


def split_papers(split: str) -> list[str]:
    """The gold papers of a split, in gold order: "dev" is the 6 dev papers, "test" the other 13."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    dev = set(GOLD_DEV_PAPER_IDS)
    return [paper_id for paper_id in gold_paper_ids() if (paper_id in dev) == (split == "dev")]


def gold_text(data_dir: Path, paper_id: str) -> str:
    return (data_dir / "papers" / "gold" / f"{paper_id}.md").read_text(encoding="utf-8")


def gold_annotations(data_dir: Path, papers: list[str]) -> dict[str, dict]:
    """The v2 annotation of each paper whose latest gold extract line is ok and whose annotation file exists."""
    latest = latest_by([line for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE)) if line["kind"] == "gold"])
    annotations = {}
    for paper_id in papers:
        path = silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json")
        if paper_id in latest and latest[paper_id]["ok"] and path.exists():
            annotations[paper_id] = json.loads(path.read_text(encoding="utf-8"))
    return annotations


def _next_gate_number(registry: Path) -> int:
    """One more than the highest gate qid in the registry, so "g0007" gives 8; 1 for an empty registry."""
    return max((int(line["qid"].removeprefix("g")) for line in read_jsonl(registry)), default=0) + 1


def build_gate_questions(data_dir: Path, split: str, seed: int = 0) -> list[dict]:
    """The silver questions of the split's gold papers, built one paper at a time from their v2 annotations.

    Each paper is built alone, exactly as a candidate is (questions.paper_questions), and gets qids from the gate's
    own registry, so a question keeps its qid across runs. The split field is "gate_dev" or "gate_test". A paper
    without a finished extraction has no questions; gate_report counts it as missing. Sorted by qid.
    """
    registry = gate_path(data_dir, QIDS_FILE)
    registry.parent.mkdir(parents=True, exist_ok=True)
    annotations = gold_annotations(data_dir, split_papers(split))
    records = []
    for paper_id in split_papers(split):
        if paper_id not in annotations:
            continue
        own, _ = paper_questions(paper_id, annotations[paper_id], gold_text(data_dir, paper_id), seed)
        for record in own:
            record["split"] = f"gate_{split}"
        assign_qids(own, registry, _next_gate_number(registry), prefix="g")
        records += own
    return sorted(records, key=lambda r: r["qid"])


def write_gate_questions(data_dir: Path, split: str, records: list[dict]) -> None:
    path = questions_path(data_dir, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_questions_jsonl(records, path)


# --- Comparing one kept question with the experts ---


def _at_room(row: GroundTruthRow) -> GroundTruthRow:
    """A test temperature of 19.5-27.5 °C becomes 23 °C, the project's room temperature; for example, 25 °C."""
    if row.test_temperature:
        kelvin = _kelvin(row.test_temperature, row.test_temperature_unit)
        if ROOM_K[0] <= kelvin <= ROOM_K[1]:
            return replace(row, test_temperature="23.0", test_temperature_unit="degree_Celsius")
    return row


def _shift_reported(silver: GroundTruthRow, shifted_events_json: str, expert: GroundTruthRow) -> bool:
    """True when the expert row gives exactly the shifted process: the same event kinds in order, every moved
    temperature given by the expert and equal to the new one, and every other given temperature and duration equal.

    Worked example: silver annealed at 700 °C, shifted to 750 °C. An expert annealing at 750 °C reports it; an expert
    annealing with no temperature does not, and the original 700 °C row never does.
    """
    original = process_signature(silver)
    shifted = process_signature(replace(silver, process_events_json=shifted_events_json))
    theirs = process_signature(expert)
    if [kind for kind, _, _ in shifted] != [kind for kind, _, _ in theirs] or len(original) != len(shifted):
        return False
    for (_, old_t, _), (_, new_t, new_d), (_, exp_t, exp_d) in zip(original, shifted, theirs, strict=True):
        if old_t != new_t:
            if exp_t is None or exp_t != new_t:
                return False
        elif new_t is not None and exp_t is not None and new_t != exp_t:
            return False
        if new_d is not None and exp_d is not None and not _same_duration(new_d, exp_d):
            return False
    return True


def compare_question(question: dict, row: GroundTruthRow, expert_rows: list[GroundTruthRow]) -> str:
    """Compare one kept question, built from row, with the expert rows of its paper.

    Returns "agree", "disagree", "unclear" or "not_comparable" (design: the gate).
    - Answerable: the expert rows with the same alloy, property and test temperature are its candidates; none
      means not comparable. When some have the same process state (lenient) and statistic, they must have one
      value, which the gold value must match; when they have several values, the case is unclear (final review:
      an empty silver temperature fits several expert states). Otherwise, when all candidates have one value, the gold value must match it; when they have
      several values and none has the same state, the case is unclear (it may be a wrong-state answer).
    - Property swap: disagree when an expert row has the swapped property for the same alloy and process state, so
      the paper does report it; otherwise not comparable.
    - Temperature shift: disagree when an expert row gives exactly the shifted process (_shift_reported); otherwise
      not comparable. The experts not labelling a value does not prove the paper lacks it.
    """
    silver = _at_room(row)
    experts = [_at_room(e) for e in expert_rows if e.composition_key == silver.composition_key]
    kind = question.get("unanswerable_kind") or ""
    if question["answerable"]:
        candidates = [
            e for e in experts if e.property == silver.property and _same_test_temperature(silver, e, strict=False)
        ]
        if not candidates:
            return NOT_COMPARABLE
        # An exact state (strict: every field equal, preparation steps kept) is tried first, and only then the
        # lenient one, so an expert row that leaves a field empty never hides the row that matches exactly.
        for strict in (True, False):
            same_state = [
                e for e in candidates if _same_process(silver, e, strict) and _same_statistic(silver, e, strict)
            ]
            if same_state:
                # When the state fits expert rows of different values (an empty silver temperature fits both
                # 700 °C and 900 °C), it does not pick one value, so a match could be a wrong-state answer.
                if not all(_same_value(e, same_state[0]) for e in same_state):
                    return UNCLEAR
                return AGREE if _same_value(silver, same_state[0]) else DISAGREE
        if all(_same_value(c, candidates[0]) for c in candidates):
            return AGREE if _same_value(silver, candidates[0]) else DISAGREE
        return UNCLEAR
    if kind == "property_swap":
        reported = any(e.property == question["property"] and _same_process(silver, e, strict=False) for e in experts)
        return DISAGREE if reported else NOT_COMPARABLE
    if kind == "temperature_shift":
        reported = any(
            e.property == silver.property
            and _same_test_temperature(silver, e, strict=False)
            and _shift_reported(silver, question["shifted_process_events_json"], e)
            for e in experts
        )
        return DISAGREE if reported else NOT_COMPARABLE
    return NOT_COMPARABLE


# --- The report and the decision ---


def with_wording(combined: dict[str, dict], by_qid: dict[str, dict]) -> dict[str, dict]:
    """The combined lines, with every question that the model has not worded yet set to pending.

    A question whose wording is still "template" is not the question a candidate would get, so it is never checked
    and never counted until it is worded. "template_fallback" (the model refused or failed twice) is final, as it is
    for the candidates. Worked example: after a --build without --llm, every question is pending on its wording.
    """
    out = {}
    for qid, line in combined.items():
        if by_qid[qid].get("wording") == "template":
            line = line | {"error": "pending: wording", "passed": None, "reason": None}
        out[qid] = line
    return out


def decide_gate(n_pending: int, n_missing: int, comparable: int, agree: int) -> bool:
    """The bar of the test gate: nothing pending, every test paper extracted, at least MIN_COMPARABLE comparable
    questions, and agree / comparable at least MIN_ACCURACY. Worked example: 57 of 60 is exactly 0.95 and passes;
    59 of 59 fails, because 59 comparable questions are too few to decide on."""
    return n_pending == 0 and n_missing == 0 and comparable >= MIN_COMPARABLE and agree / comparable >= MIN_ACCURACY


def _expert_rows(papers: list[str]) -> dict[str, list[GroundTruthRow]]:
    wanted = set(papers)
    rows: dict[str, list[GroundTruthRow]] = {}
    for row in select_rows(build_ground_truth()):
        if row.paper_id in wanted:
            rows.setdefault(row.paper_id, []).append(row)
    return rows


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def gate_report(data_dir: Path, split: str, experts: dict[str, list[GroundTruthRow]] | None = None) -> dict:
    """Count the gate of one split: the checks, the kept questions, and how they compare with the experts.

    Only the papers with at least 5 answerable questions are counted, as in the candidate run (questions.
    eligible_papers). accuracy counts unclear cases as disagree; accuracy_unclear_left_out leaves them out and does
    not decide. paper_rule repeats the numbers for the papers that would pass promote's paper rule. passed is the
    decision for the test split (decide_gate) and None for dev, which never decides.
    """
    papers = split_papers(split)
    annotations = gold_annotations(data_dir, papers)
    questions = read_jsonl(questions_path(data_dir, split))
    eligible = eligible_papers(questions)
    counted = [q for q in questions if q["paper_id"] in eligible]
    by_qid = {q["qid"]: q for q in counted}
    combined = with_wording(
        combined_checks(
            by_qid,
            read_jsonl(gate_path(data_dir, CHECK_FILE)),
            read_jsonl(gate_path(data_dir, JUDGE_FILE)),
            lambda paper_id: gold_text(data_dir, paper_id),
        ),
        by_qid,
    )
    experts = experts if experts is not None else _expert_rows(papers)
    rows = {paper_id: silver_rows(paper_id, annotation) for paper_id, annotation in annotations.items()}
    results = {}
    for qid, line in combined.items():
        if line["passed"]:
            question = by_qid[qid]
            paper_id = question["paper_id"]
            results[qid] = compare_question(question, rows[paper_id][question["row_id"]], experts.get(paper_id, []))
    passing_papers = {
        paper_id
        for paper_id in eligible
        if paper_verdict([q for q in counted if q["paper_id"] == paper_id], combined)["status"] == "pass"
    }

    def tally(qids: list[str]) -> dict:
        counts = Counter(results[qid] for qid in qids)
        comparable = counts[AGREE] + counts[DISAGREE] + counts[UNCLEAR]
        return {
            "results": dict(counts),
            "comparable": comparable,
            "agree": counts[AGREE],
            "accuracy": _share(counts[AGREE], comparable),
            "accuracy_unclear_left_out": _share(counts[AGREE], counts[AGREE] + counts[DISAGREE]),
            "wilson": list(wilson_interval(counts[AGREE], comparable)) if comparable else None,
        }

    pending = sorted(qid for qid, line in combined.items() if line["error"])
    missing = [paper_id for paper_id in papers if paper_id not in annotations]
    main_tally = tally(list(results))
    report = {
        "split": split,
        "papers": papers,
        "papers_missing": missing,
        "papers_not_eligible": sorted({q["paper_id"] for q in questions} - eligible),
        "n_questions": len(counted),
        "removed": dict(Counter(line["reason"].split(":")[0] for line in combined.values() if line["passed"] is False)),
        "n_pending": len(pending),
        "pending": pending,
        "n_kept": len(results),
        **main_tally,
        "paper_rule": {"papers": sorted(passing_papers)}
        | tally([qid for qid in results if by_qid[qid]["paper_id"] in passing_papers]),
        "disagreements": [
            {
                "qid": qid,
                "paper_id": by_qid[qid]["paper_id"],
                "kind": by_qid[qid].get("unanswerable_kind") or "value",
                "result": result,
            }
            for qid, result in sorted(results.items())
            if result in (DISAGREE, UNCLEAR)
        ],
        "bar": {"min_accuracy": MIN_ACCURACY, "min_comparable": MIN_COMPARABLE},
        "passed": None,
    }
    if split == "test":
        report["passed"] = decide_gate(len(pending), len(missing), main_tally["comparable"], main_tally["agree"])
    return report


def _ratio(share: float | None, part: int, whole: int) -> str:
    return "-" if share is None else f"{share:.2f} ({part}/{whole})"


def verdict_line(report: dict) -> str:
    """One line: PASS or STOP for the test split, or the tuning numbers for dev."""
    numbers = (
        f"accuracy {_ratio(report['accuracy'], report['agree'], report['comparable'])}, {report['n_pending']} pending"
    )
    if report["split"] == "dev":
        return f"dev (tuning, never decides): {numbers}"
    if report["passed"]:
        return f"PASS: the answer gate passed: {numbers}; candidates may run"
    return f"STOP: the answer gate did not pass: {numbers}, {len(report['papers_missing'])} papers missing"


def format_gate_report(report: dict) -> str:
    """The markdown report: numbers, qids and paper ids only, never paper text."""
    split = report["split"]
    title = "13 test gold papers (the gate)" if split == "test" else "6 dev gold papers (tuning, not the gate)"
    rule = report["paper_rule"]
    main_ratio = _ratio(report["accuracy"], report["agree"], report["comparable"])
    rule_ratio = _ratio(rule["accuracy"], rule["agree"], rule["comparable"])
    lines = [
        f"# Silver answer gate: {title}",
        "",
        f"**{verdict_line(report)}**",
        "",
        "A question is kept when its text, blind and judge checks all pass. Each kept question is compared with the",
        "expert rows of its paper: the same alloy, property and test temperature (19.5-27.5 °C counts as room",
        "temperature), and the same process state and statistic when the experts give siblings. Unclear cases (siblings",
        "with several values and none of the same state) count as disagree. The bar of the test gate: accuracy at least",
        f"{MIN_ACCURACY:.2f} with at least {MIN_COMPARABLE} comparable questions, nothing pending, every paper extracted.",
        "",
        "| Count | Questions |",
        "| --- | --- |",
        f"| Questions of eligible papers | {report['n_questions']} |",
        *[f"| Removed by the {name} | {n} |" for name, n in sorted(report["removed"].items())],
        f"| Pending | {report['n_pending']} |",
        f"| Kept | {report['n_kept']} |",
        *[f"| Kept, {name.replace('_', ' ')} | {n} |" for name, n in sorted(report["results"].items())],
        "",
        "| Reading | Accuracy | 95 % Wilson interval |",
        "| --- | --- | --- |",
        f"| Unclear counted as disagree (decides) | {main_ratio} | {_wilson(report['wilson'])} |",
        f"| Unclear left out (does not decide) | {_left_out(report)} | - |",
        f"| Papers that pass promote's paper rule ({len(rule['papers'])}) | {rule_ratio} | {_wilson(rule['wilson'])} |",
        "",
        f"Papers missing (no finished extraction): {', '.join(report['papers_missing']) or 'none'}.",
        f"Papers not eligible (fewer than 5 answerable questions): {', '.join(report['papers_not_eligible']) or 'none'}.",
        "",
        "## Disagreements and unclear cases",
        "",
        *(
            [f"- {d['qid']} ({d['paper_id']}, {d['kind']}): {d['result']}" for d in report["disagreements"]]
            or ["None."]
        ),
        "",
    ]
    return "\n".join(lines)


def _wilson(interval) -> str:
    return "-" if interval is None else f"[{interval[0]:.2f}, {interval[1]:.2f}]"


def _left_out(report: dict) -> str:
    agree = report["agree"]
    disagree = report["results"].get(DISAGREE, 0)
    return _ratio(report["accuracy_unclear_left_out"], agree, agree + disagree)


# --- Running the checks of the gate ---


def openai_spent_total(data_dir: Path) -> float:
    """The recorded OpenAI cost of every Codex call of the silver work so far (check.openai_cost per line)."""
    return openai_spent([silver_path(data_dir, name) for name in OPENAI_FILES])


def openai_budget_stop(data_dir: Path, budget_usd: float) -> Callable[[dict], bool]:
    """A should_stop for run_pool: True once the recorded OpenAI cost of all calls has reached budget_usd.

    It reads the files again each time, so it counts the lines this run has just written. Worked example: with $14
    recorded and a $16 budget, a call that costs $2 is the last one.
    """
    return lambda _running: openai_spent_total(data_dir) >= budget_usd


def run_gate_checks(
    data_dir: Path, split: str, blind_runner: Runner, judge_runner: Runner, workers: int = WORKERS,
    limit: int | None = None, should_stop: Callable[[dict], bool] | None = None,
) -> dict:  # fmt: skip
    """Run the blind check, then the judge check, on the gate questions that still need them.

    A question that failed the text check is never sent to GPT, and the judge sees only questions that passed the
    blind check, so no Codex time is spent on a question that is already decided. Both use the gate's own files.
    """
    questions = read_jsonl(questions_path(data_dir, split))
    by_qid = {q["qid"]: q for q in questions}

    def text_of(paper_id: str) -> str:
        return gold_text(data_dir, paper_id)

    def pending_on(which: str) -> set[str]:
        combined = combined_checks(
            by_qid, read_jsonl(gate_path(data_dir, CHECK_FILE)), read_jsonl(gate_path(data_dir, JUDGE_FILE)), text_of
        )
        combined = with_wording(combined, by_qid)
        return {qid for qid, line in combined.items() if line["error"] == f"pending: {which} check"}

    blind = run_checks(
        data_dir, blind_runner, workers, limit, questions=questions, check_path=gate_path(data_dir, CHECK_FILE),
        text_of=text_of, only=pending_on("blind"), should_stop=should_stop,
    )  # fmt: skip
    judged = run_judge(
        data_dir, judge_runner, workers, limit, questions=questions, judge_path=gate_path(data_dir, JUDGE_FILE),
        text_of=text_of, only=pending_on("judge"), should_stop=should_stop,
    )  # fmt: skip
    return {"blind": blind, "judge": judged}


def _print_counts(name: str, result: dict) -> None:
    usage = result.get("usage") or {}
    tokens = ", ".join(f"{key} {value:,}" for key, value in sorted(usage.items())) or "no token counts"
    print(f"{name}: {result['asked']} asked, {result['passed']} passed, {result['failed']} failed, "
          f"{result['errors']} errors; {tokens}")  # fmt: skip


def main(argv: list[str] | None = None, client_factory: Callable[[], object] = anthropic.Anthropic) -> None:
    parser = argparse.ArgumentParser(description="The silver answer gate on the dev or the test gold papers.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--split", choices=SPLITS, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true", help="build the gate questions (and word them with --llm)")
    action.add_argument("--check", action="store_true", help="run the blind and judge checks (GPT through Codex)")
    action.add_argument("--report", action="store_true", help="write the report; for test, also answer_gate.json")
    parser.add_argument("--llm", action="store_true", help="with --build, word the questions with the model")
    parser.add_argument("--budget-usd", type=float, default=None, help="with --llm, the wording budget")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reasoning", default=CODEX_REASONING)
    parser.add_argument("--out", type=Path, default=None, help="with --report, the markdown file to write")
    parser.add_argument("--openai-budget-usd", type=float, default=None,
                        help="with --check: stop once the recorded OpenAI cost of all silver Codex calls reaches this")  # fmt: skip
    args = parser.parse_args(argv)
    if args.llm and args.budget_usd is None:
        parser.error("--llm needs --budget-usd")
    if args.check and args.openai_budget_usd is None:
        parser.error("--check needs --openai-budget-usd: the Codex calls are billed to the OpenAI API key")

    if args.build:
        records = build_gate_questions(args.data, args.split)
        progress = gate_path(args.data, WORDING_FILE)
        if args.llm:
            result = word_silver_questions(client_factory(), records, args.data, args.budget_usd, progress=progress)
            print(f"wording: {result['papers_worded']} of {result['papers_eligible']} eligible papers this run")
            print(cost_line(result["this_run_usd"], result["total_usd"], args.budget_usd))
        else:
            _, reused, left = reuse_saved_wordings(records, progress)
            print(f"saved wordings: {reused} reused, {left} left as template")
        write_gate_questions(args.data, args.split, records)
        n_answerable = sum(r["answerable"] for r in records)
        print(f"{args.split}: {len(records)} questions ({n_answerable} answerable) from "
              f"{len({r['paper_id'] for r in records})} papers")  # fmt: skip
    elif args.check:
        result = run_gate_checks(
            args.data, args.split, lambda p, s: codex_runner(p, s, reasoning=args.reasoning),
            codex_judge_runner(args.reasoning), args.workers, args.limit,
            openai_budget_stop(args.data, args.openai_budget_usd),
        )  # fmt: skip
        _print_counts("blind check", result["blind"])
        _print_counts("judge check", result["judge"])
        print(f"OpenAI: ${openai_spent_total(args.data):.2f} recorded in total, budget ${args.openai_budget_usd:.2f}"
              + (", stopped by the budget" if "budget" in (result["blind"]["stopped"], result["judge"]["stopped"])
                 else ""))  # fmt: skip
    else:
        report = gate_report(args.data, args.split)
        write_json(gate_path(args.data, f"report_{args.split}.json"), report)
        if args.split == "test":
            write_json(silver_path(args.data, ANSWER_GATE_FILE), report)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(format_gate_report(report), encoding="utf-8")
        print(verdict_line(report))


if __name__ == "__main__":
    main()
