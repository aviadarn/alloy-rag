"""Which check of the answer gate carries the signal? Each check, scored as a confidence signal, on the 6 dev papers.

Section 10 of RESULTS.md used the three checks (text, blind, judge) as one yes/no filter. Here each check, and each of
the judge's three flags, is treated as a confidence score instead, the way work on black-box confidence scores its
signals: the AUC of a score says how well it ranks the answers that agree with the LitXBench experts above the ones
that do not. An AUC of 0.5 is a coin flip, 1.0 separates them perfectly, and under 0.5 ranks them the wrong way round.
Worked example: a check that passes every question has an AUC of exactly 0.5, because it gives a right answer and a
wrong one the same score.

Every built question is compared with the experts here, kept or dropped, by the gate's own rule
(gate.compare_question; the gate itself compares only the kept questions). Only comparable questions count. Agree is
right; unclear (the experts give several values for the alloy's state) and disagree are wrong, as in the gate's
rule. A second reading counts only disagree as wrong. A judge flag of a question the judge never saw (its text or
blind check failed first) scores 0, because nothing vouches for it.

This analysis was chosen on 2026-12-03, after the dev run had stopped, so it is exploratory: it decides nothing, and
a rule it suggests needs its own pre-registered test run. The intervals are 95 % bootstraps over questions
(B = 2000, seed 0), not over papers, because there are only 6 papers, so they understate the uncertainty.

Run it from the repository root, with the data-v2 folder of the silver runs:
    uv run python analysis/answer_gate_signals.py /Users/aviad/Documents/alloy-rag/data-v2
It makes no network call and costs nothing. Its output is results/silver-answer-gate-signals-dev.md.
"""

import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from alloy_rag.silver.gate import (
    AGREE,
    CHECK_FILE,
    DISAGREE,
    JUDGE_FILE,
    NOT_COMPARABLE,
    UNCLEAR,
    _expert_rows,
    compare_question,
    gate_path,
    gold_annotations,
    gold_text,
    questions_path,
    split_papers,
)
from alloy_rag.silver.kept import counting_lines
from alloy_rag.silver.ledger import read_jsonl
from alloy_rag.silver.questions import eligible_papers
from alloy_rag.silver.schema import silver_rows
from alloy_rag.silver.textcheck import text_check

SPLIT = "dev"
BOOTSTRAP_SAMPLES = 2000
SEED = 0


def question_signals(data_dir: Path) -> list[dict]:
    """One line per question of the eligible dev papers: its check results, the judge's flags, and the experts' verdict.

    blind and judge are True (passed), False (failed) or None (no finished line, because an earlier check failed).
    reported, no_sibling and same_wording are the judge's three flags, each True when it vouches for the question,
    and None when the judge never saw it. expert is agree, disagree, unclear or not_comparable.
    Worked example: g0020 failed its blind check, so the judge never saw it, and its line has judge None.
    """
    papers = split_papers(SPLIT)
    annotations = gold_annotations(data_dir, papers)
    questions = read_jsonl(questions_path(data_dir, SPLIT))
    eligible = eligible_papers(questions)
    by_qid = {q["qid"]: q for q in questions if q["paper_id"] in eligible}
    blind_lines = counting_lines(read_jsonl(gate_path(data_dir, CHECK_FILE)), by_qid)
    judge_lines = counting_lines(read_jsonl(gate_path(data_dir, JUDGE_FILE)), by_qid)
    experts = _expert_rows(papers)
    rows = {paper_id: silver_rows(paper_id, annotation) for paper_id, annotation in annotations.items()}
    texts: dict[str, str] = {}
    lines = []
    for qid, question in sorted(by_qid.items()):
        paper_id = question["paper_id"]
        if paper_id not in texts:
            texts[paper_id] = gold_text(data_dir, paper_id)
        blind, judge = blind_lines.get(qid), judge_lines.get(qid)
        judged = judge is not None and judge["error"] is None
        lines.append(
            {
                "qid": qid,
                "paper_id": paper_id,
                "text": text_check(question, texts[paper_id])[0],
                "blind": None if blind is None or blind["error"] is not None else blind["passed"],
                "judge": judge["passed"] if judged else None,
                "reported": judge["reported_exactly"] if judged else None,
                "no_sibling": (not judge["sibling_risk"]) if judged else None,
                "same_wording": (not judge["wording_changes_answer"]) if judged else None,
                "expert": compare_question(question, rows[paper_id][question["row_id"]], experts.get(paper_id, [])),
            }
        )
    return lines


def auc(right: list[float], wrong: list[float]) -> float:
    """The chance that a random right answer scores above a random wrong one, a tie counting half (Mann-Whitney).

    Worked example: right [1, 1, 0] and wrong [0] give (1 + 1 + 0.5) / 3 = 0.83.
    """
    total = sum(1.0 if r > w else 0.5 if r == w else 0.0 for r in right for w in wrong)
    return total / (len(right) * len(wrong))


def _flag(value: bool | None) -> int:
    return 1 if value else 0


# Each score is higher when the checks vouch more for the question's answer.
SCORES: dict[str, Callable[[dict], int]] = {
    "Text check passed": lambda line: _flag(line["text"]),
    "Blind check passed": lambda line: _flag(line["blind"]),
    "Judge check passed": lambda line: _flag(line["judge"]),
    "Judge flag: reported exactly for this alloy, process and condition": lambda line: _flag(line["reported"]),
    "Judge flag: no sibling value a reader could take": lambda line: _flag(line["no_sibling"]),
    "Judge flag: the wording does not change the answer": lambda line: _flag(line["same_wording"]),
    "Checks passed (0-3)": lambda line: _flag(line["text"]) + _flag(line["blind"]) + _flag(line["judge"]),
}

# Each keep rule is a yes/no filter, one point of a risk-coverage curve.
RULES: dict[str, Callable[[dict], bool]] = {
    "Keep every question": lambda line: True,
    "Text and blind checks (no judge)": lambda line: bool(line["text"] and line["blind"]),
    "The gate: text, blind and judge checks": lambda line: bool(line["text"] and line["blind"] and line["judge"]),
    "Text and blind checks, and the judge's sibling flag only": lambda line: bool(
        line["text"] and line["blind"] and line["no_sibling"]
    ),
}

READINGS = {
    "Unclear and disagree are wrong (the gate's rule)": {UNCLEAR, DISAGREE},
    "Only disagree is wrong": {DISAGREE},
}


def auc_with_interval(lines: list[dict], score: Callable[[dict], int], wrong: set[str]) -> tuple[float, float, float]:
    """The AUC of a score on the comparable lines, and its 95 % bootstrap interval over questions."""
    used = [line for line in lines if line["expert"] == AGREE or line["expert"] in wrong]

    def one(sample: list[dict]) -> float | None:
        right = [score(line) for line in sample if line["expert"] == AGREE]
        bad = [score(line) for line in sample if line["expert"] != AGREE]
        return auc(right, bad) if right and bad else None

    rng = random.Random(SEED)
    boots = sorted(
        a for a in (one([rng.choice(used) for _ in used]) for _ in range(BOOTSTRAP_SAMPLES)) if a is not None
    )
    point = one(used)
    assert point is not None
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]


def share(part: int, whole: int) -> str:
    return f"{part / whole:.2f} ({part}/{whole})" if whole else "-"


def main(argv: list[str]) -> None:
    lines = question_signals(Path(argv[1]))
    comparable = [line for line in lines if line["expert"] != NOT_COMPARABLE]
    results = Counter(line["expert"] for line in comparable)
    print("# Silver answer gate: which check carries the signal (6 dev gold papers, exploratory)")
    print()
    print("Chosen after the dev run had stopped, so it decides nothing (analysis/answer_gate_signals.py). Every built")
    print("question is compared with the experts, kept or dropped. AUC: 0.5 is a coin flip, 1.0 separates right from")
    print("wrong answers perfectly. Intervals: 95 % bootstrap over questions (B = 2000, seed 0); with 6 papers they")
    print("understate the uncertainty.")
    print()
    print(
        f"Questions: {len(lines)}. Comparable with an expert row: {len(comparable)} ({results[AGREE]} agree, "
        f"{results[UNCLEAR]} unclear, {results[DISAGREE]} disagree). Not comparable: "
        f"{len(lines) - len(comparable)}."
    )
    for reading, wrong in READINGS.items():
        n_right = sum(line["expert"] == AGREE for line in comparable)
        n_wrong = sum(line["expert"] in wrong for line in comparable)
        print()
        print(f"## {reading}: {n_right} right, {n_wrong} wrong")
        print()
        print("| Score | Passes, of the comparable | AUC | 95 % interval |")
        print("| --- | --- | --- | --- |")
        for name, score in SCORES.items():
            point, low, high = auc_with_interval(comparable, score, wrong)
            binary = max(score(line) for line in lines) <= 1
            passes = f"{sum(score(line) for line in comparable)}/{len(comparable)}" if binary else "-"
            print(f"| {name} | {passes} | {point:.2f} | {low:.2f}-{high:.2f} |")
    print()
    print("## Keep rules (points of a risk-coverage curve)")
    print()
    print("| Rule | Kept, of all | Kept, comparable | Agree (unclear counts as wrong) | Agree (unclear left out) |")
    print("| --- | --- | --- | --- | --- |")
    for name, rule in RULES.items():
        kept = [line for line in lines if rule(line)]
        kept_comparable = [line for line in kept if line["expert"] != NOT_COMPARABLE]
        agree = sum(line["expert"] == AGREE for line in kept_comparable)
        clear = sum(line["expert"] in (AGREE, DISAGREE) for line in kept_comparable)
        print(
            f"| {name} | {len(kept)}/{len(lines)} | {len(kept_comparable)} | {share(agree, len(kept_comparable))} | "
            f"{share(agree, clear)} |"
        )
    print()
    print("## The judge's sibling flag against the experts' verdict (comparable questions)")
    print()
    print("| Expert verdict | Flag: no sibling value | Flag: a sibling value | Judge never saw it |")
    print("| --- | --- | --- | --- |")
    for verdict in (AGREE, UNCLEAR, DISAGREE):
        flags = Counter(line["no_sibling"] for line in comparable if line["expert"] == verdict)
        print(f"| {verdict} | {flags[True]} | {flags[False]} | {flags[None]} |")
    print()
    print(
        "Disagreements: "
        + ", ".join(
            f"{line['qid']} (blind {line['blind']}, judge {line['judge']})"
            for line in comparable
            if line["expert"] == DISAGREE
        )
        + "."
    )


if __name__ == "__main__":
    main(sys.argv)
