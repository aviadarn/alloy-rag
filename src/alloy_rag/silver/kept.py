"""Which silver questions are kept: a question is kept only when its text, blind and judge checks all pass.

The three checks run in this order, and a failed check decides at once, so the later ones are not needed:
1. the text check (textcheck.py): the gold value is written in the paper's own text;
2. the blind check (check.py): GPT, without the answer, gives the same value, or "not found" when unanswerable;
3. the judge check (judge.py): a second GPT session, with the answer, confirms it for exactly this question.
A check that is still needed and has no finished line (none, an error line, or only stale lines that checked another
wording or gold value) makes the question pending, never failed, because a Codex failure is not a wrong answer.

promote.paper_verdict decides each paper from these combined lines, and the answer gate counts the kept questions of
the gold papers with them.
"""

from collections.abc import Callable

from alloy_rag.silver.check import is_finished_check
from alloy_rag.silver.textcheck import text_check


def counting_lines(lines: list[dict], questions: dict[str, dict]) -> dict[str, dict]:
    """The check line that counts for each qid: the latest finished line, or else the latest error line.

    questions maps each qid to its record of now. A line with no error counts only when it checked that record
    (check.is_finished_check). Any other line with no error is stale: it checked another wording or another gold
    value, so it is left out, as if it were never written, and the question stays pending until it is checked
    again. A line of a qid that is not in questions is left out too.
    Worked example: q1 has an error line and then a finished line, so the finished line counts. An error line after
    a finished line does not hide it. A later finished line replaces an earlier one. Once q1 is worded again, its
    old finished line is stale, so only the error line is left, and q1 is pending.
    """
    checks: dict[str, dict] = {}
    for line in lines:
        question = questions.get(line["qid"])
        if question is None or (line["error"] is None and not is_finished_check(line, question)):
            continue
        old = checks.get(line["qid"])
        if line["error"] is None or old is None or old["error"] is not None:
            checks[line["qid"]] = line
    return checks


def combined_checks(
    questions: dict[str, dict],
    check_lines: list[dict],
    judge_lines: list[dict],
    text_of: Callable[[str], str],
) -> dict[str, dict]:
    """One check-like line per question: {"qid", "paper_id", "error", "passed", "reason", "text", "blind", "judge"}.

    passed is True only when all three checks passed. A failed check gives passed False and its reason, prefixed with
    its name, as in "judge check: a reader could reach a sibling value". A needed check without a finished line gives
    error "pending: blind check" or "pending: judge check" and passed None. text is the text check's reason; blind
    and judge are the lines that count, or None. text_of returns the text of a paper, read once per paper.
    Worked example: the text check passes, the blind check passes and the judge has no line yet, so the question is
    pending on the judge. Once the judge passes it, the question is kept.
    """
    blind_lines = counting_lines(check_lines, questions)
    judge_by_qid = counting_lines(judge_lines, questions)
    texts: dict[str, str] = {}
    combined = {}
    for qid, question in questions.items():
        paper_id = question["paper_id"]
        if paper_id not in texts:
            texts[paper_id] = text_of(paper_id)
        text_ok, text_reason = text_check(question, texts[paper_id])
        blind, judge = blind_lines.get(qid), judge_by_qid.get(qid)
        line = {"qid": qid, "paper_id": paper_id, "error": None, "passed": None, "reason": None}
        line |= {"text": text_reason, "blind": blind, "judge": judge}
        if not text_ok:
            line |= {"passed": False, "reason": f"text check: {text_reason}"}
        elif blind is None or blind["error"] is not None:
            line["error"] = "pending: blind check"
        elif not blind["passed"]:
            line |= {"passed": False, "reason": f"blind check: {blind['reason']}"}
        elif judge is None or judge["error"] is not None:
            line["error"] = "pending: judge check"
        elif not judge["passed"]:
            line |= {"passed": False, "reason": f"judge check: {judge['reason']}"}
        else:
            line |= {"passed": True, "reason": "kept: the text, blind and judge checks passed"}
        combined[qid] = line
    return combined
