"""Step 1 of the silver pipeline: the quality score of every fetched candidate.

A candidate first goes through free rules (length, a table, not a review, no collision with a gold or silver
alloy). Only a candidate that passes them is sent to a Claude Haiku rubric of five questions. The pass threshold of
the rubric is not guessed: the same rubric is run on the 19 LitXBench gold papers, and a candidate passes when its
total is at least the lowest gold total.

A rerun never pays again for a finished paper. A paper is finished when its rules failed, or when a reply came back
for it (any stop_reason, even a refusal, a cut-off reply or invalid JSON). Only a paper whose calls failed with a
retryable error, so that no reply came, has a null stop_reason and is tried again on the next run.
"""

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

from alloy_rag.answer import describe_error, is_retryable
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.silver import collision
from alloy_rag.silver.ledger import (
    HAIKU_PRICES,
    append_jsonl,
    cost_line,
    cost_usd,
    latest_by,
    read_jsonl,
    silver_path,
    spent_usd,
    usage_of,
    write_json,
)
from alloy_rag.silver.pool import POOL_FILE, candidate_text

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2000
MAX_ATTEMPTS = 2
SCORES_FILE = "scores.jsonl"
COST_FILE = "cost_score.json"
MIN_WORDS = 1500
REVIEW_WORDS = ("review", "overview", "perspective", "progress in", "advances in", "state of the art", "roadmap")

CRITERIA: dict[str, str] = {
    "makes_and_tests": "the authors make and test alloys (not only simulate them)",
    "hea_domain": "the alloys are multi-principal-element or high-entropy alloys",
    "numeric_values": "numeric property values are reported for named alloys",
    "processing_detail": "the processing is described with temperatures and times",
    "values_in_text": "the values are in tables or text, not only in figures",
}


class Rubric(BaseModel):
    """The structured output of the model: one 0, 1 or 2 per criterion. The total is summed in code, not by the model."""

    makes_and_tests: Literal[0, 1, 2]
    hea_domain: Literal[0, 1, 2]
    numeric_values: Literal[0, 1, 2]
    processing_detail: Literal[0, 1, 2]
    values_in_text: Literal[0, 1, 2]


# --- The free rules ---


def count_tables(markdown: str) -> int:
    """The number of tables. A table is a run of lines that start with "|", so two such runs are two tables."""
    tables, in_table = 0, False
    for line in markdown.splitlines():
        is_row = line.lstrip().startswith("|")
        tables += is_row and not in_table
        in_table = is_row
    return tables


def is_review_title(title: str) -> bool:
    """True when the title holds a review word as whole words, in any case. "A review of alloys" is a review, "Previews" is not."""
    lowered = title.lower()
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in REVIEW_WORDS)


def rule_failure(markdown: str, title: str, alloy_keys: set[str]) -> str | None:
    """The reason the paper fails the free rules, or None when it passes them. The rules run in this order."""
    n_words = len(markdown.split())
    if n_words < MIN_WORDS:
        return f"too short: {n_words} words"
    if count_tables(markdown) == 0:
        return "no table"
    if is_review_title(title):
        return f"review title: {title}"
    hit = collision.studies_any(markdown, alloy_keys)
    if hit is not None:
        return f"studies a gold or silver alloy: {hit[0]} ({hit[1]} mentions)"
    return None


# --- The rubric call ---


def build_rubric_prompt(markdown: str) -> str:
    """The rubric request: the five criteria with what 0, 1 and 2 mean, then the whole paper."""
    lines = [
        "Below is a scientific paper. Rate how useful it is as a source of questions about measured alloy properties.",
        "Give each criterion a score: 0 means the paper does not meet it, 1 means it meets it in part, 2 means it meets it fully.",
        "",
        "Criteria:",
    ]
    lines += [f"- {name}: {text}" for name, text in CRITERIA.items()]
    lines += ["", "<paper>", markdown, "</paper>"]
    return "\n".join(lines)


def _empty_result() -> dict:
    return {
        "scores": None,
        "total": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cost_usd": 0.0,
        "model": MODEL,
        "stop_reason": None,
        "error": None,
        "cost_estimated": False,
    }


def score_paper(client, markdown: str) -> dict:
    """Ask the rubric model about one paper and return the flat result for scores.jsonl.

    A reply that was received is final, so its real stop_reason is kept and it is never asked again. A refusal has
    no total and no error. A reply without scores (for example one cut off at "max_tokens") has an error and no total.
    A ValidationError (the reply was not valid JSON) is tried once more. If the second call raises it too, the result
    is final with stop_reason "invalid_json". The SDK gives no usage when it raises that error, so each such call
    is charged an estimate, to keep the budget honest: len(prompt) // 4 input tokens and MAX_TOKENS output tokens.
    A retryable API error means no reply came, so stop_reason stays None and a rerun asks again.
    Any other API error, such as a bad key, is raised.
    """
    result = _empty_result()
    prompt = build_rubric_prompt(markdown)
    for _ in range(MAX_ATTEMPTS):
        try:
            response = client.messages.parse(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                output_config={"effort": "low"},
                output_format=Rubric,
                messages=[{"role": "user", "content": prompt}],
            )
        except (ValidationError, anthropic.APIError) as error:
            if isinstance(error, anthropic.APIError) and not is_retryable(error):
                raise
            result.update(stop_reason=None, error=describe_error(error))
            if isinstance(error, ValidationError):
                estimate = {"input_tokens": len(prompt) // 4, "output_tokens": MAX_TOKENS}
                result["input_tokens"] += estimate["input_tokens"]
                result["output_tokens"] += estimate["output_tokens"]
                result["cost_usd"] += cost_usd(estimate, HAIKU_PRICES)
                result["cost_estimated"] = True
                result["stop_reason"] = "invalid_json"
            continue
        usage = usage_of(response)
        for key, n in usage.items():
            result[key] += n
        result["cost_usd"] += cost_usd(usage, HAIKU_PRICES)
        result["model"] = getattr(response, "model", MODEL)
        result["stop_reason"] = response.stop_reason
        if response.stop_reason == "refusal":
            return {**result, "error": None}
        if response.parsed_output is None:
            return {**result, "error": f"the reply held no scores (stop_reason {response.stop_reason})"}
        scores = response.parsed_output.model_dump()
        return {**result, "scores": scores, "total": sum(scores.values()), "error": None}
    return result


# --- The threshold ---


def gold_threshold(records: list[dict]) -> int | None:
    """The lowest rubric total among the gold records, or None when no gold paper has a total yet."""
    totals = [r["total"] for r in records if r["kind"] == "gold" and r["total"] is not None]
    return min(totals) if totals else None


def candidate_passes(record: dict, threshold: int | None) -> bool:
    """True when the candidate passed the rules, has a total, and the total reaches the threshold.

    With gold totals 7 to 10 the threshold is 7, so a candidate with total 7 passes and one with 6 fails.
    """
    return (
        threshold is not None
        and record["rule"] is None
        and record["total"] is not None
        and record["total"] >= threshold
    )


# --- The run ---


def _is_finished(line: dict | None) -> bool:
    """A line is final when the rules failed or the model answered (a score or a refusal). An error line is tried again."""
    return line is not None and (line["rule"] is not None or line["stop_reason"] is not None)


def _line(paper_id: str, kind: str, markdown: str, rule: str | None, result: dict | None) -> dict:
    return {
        "paper_id": paper_id,
        "kind": kind,
        "n_words": len(markdown.split()),
        "n_tables": count_tables(markdown),
        "rule": rule,
        **(result or _empty_result()),
    }


def run_scores(client, data_dir: Path, budget_usd: float, limit: int | None = None) -> dict:
    """Score the gold papers first, then every fetched candidate, and return a summary.

    The gold papers get the rubric only. A candidate gets the free rules first, and the rubric only when they pass,
    so a rule failure costs nothing. The run stops before a paid call once the cost recorded in scores.jsonl
    reaches the budget. limit is the most paid calls of this run. Finished papers are skipped (see _is_finished).
    """
    scores_path = silver_path(data_dir, SCORES_FILE)
    records = read_jsonl(scores_path)
    done = latest_by(records)
    spent_before = spent_usd(records)
    spent, paid_calls = spent_before, 0
    alloy_keys = collision.gold_alloy_keys() | collision.promoted_alloy_keys(data_dir)
    pool = [line for line in read_jsonl(silver_path(data_dir, POOL_FILE)) if line["status"] == "fetched"]
    work = [
        (pid, "gold", (data_dir / "papers" / "gold" / f"{pid}.md").read_text(encoding="utf-8"), "")
        for pid in gold_paper_ids()
    ]
    work += [(line["pmcid"], "candidate", None, line["title"]) for line in latest_by(pool, "pmcid").values()]

    stopped = ""
    for paper_id, kind, markdown, title in work:
        if _is_finished(done.get(paper_id)):
            continue
        if markdown is None:
            markdown = candidate_text(data_dir, paper_id)
        rule = rule_failure(markdown, title, alloy_keys) if kind == "candidate" else None
        if rule is None:
            if limit is not None and paid_calls >= limit:
                stopped = "limit"
                break
            if spent >= budget_usd:
                stopped = "budget"
                break
            result = score_paper(client, markdown)
            paid_calls += 1
            spent += result["cost_usd"]
        else:
            result = None
        line = _line(paper_id, kind, markdown, rule, result)
        append_jsonl(scores_path, line)
        done[paper_id] = line

    final = latest_by(read_jsonl(scores_path))
    lines = list(final.values())
    threshold = gold_threshold(lines)
    passing = sorted(r["paper_id"] for r in lines if r["kind"] == "candidate" and candidate_passes(r, threshold))
    failures = Counter(r["rule"].split(":")[0] for r in lines if r["rule"])
    summary = {
        "threshold": threshold,
        "passing": passing,
        "failures": dict(failures),
        "stopped": stopped,
        "this_run_usd": spent - spent_before,
        "total_usd": spent,
        "budget_usd": budget_usd,
    }
    write_json(silver_path(data_dir, COST_FILE), {k: summary[k] for k in ("this_run_usd", "total_usd", "budget_usd")})
    return summary


def main(argv: list[str] | None = None, client=None) -> None:
    parser = argparse.ArgumentParser(description="Silver step 1: the quality score of the candidate pool.")
    parser.add_argument("--data", type=Path, required=True, help="the data-v2 folder")
    parser.add_argument("--budget-usd", type=float, required=True, help="stop before a paid call once this is spent")
    parser.add_argument("--limit", type=int, default=None, help="the most paid calls of this run")
    args = parser.parse_args(argv)

    summary = run_scores(client or anthropic.Anthropic(), args.data, args.budget_usd, args.limit)
    print(f"threshold (lowest gold total): {summary['threshold']}")
    print(f"candidates that pass: {len(summary['passing'])}")
    for pmcid in summary["passing"]:
        print(f"  {pmcid}")
    print("failures by reason:")
    for reason, n in sorted(summary["failures"].items()):
        print(f"  {reason:<40}{n:>5}")
    if summary["stopped"]:
        print(f"stopped early: {summary['stopped']}")
    print(cost_line(summary["this_run_usd"], summary["total_usd"], summary["budget_usd"]))


if __name__ == "__main__":
    main()
