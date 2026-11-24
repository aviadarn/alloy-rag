"""Build the test questions and write them to disk.

Run: uv run python -m alloy_rag.build_questions [--llm [--limit N]] [--seed 0] [--out data]

Without --llm nothing is sent over the network. The questions keep their template wording, except those with a
saved wording (questions_wording_progress.jsonl) for the same template, which reuse it.
With --limit N only the first N questions are worded: a cheap smoke test before the full paid run.
"""

import argparse
import json
from pathlib import Path

import anthropic

from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.questions import (
    assign_split,
    build_question_records,
    count_distractor_mentions,
    count_summary,
    split_papers,
    write_dropped_csv,
    write_questions_jsonl,
    write_review_csv,
)
from alloy_rag.wording import reuse_saved_wordings, word_questions

PROGRESS_FILE = "questions_wording_progress.jsonl"


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = build_ground_truth()
    records, dropped = build_question_records(rows, seed=args.seed)
    dev_paper_ids, seed_used = split_papers({row.paper_id for row in rows}, records, seed=args.seed)
    assign_split(records, dev_paper_ids)
    # The distractor papers exist after build-data. Without them the mention counts stay null.
    distractor_dir = out / "papers" / "distractors"
    if distractor_dir.exists():
        texts = [path.read_text(encoding="utf-8") for path in sorted(distractor_dir.glob("*.md"))]
        count_distractor_mentions(records, texts)

    cost = None
    if args.llm:
        # Progress is saved after every question, so a crash keeps what was paid for; rerun to continue.
        to_word = records[: args.limit] if args.limit is not None else records
        cost = word_questions(anthropic.Anthropic(), to_word, out / PROGRESS_FILE)
        _write_json(cost, out / "questions_cost.json")
    elif (out / PROGRESS_FILE).exists():
        # An offline rebuild keeps the paid wordings whose template is unchanged. No client is created.
        cost, reused, fallback = reuse_saved_wordings(records, out / PROGRESS_FILE)
        print(f"saved wordings: {reused} reused, {fallback} left as template")

    write_questions_jsonl(records, out / "questions.jsonl")
    write_dropped_csv(dropped, rows, out / "questions_dropped.csv")
    write_review_csv(records, out / "questions_review.csv", seed=args.seed)
    meta = {
        "seed": args.seed,
        "seed_used": seed_used,
        "dev_paper_ids": sorted(dev_paper_ids),
        "counts": count_summary(records, dropped),
        "cost": cost,
    }
    _write_json(meta, out / "questions_meta.json")
    print(format_summary(meta))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the test questions from the ground-truth table.")
    parser.add_argument("--llm", action="store_true", help="word the questions with the LLM (costs money)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the unanswerable questions, split and review")
    parser.add_argument("--out", default="data", help="output folder")
    parser.add_argument("--limit", type=int, default=None, help="with --llm, word only the first N questions")
    args = parser.parse_args(argv)
    if args.limit is not None and not args.llm:
        parser.error("--limit only applies with --llm")
    return args


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def format_summary(meta: dict) -> str:
    """A short printout of the counts in questions_meta.json."""
    counts = meta["counts"]
    lines = [
        f"Questions (seed {meta['seed']}, split seed used {meta['seed_used']})",
        f"  {'split':<6}{'answerable':>12}{'unanswerable':>14}{'figure_only':>13}",
    ]
    for split in ("dev", "test"):
        c = counts[split]
        lines.append(f"  {split:<6}{c['answerable']:>12}{c['unanswerable']:>14}{c['figure_only']:>13}")
    lines += [
        f"  unanswerable kinds: {_join_counts(counts['unanswerable_kind'])}",
        f"  dropped: {_join_counts(counts['dropped'])}",
        f"  wording: {_join_counts(counts['wording'])}",
        f"  alloy names: {_join_counts(counts['alloy_name_source'])}",
        f"  distractor papers that mention the alloy (papers: questions): {_mention_counts(counts)}",
        f"  dev papers: {', '.join(meta['dev_paper_ids'])}",
    ]
    if meta["cost"] is not None:
        cost = meta["cost"]
        lines.append(
            f"  cost: {cost['calls']} calls, {cost['input_tokens']} input and {cost['output_tokens']} output tokens, "
            f"about ${cost['est_usd']:.2f}"
        )
    return "\n".join(lines)


def _join_counts(counts: dict) -> str:
    return ", ".join(f"{name} {n}" for name, n in counts.items())


def _mention_counts(counts: dict) -> str:
    mentions = counts["distractor_alloy_mentions"]
    if mentions is None:
        return "not counted (no distractor papers)"
    return ", ".join(f"{papers}: {n}" for papers, n in mentions.items())


if __name__ == "__main__":
    main()
