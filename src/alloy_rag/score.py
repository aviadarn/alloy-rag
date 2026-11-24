"""Score a saved run, or print several scored runs side by side.

    uv run python -m alloy_rag.score --run runs/<run_id> --data data
    uv run python -m alloy_rag.score --compare runs/a runs/b ...

--run reads the run's config.json, answers.jsonl and cost.json, the corpus and data/questions.jsonl. It writes
scores.jsonl (one line per question) and summary.json into the run folder, and prints the run's table.
--compare reads the summary.json of each run and prints one row per run.

D12: a closed-book run (no retriever, or k = 0) that is right on more than 15 % of the answerable dev questions
prints a loud warning. The model may have memorized these papers, and then the retrieval rows prove little.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from alloy_rag.chunking import Chunk, load_corpus

# The hash of questions.jsonl and the papers that run_slice records in config.json, to check a run's data.
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.scoring import locate_gold_chunks, score_answer, summarize, summarize_by_source_type

# D12: the highest closed-book accuracy on answerable dev questions that passes without a warning.
CLOSED_BOOK_GATE = 0.15
# The metrics in the run table and in the source type table, in print order.
RUN_METRICS = [
    "gold_chunk_found_rate",
    "hit@1",
    "hit@5",
    "hit@10",
    "accuracy",
    "wrong_state_rate",
    "citation_ok_rate",
    "other_paper_rate",
    "wrong_other_paper_rate",
    "abstention_accuracy",
    "false_abstain_rate",
    "refusals",
    "errors",
    "unit_assumed",
    "unit_errors",
]
SOURCE_TYPE_METRICS = ["n", "gold_chunk_found_rate", "hit@1", "hit@5", "hit@10", "accuracy", "wrong_state_rate"]
# The --compare columns between "run, retriever, k" and "cost $": (header, metric in the split's summary).
COMPARE_COLUMNS = [
    ("n", "n"),
    ("hit@10", "hit@10"),
    ("accuracy", "accuracy"),
    ("wrong_state", "wrong_state_rate"),
    ("wrong_other_paper", "wrong_other_paper_rate"),
    ("citation_ok", "citation_ok_rate"),
    ("abstention_accuracy", "abstention_accuracy"),
]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compare:
        print(format_comparison([_load_summary(run_dir) for run_dir in args.compare]))
    else:
        print(format_run(score_run(args.run, args.data)))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="the run folder to score")
    mode.add_argument("--compare", type=Path, nargs="+", help="scored run folders to print side by side")
    parser.add_argument("--data", type=Path, help="folder with papers/ and questions.jsonl, needed with --run")
    args = parser.parse_args(argv)
    if args.run and args.data is None:
        parser.error("--run needs --data")
    return args


def score_run(run_dir: Path, data_dir: Path) -> dict:
    """Score every line of the run's answers.jsonl, write scores.jsonl and summary.json, and return the summary."""
    config = _read_json(run_dir / "config.json")
    answers = _read_lines(run_dir / "answers.jsonl")
    questions = {record["qid"]: record for record in _read_lines(data_dir / "questions.jsonl")}
    missing = [line["qid"] for line in answers if line["qid"] not in questions]
    if missing:
        raise SystemExit(f"{data_dir / 'questions.jsonl'} has no question {', '.join(missing)}; is it the run's data?")

    chunks = load_corpus(data_dir)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    chunks_by_paper = _by_paper(chunks)
    # A closed-book run retrieves nothing, so none of its hit@k can be measured.
    run_k = 0 if run_retriever(config) == "none" else config["args"]["k"]
    scored = []
    for line in answers:
        question = questions[line["qid"]]
        gold_chunk_ids = locate_gold_chunks(question, chunks_by_paper)
        scored.append(score_answer(question, line, chunks_by_id, gold_chunk_ids, run_k))

    summary = run_summary(run_dir, config, scored)
    if config.get("data_sha256") != data_fingerprint(data_dir):
        summary["warnings"].append(f"the data files changed since run {summary['run']}: scores may not match it")
    _write_lines(scored, run_dir / "scores.jsonl")
    _write_json(summary, run_dir / "summary.json")
    return summary


def run_summary(run_dir: Path, config: dict, scored: list[dict]) -> dict:
    """The summary.json of one run: what the run was, its metrics, and any warnings.

    by_split holds the headline numbers. Spec §7.2: a value that only a plot shows can't be read by a text-only
    system, so figure-only questions are never in the headline. They get their own block, figure_only, by split.
    by_source_type keeps every question, so figure-only questions also show there as "figure".
    """
    retriever = run_retriever(config)
    cost_path = run_dir / "cost.json"
    summary = {
        "run": run_dir.name,
        "retriever": retriever,
        "k": config["args"]["k"],
        "split": config["args"]["split"],
        "closed_book": retriever == "none",
        "cost_usd": _read_json(cost_path)["est_usd"] if cost_path.exists() else None,
        "by_split": summarize([row for row in scored if not row["figure_only"]]),
        "figure_only": summarize([row for row in scored if row["figure_only"]]),
        "by_source_type": summarize_by_source_type(scored),
    }
    warning = closed_book_warning(summary)
    summary["warnings"] = [warning] if warning else []
    return summary


def run_retriever(config: dict) -> str:
    """The run's retriever, or "none" for a closed-book run.

    A run with k = 0 shows the model no chunks at all, so it has no retriever, whatever the flag said.
    Runs made before the --retriever flag existed all used BM25.
    """
    args = config["args"]
    return "none" if args["k"] == 0 else args.get("retriever", "bm25")


def closed_book_warning(summary: dict) -> str | None:
    """D12: the warning for a closed-book run that is right on more than 15 % of the answerable dev questions.

    With no dev headline rows there is nothing to check, and the gate says so rather than staying silent.
    """
    if not summary["closed_book"]:
        return None
    accuracy = summary["by_split"].get("dev", {}).get("accuracy")
    if accuracy is None:
        return "closed-book gate: no dev headline rows"
    if accuracy <= CLOSED_BOOK_GATE:
        return None
    return f"closed-book accuracy {accuracy:.1%} > {CLOSED_BOOK_GATE:.0%}: check memorization before trusting retrieval rows"


# --- Printing ---


def format_run(summary: dict) -> str:
    """The run's table: for each split, the headline metrics with the figure-only ones beside them.

    Below them come the metrics by source type, and last any warnings.
    """
    cost = "-" if summary["cost_usd"] is None else f"${summary['cost_usd']:.4f}"
    lines = [f"run {summary['run']}: retriever {summary['retriever']}, k {summary['k']}, cost {cost}"]
    # by_source_type holds every question, so it names every split, even one with only figure-only questions.
    for split, by_source_type in summary["by_source_type"].items():
        headline = summary["by_split"].get(split, {})
        figure_only = summary["figure_only"].get(split, {})
        counts = f"{headline.get('n', 0)} questions in the headline ({headline.get('n_answerable', 0)} answerable)"
        lines += ["", f"{split}: {counts}, and figure-only questions apart: {figure_only.get('n', 0)}"]
        rows = [[name, _show(headline.get(name)), _show(figure_only.get(name))] for name in RUN_METRICS]
        lines += _table(["metric", "headline", "figure_only"], rows)
        lines += ["", *_source_type_table(by_source_type)]
    return "\n".join(lines + _loud(summary["warnings"]))


def _source_type_table(by_source_type: dict[str, dict]) -> list[str]:
    rows = [
        [source_type, *(_show(group[name]) for name in SOURCE_TYPE_METRICS)]
        for source_type, group in by_source_type.items()
    ]
    return _table(["source_type", *SOURCE_TYPE_METRICS], rows)


def format_comparison(summaries: list[dict]) -> str:
    """One row per run with the headline metrics of the run's own split, then the warnings of every run."""
    header = ["run", "retriever", "k", *(column for column, _ in COMPARE_COLUMNS), "cost $"]
    rows = []
    for summary in summaries:
        metrics = summary["by_split"].get(summary["split"], {})
        values = [_show(metrics.get(name)) for _, name in COMPARE_COLUMNS]
        cost = "-" if summary["cost_usd"] is None else f"{summary['cost_usd']:.4f}"
        rows.append([summary["run"], summary["retriever"], str(summary["k"]), *values, cost])
    warnings = [warning for summary in summaries for warning in summary["warnings"]]
    return "\n".join(_table(header, rows) + _loud(warnings))


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Lines of a plain text table, each column as wide as its widest cell."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in [header, *rows]]


def _show(value) -> str:
    """A rate as a percentage, a count as it is, and a missing metric as "-"."""
    if value is None:
        return "-"
    return f"{value:.1%}" if isinstance(value, float) else str(value)


def _loud(warnings: list[str]) -> list[str]:
    return ["", *(f"!!! WARNING: {warning} !!!" for warning in warnings)] if warnings else []


# --- Files ---


def _by_paper(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    """Each paper's chunks. load_corpus sorts them by chunk_id, so each list is in document order."""
    by_paper: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_paper[chunk.paper_id].append(chunk)
    return by_paper


def _load_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.exists():
        raise SystemExit(f"{run_dir} has no summary.json; score it first with --run {run_dir} --data DIR")
    return _read_json(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_lines(lines: list[dict], path: Path) -> None:
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
