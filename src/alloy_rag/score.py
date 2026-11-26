"""Score a saved run, print several scored runs side by side, or compare two runs question by question.

    uv run python -m alloy_rag.score --run runs/<run_id> --data data
    uv run python -m alloy_rag.score --compare runs/a runs/b ... [--ci]
    uv run python -m alloy_rag.score --paired runs/a runs/b [--aa runs/x runs/x2] [--loo] --data data
    uv run python -m alloy_rag.score --aa runs/x runs/x2 --data data

--run reads the run's config.json, answers.jsonl and cost.json, the corpus (chunked as the run chunked it) and
data/questions.jsonl. It writes scores.jsonl (one line per question) and summary.json into the run folder, and
prints the run's table. summary.json also holds 95 % intervals for the headline metrics (D19): ci_paper resamples
papers and is the one to report; ci_question resamples single questions and is kept only for comparison.
bootstrap.py explains the method.
--compare reads the summary.json of each run and prints one row per run. With --ci, each headline metric shows its
paper-level interval, as in "50.0% [31.2, 68.8]". A rate of 0 % or 100 % has an interval of zero width; it shows
its count and a question-level Wilson interval instead, as in "100.0% (14/14) [Wilson 78.5, 100; ignores clustering]".
--paired reads the scores.jsonl of two scored runs and prints, for each headline metric, the difference B minus A on
the questions both runs contain (abstentions included), its paired 95 % interval and a verdict. For accuracy, it
also describes how much single papers matter, by leaving each paper out in turn; --loo prints each of those
intervals. --aa names two runs with identical configs (D20): on its own it prints how far apart they landed, the
noise floor; with --paired, a difference must be larger than that gap to count as a clear difference. A verdict
made without an A/A gap says "(no A/A gap)". Both read the paper of each question from --data.

D12: a closed-book run (no retriever, or k = 0) that is right on more than 15 % of the answerable dev questions
prints a loud warning. The model may have memorized these papers, and then the retrieval rows prove little.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from alloy_rag.bootstrap import (
    cluster_bootstrap,
    leave_one_out,
    paired_bootstrap,
    per_cluster,
    rate_counts,
    verdict,
    wilson_interval,
)
from alloy_rag.chunking import corpus_hash, load_corpus
from alloy_rag.gold_chunks import chunks_by_paper

# The hash of questions.jsonl and the papers that run_slice records in config.json, to check a run's data.
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.scoring import locate_gold_chunks, score_answer, summarize, summarize_by_source_type, summary_metrics
from alloy_rag.splits import MIXED_WARNING, SILVER_NOTE, SILVER_SPLITS, silver_lines, split_labels

# D12: the highest closed-book accuracy on answerable dev questions that passes without a warning.
CLOSED_BOOK_GATE = 0.15
# The metrics in the run table and in the source type table, in print order.
RUN_METRICS = [
    "gold_chunk_found_rate",
    "hit@1",
    "hit@5",
    "hit@10",
    "value@1",
    "value@5",
    "value@10",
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
SOURCE_TYPE_METRICS = [
    "n",
    "gold_chunk_found_rate",
    "hit@1",
    "hit@5",
    "hit@10",
    "value@10",
    "accuracy",
    "wrong_state_rate",
]
# The --compare columns between "run, retriever, k" and "cost $": (header, metric in the split's summary).
COMPARE_COLUMNS = [
    ("n", "n"),
    ("hit@10", "hit@10"),
    ("value@10", "value@10"),
    ("accuracy", "accuracy"),
    ("wrong_state", "wrong_state_rate"),
    ("wrong_other_paper", "wrong_other_paper_rate"),
    ("citation_ok", "citation_ok_rate"),
    ("abstention_accuracy", "abstention_accuracy"),
]
# D19: the headline metrics that get 95 % intervals and paired comparisons, in print order.
CI_METRICS = ["accuracy", "hit@10", "value@10", "wrong_state_rate", "abstention_accuracy", "citation_ok_rate"]
# D19: 2000 resamples from a fixed seed, so scoring the same run again gives the same intervals.
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
CI_SETTINGS = {"level": 0.95, "B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "interval": "percentile"}
CI_NOTE = (
    f"95% intervals in brackets: paper-level cluster bootstrap, B = {BOOTSTRAP_B}, seed {BOOTSTRAP_SEED}. "
    "Question-level intervals are in summary.json, for comparison only. A rate of 0% or 100% has a zero-width "
    "interval, so it shows its count and a question-level Wilson interval, which ignores the paper clustering."
)
WILSON_NOTE = "question-level Wilson score interval: it ignores paper clustering"
CI_NOTE_PAIRED = (
    f"95% intervals: paired paper-level bootstrap, B = {BOOTSTRAP_B}, seed {BOOTSTRAP_SEED}, drawing the same papers "
    "for both runs. Differences are in percentage points (pp)."
)
# The config.json args that may differ between the two runs of an A/A pair: the run's name, the folders, and the path
# of the contexts file. The contexts are compared by the hash of the file instead, so a copy of it elsewhere is fine.
AA_FREE_ARGS = {"run_id", "runs_dir", "data", "cache_dir", "contexts"}
# The A/A pair should contain at least this share of the questions that A and B share, or its gaps may not fit them.
AA_MIN_SHARED = 0.9
# The primary metric. --paired describes leave-one-paper-out for it alone.
PRIMARY_METRIC = "accuracy"
# The rows that do not rank chunks, so hit@k and value@k measure nothing for them. A closed-book run retrieves
# nothing. The oracle gives exactly the gold chunks, so its hit@k is 100 % by construction. The whole paper gives
# every chunk of the gold paper, so it holds every value the paper writes.
UNRANKED_RETRIEVERS = ("none", "oracle", "whole_paper")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compare:
        print(format_comparison([_load_summary(run_dir) for run_dir in args.compare], ci=args.ci))
    elif args.paired:
        print(paired_report(*args.paired, args.aa, args.data, loo=args.loo))
    elif args.aa:
        print(aa_report(*args.aa, args.data))
    else:
        print(format_run(score_run(args.run, args.data)))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, help="the run folder to score")
    mode.add_argument("--compare", type=Path, nargs="+", help="scored run folders to print side by side")
    mode.add_argument("--paired", type=Path, nargs=2, metavar=("A", "B"), help="two scored runs: print B minus A")
    parser.add_argument("--aa", type=Path, nargs=2, metavar=("X", "X2"), help="two scored runs with identical configs")
    parser.add_argument("--ci", action="store_true", help="with --compare: show the paper-level 95%% intervals")
    parser.add_argument("--loo", action="store_true", help="with --paired: print B - A with each paper left out")
    parser.add_argument("--data", type=Path, help="folder with papers/ and questions.jsonl, for --run, --paired, --aa")
    args = parser.parse_args(argv)
    if not (args.run or args.compare or args.paired or args.aa):
        parser.error("one of --run, --compare, --paired or --aa is needed")
    if args.aa and (args.run or args.compare):
        parser.error("--aa goes alone or with --paired")
    if args.ci and not args.compare:
        parser.error("--ci goes with --compare")
    if args.loo and not args.paired:
        parser.error("--loo goes with --paired")
    if (args.run or args.paired or args.aa) and args.data is None:
        parser.error("--run, --paired and --aa need --data")
    return args


def score_run(run_dir: Path, data_dir: Path) -> dict:
    """Score every line of the run's answers.jsonl, write scores.jsonl and summary.json, and return the summary."""
    config = _read_json(run_dir / "config.json")
    answers = _read_lines(run_dir / "answers.jsonl")
    questions = {record["qid"]: record for record in _read_lines(data_dir / "questions.jsonl")}
    missing = [line["qid"] for line in answers if line["qid"] not in questions]
    if missing:
        raise SystemExit(f"{data_dir / 'questions.jsonl'} has no question {', '.join(missing)}; is it the run's data?")

    # The run's own chunks: a fixed-window run numbers its windows like section chunks, so the wrong corpus would
    # still give valid-looking ids. Runs made before --chunking existed all used section chunks.
    chunks = load_corpus(data_dir, config["args"].get("chunking", "section"))
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    by_paper = chunks_by_paper(chunks)
    # A run_k of 0 makes hit@k and value@k null for every k.
    run_k = 0 if run_retriever(config) in UNRANKED_RETRIEVERS else config["args"]["k"]
    scored = []
    for line in answers:
        question = questions[line["qid"]]
        gold_chunk_ids = locate_gold_chunks(question, by_paper)
        scored.append(score_answer(question, line, chunks_by_id, gold_chunk_ids, run_k))

    summary = run_summary(run_dir, config, scored, questions)
    if config.get("data_sha256") != data_fingerprint(data_dir):
        summary["warnings"].append(f"the data files changed since run {summary['run']}: scores may not match it")
    warning = corpus_warning(summary["run"], config.get("corpus", {}), chunks)
    if warning:
        summary["warnings"].append(warning)
    _write_lines(scored, run_dir / "scores.jsonl")
    _write_json(summary, run_dir / "summary.json")
    return summary


def corpus_warning(run: str, run_corpus: dict, chunks: list) -> str | None:
    """A warning when the corpus loaded now is not the one the run retrieved from, so its chunk ids may name other text.

    A run that recorded a corpus hash is checked by the hash. An older run recorded only the number of chunks.
    """
    if "sha256" in run_corpus:
        then, now = run_corpus["sha256"], corpus_hash(chunks)
        if then == now:
            return None
        return f"run {run} retrieved from another corpus (hash {then}, now {now}): chunk ids may name other text"
    if run_corpus.get("chunks") is not None and run_corpus["chunks"] != len(chunks):
        return (
            f"run {run} retrieved from {run_corpus['chunks']} chunks, but the corpus loaded now has {len(chunks)}: "
            "chunk ids may name other text"
        )
    return None


def run_summary(run_dir: Path, config: dict, scored: list[dict], questions: dict[str, dict]) -> dict:
    """The summary.json of one run: what the run was, its metrics, their intervals, and any warnings.

    by_split holds the headline numbers. Spec §7.2: a value that only a plot shows can't be read by a text-only
    system, so figure-only questions are never in the headline. They get their own block, figure_only, by split.
    by_source_type keeps every question, so figure-only questions also show there as "figure".
    ci_paper and ci_question hold the 95 % intervals of the headline metrics, from the headline rows only.
    questions holds every question of questions.jsonl, by qid.
    """
    paper_of = {qid: question["paper_id"] for qid, question in questions.items()}
    retriever = run_retriever(config)
    cost_path = run_dir / "cost.json"
    headline = [row for row in scored if not row["figure_only"]]
    summary = {
        "run": run_dir.name,
        "retriever": retriever,
        "k": config["args"]["k"],
        "split": config["args"]["split"],
        "labels": split_labels(config["args"]["split"]),
        "closed_book": retriever == "none",
        "cost_usd": _read_json(cost_path)["est_usd"] if cost_path.exists() else None,
        "by_split": summarize(headline),
        # D19: the headline intervals resample papers. The question-level ones are only for comparison.
        "ci_paper": headline_intervals(headline, lambda row: paper_of[row["qid"]]),
        "ci_question": headline_intervals(headline, lambda row: row["qid"]),
        "ci_settings": CI_SETTINGS,
        "figure_only": summarize([row for row in scored if row["figure_only"]]),
        "by_source_type": summarize_by_source_type(scored),
    }
    warning = closed_book_warning(summary)
    summary["warnings"] = ([warning] if warning else []) + comparison_row_warnings(run_dir, config, headline, questions)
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
    A run on a silver split (SILVER_SPLITS, such as test2) is gated on the headline rows of its own split instead,
    with the same threshold, because the test2 pre-registration names its closed-book row as a gate. Worked
    example: a closed-book test2 run right on 20 % of the test2 headline questions gets the warning, whatever its
    dev rows say. A dev or a test run is gated on the dev rows, as before.
    """
    if not summary["closed_book"]:
        return None
    split = summary.get("split")
    gated = split if split in SILVER_SPLITS else "dev"
    accuracy = summary["by_split"].get(gated, {}).get("accuracy")
    if accuracy is None:
        return f"closed-book gate: no {gated} headline rows"
    if accuracy <= CLOSED_BOOK_GATE:
        return None
    where = f" on {gated}" if gated != "dev" else ""
    return (
        f"closed-book accuracy {accuracy:.1%} > {CLOSED_BOOK_GATE:.0%}{where}: "
        "check memorization before trusting retrieval rows"
    )


def comparison_row_warnings(run_dir: Path, config: dict, headline: list[dict], questions: dict[str, dict]) -> list[str]:
    """Warnings for two comparison rows whose numbers do not cover the same questions as the other rows.

    The oracle answers only the questions with a located gold chunk, so its accuracy has a smaller denominator. In a
    fixed-window run, the table rule almost never locates a gold chunk, so hit@k covers few questions; value@10
    reads numbers instead, and works the same for both chunkings.
    """
    answerable = [row for row in headline if row["answerable"]]
    warnings = []
    if run_retriever(config) == "oracle":
        warnings.append(oracle_warning(run_dir, config["args"]["split"], len(answerable), questions))
    if config["args"].get("chunking") == "fixed":
        located = sum(row["gold_chunk_found"] for row in answerable)
        warnings.append(
            f"hit@k uses section-style gold location and covers only {located} of {len(answerable)} answerable "
            "questions; compare chunkings with value@10"
        )
    return warnings


def oracle_warning(run_dir: Path, split: str, covered: int, questions: dict[str, dict]) -> str:
    """How many answerable questions the oracle's accuracy covers, out of all those of its split.

    The total counts the answerable, not figure-only questions of the split in questions.jsonl. skipped.jsonl, which
    run_slice writes, gives how many questions were skipped and how many of those are unanswerable.
    Example: "oracle accuracy covers 99 of 111 answerable questions; 26 skipped (14 unanswerable)".
    """
    total = sum(
        1
        for question in questions.values()
        if question["split"] == split and question["answerable"] and not question["figure_only"]
    )
    warning = f"oracle accuracy covers {covered} of {total} answerable questions"
    skipped_path = run_dir / "skipped.jsonl"
    if skipped_path.exists():
        skipped = [questions[line["qid"]] for line in _read_lines(skipped_path) if line["qid"] in questions]
        unanswerable = sum(not question["answerable"] for question in skipped)
        warning += f"; {len(skipped)} skipped ({unanswerable} unanswerable)"
    return warning + "; compare with --paired"


# --- Intervals, paired comparisons and the A/A noise floor (D19, D20) ---


def headline_metric(name: str) -> Callable[[list[dict]], float | None]:
    """The metric(rows) that the bootstrap calls: one value of summary_metrics, so each metric is defined only there."""
    return lambda rows: summary_metrics(rows)[name]


def headline_intervals(headline: list[dict], cluster_of: Callable[[dict], str]) -> dict:
    """The 95 % interval of each CI_METRICS metric, for each split, as {split: {metric: interval}}.

    cluster_of names what is resampled: the question's paper for ci_paper, the question itself for ci_question.
    """
    intervals = {}
    for split in sorted({row["split"] for row in headline}):
        rows = [row for row in headline if row["split"] == split]
        intervals[split] = {name: _interval(rows, name, cluster_of) for name in CI_METRICS}
    return intervals


def _interval(rows: list[dict], name: str, cluster_of: Callable[[dict], str]) -> dict:
    """The bootstrap interval of one metric. A zero-width interval also gets "wilson": the count and a Wilson interval.

    At 0 % or 100 %, every resample gives the same value, so the interval has no width, and that would read as
    certainty. Example: 14 of 14 gives [100, 100], but the Wilson interval is about [78.5, 100].
    """
    metric = headline_metric(name)
    interval = cluster_bootstrap(rows, metric, cluster_of, BOOTSTRAP_B, BOOTSTRAP_SEED)
    if interval["lo"] is not None and interval["lo"] == interval["hi"]:
        k, n = rate_counts(rows, metric)
        lo, hi = wilson_interval(k, n)
        interval["wilson"] = {"k": k, "n": n, "lo": lo, "hi": hi, "note": WILSON_NOTE}
    return interval


def paired_metrics(rows_a: list[dict], rows_b: list[dict], paper_of: dict[str, str]) -> dict[str, dict]:
    """B minus A for each CI_METRICS metric, with its paired interval from resampling papers, as {metric: result}."""
    return {
        name: paired_bootstrap(
            rows_a, rows_b, headline_metric(name), lambda row: paper_of[row["qid"]], BOOTSTRAP_B, BOOTSTRAP_SEED
        )
        for name in CI_METRICS
    }


def paired_report(dir_a: Path, dir_b: Path, aa_dirs: list[Path] | None, data_dir: Path, loo: bool = False) -> str:
    """The --paired table: for each headline metric, B minus A, its paired 95 % interval and a verdict.

    With an A/A pair, a difference must also be larger than the A/A gap of its metric to be clear (D20). The A/A
    pair must be on the split of A and B. A verdict without an A/A gap is marked "(no A/A gap)". Below the table
    comes the leave-one-paper-out description of accuracy; with loo, also the interval without each paper.
    """
    paper_of = _paper_ids(data_dir)
    run_a, run_b = load_scored(dir_a, paper_of), load_scored(dir_b, paper_of)
    if run_a["split"] != run_b["split"]:
        raise SystemExit(f"{run_a['name']} is on {run_a['split']} and {run_b['name']} on {run_b['split']}")
    results = paired_metrics(run_a["rows"], run_b["rows"], paper_of)
    runs, aa_warnings = [run_a, run_b], []
    if aa_dirs:
        x, x2 = load_scored(aa_dirs[0], paper_of), load_scored(aa_dirs[1], paper_of)
        # An A/A pair on another split shares no question with A and B. Its gaps would all be missing, and every
        # verdict would quietly read only the interval.
        for run in (x, x2):
            if run["split"] != run_a["split"]:
                raise SystemExit(
                    f"the A/A runs must be on {run_a['split']}, the split of the A/B pair, "
                    f"but {run['name']} is on {run['split']}"
                )
        runs = [*runs, x, x2]
        aa_warnings = [
            warning for warning in (_aa_warning(x, x2), _aa_coverage_warning(run_a, run_b, x, x2)) if warning
        ]
        gaps = {name: _gap(result) for name, result in paired_metrics(x["rows"], x2["rows"], paper_of).items()}
        gap_note = f"A/A gap: how far apart {x['name']} and {x2['name']} landed. A clear difference must be larger."
    else:
        gaps = dict.fromkeys(CI_METRICS)
        gap_note = "No A/A pair given: the verdict reads only the interval."

    header = ["metric", run_a["name"], run_b["name"], "B - A", "95% CI", "A/A gap", "verdict"]
    rows = [
        [*_diff_cells(name, result), _points(gaps[name]), _verdict_cell(result, gaps[name])]
        for name, result in results.items()
    ]
    intro = _pair_intro(f"{run_b['name']} (B) minus {run_a['name']} (A)", run_a["split"], results)
    loo_lines, loo_notes = _leave_one_out_lines(run_a, run_b, paper_of, results[PRIMARY_METRIC], gaps, loo)
    notes = _notes(_skipped_notes("B - A", results) + loo_notes)
    warnings = _data_warnings(data_dir, runs) + aa_warnings
    return "\n".join(
        [
            intro,
            CI_NOTE_PAIRED,
            gap_note,
            "",
            *_table(header, rows),
            *loo_lines,
            *notes,
            *silver_lines(run_a["split"]),
            *_loud(warnings),
        ]
    )


def _leave_one_out_lines(
    run_a: dict, run_b: dict, paper_of: dict[str, str], full: dict, gaps: dict, show_each: bool
) -> tuple[list[str], list[str]]:
    """How much single papers matter for the primary metric: a description, not a second verdict rule.

    It gives the papers where B is better, tied or worse; the range of B minus A with each paper left out; and in
    how many of those the full verdict holds. With show_each, it also prints the interval without each paper.
    Returns the lines and the notes on skipped resamples.
    """
    title = (
        f"Leave one paper out, {PRIMARY_METRIC} only. "
        "This describes how much single papers matter; it is not a second verdict rule."
    )
    if full["diff"] is None:
        return ["", title, f"  {PRIMARY_METRIC} is not measurable."], []
    metric, gap = headline_metric(PRIMARY_METRIC), gaps[PRIMARY_METRIC]

    def cluster_of(row: dict) -> str:
        return paper_of[row["qid"]]

    per_paper = [entry["diff"] for entry in per_cluster(run_a["rows"], run_b["rows"], metric, cluster_of)]
    measured = [diff for diff in per_paper if diff is not None]
    counts = (
        f"  B is better on {sum(diff > 0 for diff in measured)} of {len(per_paper)} papers, "
        f"tied on {sum(diff == 0 for diff in measured)}, worse on {sum(diff < 0 for diff in measured)}"
    )
    if len(measured) < len(per_paper):
        counts += f", no value on {len(per_paper) - len(measured)}"
    left_out = leave_one_out(run_a["rows"], run_b["rows"], metric, cluster_of, BOOTSTRAP_B, BOOTSTRAP_SEED)
    diffs = [entry["diff"] for entry in left_out if entry["diff"] is not None]
    spread = (
        f"  With one paper left out, B - A ranges from {_signed(min(diffs))} to {_signed(max(diffs))} pp."
        if diffs
        else "  With one paper left out, B - A has no value."
    )
    full_verdict = verdict(full, gap)
    holds = sum(verdict(entry, gap) == full_verdict for entry in left_out)
    lines = ["", title, counts + ".", spread, f'  The verdict "{full_verdict}" holds in {holds} of {len(left_out)}.']
    if not show_each:
        return lines, []
    header = ["left out", "B - A", "95% CI", "verdict"]
    rows = [
        [entry["cluster"], _signed_points(entry["diff"]), _signed_interval(entry), _verdict_cell(entry, gap)]
        for entry in left_out
    ]
    notes = [
        note for entry in left_out for note in _skipped_notes(f"without {entry['cluster']}", {PRIMARY_METRIC: entry})
    ]
    return [*lines, "", *_table(header, rows)], notes


def aa_report(dir_x: Path, dir_x2: Path, data_dir: Path) -> str:
    """The --aa table: how far apart two runs with identical configs landed on each headline metric (D20).

    That gap is the noise floor. A difference between two versions that is not larger reads as no clear difference.
    """
    paper_of = _paper_ids(data_dir)
    x, x2 = load_scored(dir_x, paper_of), load_scored(dir_x2, paper_of)
    if x["split"] != x2["split"]:
        raise SystemExit(
            f"the A/A runs must be on one split, but {x['name']} is on {x['split']} and {x2['name']} on {x2['split']}"
        )
    results = paired_metrics(x["rows"], x2["rows"], paper_of)
    header = ["metric", x["name"], x2["name"], "X2 - X", "95% CI", "A/A gap"]
    rows = [[*_diff_cells(name, result), _points(_gap(result))] for name, result in results.items()]
    intro = _pair_intro(f"A/A: {x2['name']} minus {x['name']}", x["split"], results)
    warning = _aa_warning(x, x2)
    warnings = _data_warnings(data_dir, [x, x2]) + ([warning] if warning else [])
    notes = _notes(_skipped_notes("X2 - X", results))
    return "\n".join(
        [intro, CI_NOTE_PAIRED, "", *_table(header, rows), *notes, *silver_lines(x["split"]), *_loud(warnings)]
    )


def load_scored(run_dir: Path, paper_of: dict[str, str]) -> dict:
    """A scored run for --paired and --aa: its folder, name, split, config and headline score rows.

    The headline rows are the rows of the run's split that are not figure-only, the same rows as in by_split.
    """
    summary = _load_summary(run_dir)
    scores_path = run_dir / "scores.jsonl"
    if not scores_path.exists():
        raise SystemExit(f"{run_dir} has no scores.jsonl; score it first with --run {run_dir} --data DIR")
    rows = [row for row in _read_lines(scores_path) if row["split"] == summary["split"] and not row["figure_only"]]
    missing = [row["qid"] for row in rows if row["qid"] not in paper_of]
    if missing:
        raise SystemExit(f"questions.jsonl has no question {', '.join(missing)}; is it the data of {run_dir}?")
    return {
        "dir": run_dir.resolve(),
        "name": summary["run"],
        "split": summary["split"],
        "config": _read_json(run_dir / "config.json"),
        "rows": rows,
    }


def _aa_warning(x: dict, x2: dict) -> str | None:
    """A warning when the two runs of an A/A pair are not two runs of one config, so their gap is not pure noise.

    The runs must differ only in AA_FREE_ARGS: the same run_slice args, model, data, answer code and contexts file
    hash. One folder given twice is no A/A pair at all: its gap is 0 by construction.
    """
    if x["dir"] == x2["dir"]:
        return f"the A/A runs are one folder, {x['dir']}: rerun the config to measure the noise"

    def fields(config: dict) -> dict:
        compared = {key: value for key, value in config["args"].items() if key not in AA_FREE_ARGS}
        compared |= {key: config.get(key) for key in ("model", "data_sha256", "code_sha256")}
        compared["contexts_sha256"] = (config.get("contexts") or {}).get("sha256")
        return compared

    fields_x, fields_x2 = fields(x["config"]), fields(x2["config"])
    differ = sorted(key for key in fields_x.keys() | fields_x2.keys() if fields_x.get(key) != fields_x2.get(key))
    return f"the A/A runs differ in {', '.join(differ)}: their gap is not pure noise" if differ else None


def _aa_coverage_warning(run_a: dict, run_b: dict, x: dict, x2: dict) -> str | None:
    """A warning when the A/A pair contains under 90 % of the questions that A and B share.

    Its gaps then measure the noise on other questions, so they may not fit this comparison.
    """
    shared_ab = _qids(run_a) & _qids(run_b)
    covered = shared_ab & _qids(x) & _qids(x2)
    if not shared_ab or len(covered) >= AA_MIN_SHARED * len(shared_ab):
        return None
    return (
        f"the A/A pair shares only {len(covered)} of the {len(shared_ab)} questions of the A/B pair: "
        "its gaps may not fit this comparison"
    )


def _qids(run: dict) -> set[str]:
    return {row["qid"] for row in run["rows"]}


def _data_warnings(data_dir: Path, runs: list[dict]) -> list[str]:
    """A warning for each run whose data files changed since it ran: its paper ids are read from today's data."""
    fingerprint = data_fingerprint(data_dir)
    names = dict.fromkeys(run["name"] for run in runs if run["config"].get("data_sha256") != fingerprint)
    return [f"the data files changed since run {name}: its papers are read from {data_dir}" for name in names]


def _paper_ids(data_dir: Path) -> dict[str, str]:
    """The paper of each qid, from questions.jsonl. The score rows have no paper id, so it is joined here by qid."""
    return {record["qid"]: record["paper_id"] for record in _read_lines(data_dir / "questions.jsonl")}


def _gap(result: dict) -> float | None:
    """The A/A gap of a metric: the size of the difference between the two runs, whatever its sign."""
    return None if result["diff"] is None else abs(result["diff"])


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
    return "\n".join(lines + silver_lines(summary["split"]) + _loud(summary["warnings"]))


def _source_type_table(by_source_type: dict[str, dict]) -> list[str]:
    rows = [
        [source_type, *(_show(group[name]) for name in SOURCE_TYPE_METRICS)]
        for source_type, group in by_source_type.items()
    ]
    return _table(["source_type", *SOURCE_TYPE_METRICS], rows)


def format_comparison(summaries: list[dict], ci: bool = False) -> str:
    """One row per run with the headline metrics of the run's own split, then the warnings of every run.

    With ci, each metric in CI_METRICS shows its paper-level 95 % interval after the value: "50.0% [31.2, 68.8]".
    """
    header = ["run", "retriever", "k", *(column for column, _ in COMPARE_COLUMNS), "cost $"]
    rows, skipped = [], []
    for summary in summaries:
        metrics = summary["by_split"].get(summary["split"], {})
        intervals = _paper_intervals(summary) if ci else {}
        values = [_show_ci(metrics.get(name), intervals.get(name)) for _, name in COMPARE_COLUMNS]
        cost = "-" if summary["cost_usd"] is None else f"{summary['cost_usd']:.4f}"
        rows.append([summary["run"], summary["retriever"], str(summary["k"]), *values, cost])
        skipped += _skipped_notes(summary["run"], intervals)
    notes = ["", CI_NOTE, *skipped] if ci else []
    warnings = [warning for summary in summaries for warning in summary["warnings"]]
    silver = [summary["split"] in SILVER_SPLITS for summary in summaries]
    if any(silver) and not all(silver):
        # Example: a test run and a test2 run in one table. The reader must not compare their numbers directly.
        warnings = [MIXED_WARNING, *warnings]
    silver_note = [SILVER_NOTE] if any(silver) else []
    return "\n".join(_table(header, rows) + notes + silver_note + _loud(warnings))


def _paper_intervals(summary: dict) -> dict[str, dict]:
    """The paper-level intervals of the run's own split, as {metric: interval}."""
    if "ci_paper" not in summary:
        raise SystemExit(f"run {summary['run']} was scored before intervals existed; score it again with --run")
    return summary["ci_paper"].get(summary["split"], {})


def _pair_intro(label: str, split: str, results: dict[str, dict]) -> str:
    """The first line of a paired table: the two runs, and how many questions and papers they share."""
    first = next(iter(results.values()))
    return (
        f"{label}: {split}, {first['n_rows']} shared headline questions from {first['n_clusters']} papers, "
        f"{first['n_dropped']} dropped (in one run only)"
    )


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Lines of a plain text table, each column as wide as its widest cell."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in [header, *rows]]


def _show(value) -> str:
    """A rate as a percentage, a count as it is, and a missing metric as "-"."""
    if value is None:
        return "-"
    return f"{value:.1%}" if isinstance(value, float) else str(value)


def _show_ci(value, interval: dict | None) -> str:
    """A rate with its interval in percent, as "50.0% [31.2, 68.8]". Without an interval, the value alone.

    A zero-width interval shows the count and the Wilson interval instead, labelled as ignoring the paper
    clustering: "100.0% (14/14) [Wilson 78.5, 100; ignores clustering]".
    """
    if value is None or interval is None or interval["lo"] is None:
        return _show(value)
    wilson = interval.get("wilson")
    if wilson:
        counts = f"({wilson['k']}/{wilson['n']})"
        return f"{_show(value)} {counts} [Wilson {_short(wilson['lo'])}, {_short(wilson['hi'])}; ignores clustering]"
    return f"{_show(value)} [{100 * interval['lo']:.1f}, {100 * interval['hi']:.1f}]"


def _short(rate: float) -> str:
    """A rate in percent with at most one decimal and no trailing ".0": 0.785 gives "78.5", 1.0 gives "100"."""
    return f"{round(100 * rate, 1):g}"


def _verdict_cell(result: dict, gap: float | None) -> str:
    """The verdict, marked "(no A/A gap)" when no A/A gap was checked, so it never passes for a full D20 verdict."""
    text = verdict(result, gap)
    return text if gap is not None or text == "not measurable" else f"{text} (no A/A gap)"


def _skipped_notes(label: str, results: dict[str, dict]) -> list[str]:
    """A note for each interval that skipped resamples where its metric had no value (bootstrap.py, step 4).

    A metric with no value on all rows skips every resample, and its cell already shows "-", so it gets no note.
    """
    return [
        f"note: {label}, {name}: {result['n_skipped']} of {BOOTSTRAP_B} resamples had no value and were skipped"
        for name, result in results.items()
        if result["n_skipped"] and result.get("point", result.get("diff")) is not None
    ]


def _notes(notes: list[str]) -> list[str]:
    return ["", *notes] if notes else []


def _diff_cells(name: str, result: dict) -> list[str]:
    """The first cells of a paired row: the metric, its value in each run, the difference and its interval."""
    return [name, _show(result["a"]), _show(result["b"]), _signed_points(result["diff"]), _signed_interval(result)]


def _signed_points(diff: float | None) -> str:
    """A difference of two rates in percentage points, with its sign: 0.306 gives "+30.6 pp"."""
    return "-" if diff is None else f"{_signed(diff)} pp"


def _signed_interval(result: dict) -> str:
    """The interval of a difference in percentage points: "[+20.1, +40.2]"."""
    return "-" if result["lo"] is None else f"[{_signed(result['lo'])}, {_signed(result['hi'])}]"


def _signed(value: float) -> str:
    # Rounding first, then adding 0.0, turns a tiny negative value such as -1e-17 into 0.0, so it prints "+0.0", not
    # "-0.0".
    return f"{round(100 * value, 1) + 0.0:+.1f}"


def _points(value: float | None) -> str:
    """A size in percentage points, without a sign: 0.018 gives "1.8 pp"."""
    return "-" if value is None else f"{100 * value:.1f} pp"


def _loud(warnings: list[str]) -> list[str]:
    return ["", *(f"!!! WARNING: {warning} !!!" for warning in warnings)] if warnings else []


# --- Files ---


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
