"""Score a saved run, print several scored runs side by side, or compare two runs question by question.

    uv run python -m alloy_rag.score --run runs/<run_id> --data data
    uv run python -m alloy_rag.score --compare runs/a runs/b ... [--ci]
    uv run python -m alloy_rag.score --paired runs/a runs/b [--aa runs/x runs/x2] --data data
    uv run python -m alloy_rag.score --aa runs/x runs/x2 --data data

--run reads the run's config.json, answers.jsonl and cost.json, the corpus and data/questions.jsonl. It writes
scores.jsonl (one line per question) and summary.json into the run folder, and prints the run's table. summary.json
also holds 95 % intervals for the headline metrics (D19): ci_paper resamples papers and is the one to report;
ci_question resamples single questions and is kept only for comparison. bootstrap.py explains the method.
--compare reads the summary.json of each run and prints one row per run. With --ci, each headline metric shows its
paper-level interval, as in "50.0% [31.2, 68.8]".
--paired reads the scores.jsonl of two scored runs and prints, for each headline metric, the difference B minus A on
the questions both runs answered, its paired 95 % interval and a verdict. --aa names two runs with identical configs
(D20): on its own it prints how far apart they landed, the noise floor; with --paired, a difference must be larger
than that gap to count as a clear difference. Both read the paper of each question from --data.

D12: a closed-book run (no retriever, or k = 0) that is right on more than 15 % of the answerable dev questions
prints a loud warning. The model may have memorized these papers, and then the retrieval rows prove little.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from alloy_rag.bootstrap import cluster_bootstrap, paired_bootstrap, verdict
from alloy_rag.chunking import Chunk, load_corpus

# The hash of questions.jsonl and the papers that run_slice records in config.json, to check a run's data.
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.scoring import locate_gold_chunks, score_answer, summarize, summarize_by_source_type, summary_metrics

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
# D19: the headline metrics that get 95 % intervals and paired comparisons, in print order.
CI_METRICS = ["accuracy", "hit@10", "wrong_state_rate", "abstention_accuracy", "citation_ok_rate"]
# D19: 2000 resamples from a fixed seed, so scoring the same run again gives the same intervals.
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
CI_SETTINGS = {"level": 0.95, "B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "interval": "percentile"}
CI_NOTE = (
    f"95% intervals in brackets: paper-level cluster bootstrap, B = {BOOTSTRAP_B}, seed {BOOTSTRAP_SEED}. "
    "Question-level intervals are in summary.json, for comparison only."
)
CI_NOTE_PAIRED = (
    f"95% intervals: paired paper-level bootstrap, B = {BOOTSTRAP_B}, seed {BOOTSTRAP_SEED}, drawing the same papers "
    "for both runs. Differences are in percentage points (pp)."
)
# The config.json args that may differ between the two runs of an A/A pair: the run's name and the folders.
AA_FREE_ARGS = {"run_id", "runs_dir", "data", "cache_dir"}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compare:
        print(format_comparison([_load_summary(run_dir) for run_dir in args.compare], ci=args.ci))
    elif args.paired:
        print(paired_report(*args.paired, args.aa, args.data))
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
    parser.add_argument("--data", type=Path, help="folder with papers/ and questions.jsonl, for --run, --paired, --aa")
    args = parser.parse_args(argv)
    if not (args.run or args.compare or args.paired or args.aa):
        parser.error("one of --run, --compare, --paired or --aa is needed")
    if args.aa and (args.run or args.compare):
        parser.error("--aa goes alone or with --paired")
    if args.ci and not args.compare:
        parser.error("--ci goes with --compare")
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

    summary = run_summary(run_dir, config, scored, {qid: question["paper_id"] for qid, question in questions.items()})
    if config.get("data_sha256") != data_fingerprint(data_dir):
        summary["warnings"].append(f"the data files changed since run {summary['run']}: scores may not match it")
    _write_lines(scored, run_dir / "scores.jsonl")
    _write_json(summary, run_dir / "summary.json")
    return summary


def run_summary(run_dir: Path, config: dict, scored: list[dict], paper_of: dict[str, str]) -> dict:
    """The summary.json of one run: what the run was, its metrics, their intervals, and any warnings.

    by_split holds the headline numbers. Spec §7.2: a value that only a plot shows can't be read by a text-only
    system, so figure-only questions are never in the headline. They get their own block, figure_only, by split.
    by_source_type keeps every question, so figure-only questions also show there as "figure".
    ci_paper and ci_question hold the 95 % intervals of the headline metrics, from the headline rows only.
    paper_of gives the paper of each qid, from questions.jsonl.
    """
    retriever = run_retriever(config)
    cost_path = run_dir / "cost.json"
    headline = [row for row in scored if not row["figure_only"]]
    summary = {
        "run": run_dir.name,
        "retriever": retriever,
        "k": config["args"]["k"],
        "split": config["args"]["split"],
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
        intervals[split] = {
            name: cluster_bootstrap(rows, headline_metric(name), cluster_of, BOOTSTRAP_B, BOOTSTRAP_SEED)
            for name in CI_METRICS
        }
    return intervals


def paired_metrics(rows_a: list[dict], rows_b: list[dict], paper_of: dict[str, str]) -> dict[str, dict]:
    """B minus A for each CI_METRICS metric, with its paired interval from resampling papers, as {metric: result}."""
    return {
        name: paired_bootstrap(
            rows_a, rows_b, headline_metric(name), lambda row: paper_of[row["qid"]], BOOTSTRAP_B, BOOTSTRAP_SEED
        )
        for name in CI_METRICS
    }


def paired_report(dir_a: Path, dir_b: Path, aa_dirs: list[Path] | None, data_dir: Path) -> str:
    """The --paired table: for each headline metric, B minus A, its paired 95 % interval and a verdict.

    With an A/A pair, a difference must also be larger than the A/A gap of its metric to be clear (D20).
    """
    paper_of = _paper_ids(data_dir)
    run_a, run_b = load_scored(dir_a, paper_of), load_scored(dir_b, paper_of)
    if run_a["split"] != run_b["split"]:
        raise SystemExit(f"{run_a['name']} is on {run_a['split']} and {run_b['name']} on {run_b['split']}")
    results = paired_metrics(run_a["rows"], run_b["rows"], paper_of)
    runs, aa_warning = [run_a, run_b], None
    if aa_dirs:
        x, x2 = load_scored(aa_dirs[0], paper_of), load_scored(aa_dirs[1], paper_of)
        runs, aa_warning = [*runs, x, x2], _aa_warning(x, x2)
        gaps = {name: _gap(result) for name, result in paired_metrics(x["rows"], x2["rows"], paper_of).items()}
        gap_note = f"A/A gap: how far apart {x['name']} and {x2['name']} landed. A clear difference must be larger."
    else:
        gaps = dict.fromkeys(CI_METRICS)
        gap_note = "No A/A pair given: the verdict reads only the interval."

    header = ["metric", run_a["name"], run_b["name"], "B - A", "95% CI", "A/A gap", "verdict"]
    rows = [
        [*_diff_cells(name, result), _points(gaps[name]), verdict(result, gaps[name])]
        for name, result in results.items()
    ]
    intro = _pair_intro(f"{run_b['name']} (B) minus {run_a['name']} (A)", run_a["split"], results)
    warnings = _data_warnings(data_dir, runs) + ([aa_warning] if aa_warning else [])
    return "\n".join([intro, CI_NOTE_PAIRED, gap_note, "", *_table(header, rows), *_loud(warnings)])


def aa_report(dir_x: Path, dir_x2: Path, data_dir: Path) -> str:
    """The --aa table: how far apart two runs with identical configs landed on each headline metric (D20).

    That gap is the noise floor. A difference between two versions that is not larger reads as no clear difference.
    """
    paper_of = _paper_ids(data_dir)
    x, x2 = load_scored(dir_x, paper_of), load_scored(dir_x2, paper_of)
    results = paired_metrics(x["rows"], x2["rows"], paper_of)
    header = ["metric", x["name"], x2["name"], "X2 - X", "95% CI", "A/A gap"]
    rows = [[*_diff_cells(name, result), _points(_gap(result))] for name, result in results.items()]
    intro = _pair_intro(f"A/A: {x2['name']} minus {x['name']}", x["split"], results)
    warning = _aa_warning(x, x2)
    warnings = _data_warnings(data_dir, [x, x2]) + ([warning] if warning else [])
    return "\n".join([intro, CI_NOTE_PAIRED, "", *_table(header, rows), *_loud(warnings)])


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

    The runs must differ only in AA_FREE_ARGS: the same run_slice args, model, data and answer code. One folder
    given twice is no A/A pair at all: its gap is 0 by construction.
    """
    if x["dir"] == x2["dir"]:
        return f"the A/A runs are one folder, {x['dir']}: rerun the config to measure the noise"

    def fields(config: dict) -> dict:
        args = {key: value for key, value in config["args"].items() if key not in AA_FREE_ARGS}
        return args | {key: config.get(key) for key in ("model", "data_sha256", "code_sha256")}

    fields_x, fields_x2 = fields(x["config"]), fields(x2["config"])
    differ = sorted(key for key in fields_x.keys() | fields_x2.keys() if fields_x.get(key) != fields_x2.get(key))
    return f"the A/A runs differ in {', '.join(differ)}: their gap is not pure noise" if differ else None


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
    return "\n".join(lines + _loud(summary["warnings"]))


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
    rows = []
    for summary in summaries:
        metrics = summary["by_split"].get(summary["split"], {})
        intervals = _paper_intervals(summary) if ci else {}
        values = [_show_ci(metrics.get(name), intervals.get(name)) for _, name in COMPARE_COLUMNS]
        cost = "-" if summary["cost_usd"] is None else f"{summary['cost_usd']:.4f}"
        rows.append([summary["run"], summary["retriever"], str(summary["k"]), *values, cost])
    notes = ["", CI_NOTE] if ci else []
    warnings = [warning for summary in summaries for warning in summary["warnings"]]
    return "\n".join(_table(header, rows) + notes + _loud(warnings))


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
    """A rate with its interval in percent, as "50.0% [31.2, 68.8]". Without an interval, the value alone."""
    if value is None or interval is None or interval["lo"] is None:
        return _show(value)
    return f"{_show(value)} [{100 * interval['lo']:.1f}, {100 * interval['hi']:.1f}]"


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
