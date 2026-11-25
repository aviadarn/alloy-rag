"""The retrieval v2 sweep: search every dev question with each row of a grid, and measure retrieval only. No API call.

    uv run python -m alloy_rag.sweep --data DIR --split dev --contexts PATH --cache-dir DIR --device {cpu,mps}
        --grid default --out runs/sweep-dev [--rows R0,R1]

Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md), so --split test is refused. Each row
is one V2Settings and a k (10, or 20 for S3-ctrl), over section chunks. The rows that index contexts get the chunks
with the contexts of --contexts; the rows with context_in=none get the chunks without any context.

The metrics use the scorer's own rules, so they mean what score.py means (scoring.py explains them):

- Every dev question is searched, but the metrics cover only the headline questions: figure-only questions are left
  out. hit@k (and MRR, hit@ctx) need a located gold chunk, and value@k (and value@ctx) an answerable question.
- hit@1, hit@5, hit@10 and value@1, value@5, value@10, from scoring.score_answer and scoring.summary_metrics.
- MRR@10: 1 / the rank of the first gold chunk in the top 10, or 0 when none is there, averaged over the questions.
  Example: gold first at rank 4 gives 0.25 for that question.
- hit@ctx and value@ctx: the same checks over the whole returned list, which is longer than 10 only for S3 (k + 10),
  S3-ctrl (k = 20) and the ALL rows.
- The mean number of chunks returned, and the mean number of index tokens per question: the BM25 tokens
  (tokenize.py) of each returned chunk's full text, header, context and body. They show how much text a row hands on.
- Against R1, and for ALL-free also against R0: the questions whose hit@ctx is won and lost, and the paired
  paper-level bootstrap of the difference (bootstrap.paired_bootstrap, B = 2000, seed 0) for hit@ctx, hit@10 and
  value@ctx. Dev has only 6 papers, so these intervals are wide.

Writes into --out: sweep.json (settings, device, models, truncation counts, seconds, metrics, comparisons and the
scores of every question), sweep.md (one table in grid order, never sorted best-first), and retrieved/<row>.jsonl
(qid, chunk ids, scores). sweep.json is rewritten after each row, so a crash keeps the finished rows. A rerun skips a
row only when its settings, k, device, contexts file, data hash and code hash all match what sweep.json recorded.
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from alloy_rag.bootstrap import paired_bootstrap
from alloy_rag.chunking import Chunk, load_corpus
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retrieval import RERANK_MODEL
from alloy_rag.retrieval_v2 import DEV_ONLY, V2Retriever, V2Settings
from alloy_rag.run_slice import add_contexts, data_fingerprint, load_questions
from alloy_rag.scoring import _value_in_chunks, score_answer, summary_metrics
from alloy_rag.tokenize import tokenize

K = 10
# MRR looks for the first gold chunk in the top 10 only, like hit@10.
MRR_DEPTH = 10
# Every row is compared with R1, today's hybrid row with contexts. ALL-free uses no paid context at all, so it is also
# compared with R0, today's hybrid row without contexts.
BASELINE = "R1"
EXTRA_BASELINES = {"ALL-free": ("R0",)}
# The paired comparisons: B = 2000 resamples of the papers, seed 0, as in score.py (D19).
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
COMPARED_METRICS = {"hit@ctx": "hit_ctx", "hit@10": "hit10", "value@ctx": "value_ctx"}
# The modules whose code decides a row's stored results: its retrieved chunks and its metrics. When any of them
# changes, a finished row is run again. Paths are relative to src/alloy_rag.
CODE_FILES = (
    "chunking.py",
    "contextualize.py",
    "gold_chunks.py",
    "retrieval.py",
    "retrieval_v2.py",
    "query_expansion.py",
    "tokenize.py",
    "scoring.py",
    "run_slice.py",
    "sweep.py",
    "data/compositions.py",
    "data/aliases.py",
)


@dataclass(frozen=True)
class GridRow:
    name: str
    settings: V2Settings
    k: int = K


def _row(name: str, settings: str, k: int = K) -> GridRow:
    return GridRow(name, V2Settings.parse(settings), k)


# The grid of analysis/EXPLORATORY-retrieval-v2.md. R0 and R1 are the two paid rows; every S row is R1 plus one
# switch. The ALL rows were fixed in that file before any result existed.
ALL_SWITCHES = "context_in=bm25,neighbours=1,fusion=rerank_union,table_rows=1,query_expansion=1"
GRIDS: dict[str, list[GridRow]] = {
    "default": [
        _row("R0", "context_in=none"),
        _row("R1", ""),
        _row("S1a", "embedder=base"),
        _row("S1b", "embedder=large"),
        _row("S2", "context_in=bm25"),
        _row("S3", "neighbours=1"),
        _row("S3-ctrl", "", k=20),
        _row("S4a", "fusion=slots"),
        _row("S4b", "fusion=rerank_union"),
        _row("S4c", "fusion=rerank_rrf"),
        _row("S5", "table_rows=1"),
        _row("S6", "query_expansion=1"),
        _row("ALL-large", "embedder=large," + ALL_SWITCHES),
        _row("ALL-base", "embedder=base," + ALL_SWITCHES),
        _row("ALL-free", "embedder=large," + ALL_SWITCHES.replace("context_in=bm25", "context_in=none")),
    ],
}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    sweep = run_sweep(
        data_dir=args.data,
        contexts_path=args.contexts,
        cache_dir=args.cache_dir or args.data / "cache" / "embeddings",
        device=args.device,
        out_dir=args.out,
        grid=args.grid,
        row_names=args.rows,
    )
    print(format_markdown(sweep))
    print(f"\n{sweep['papers_note']}")
    print(f"written to {args.out}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with papers/ and questions.jsonl")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="dev only: test is refused")
    parser.add_argument("--contexts", type=Path, default=None, help="the contexts file, for the rows that index it")
    parser.add_argument("--cache-dir", type=Path, default=None, help="default <data>/cache/embeddings")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="where the models run")
    parser.add_argument("--grid", choices=list(GRIDS), default="default")
    parser.add_argument("--out", type=Path, required=True, help="the sweep folder, such as runs/sweep-dev")
    parser.add_argument("--rows", default=None, help="only these rows of the grid, such as R0,R1")
    args = parser.parse_args(argv)
    if args.split != "dev":
        parser.error(DEV_ONLY)
    if args.rows is not None:
        args.rows = [name.strip() for name in args.rows.split(",") if name.strip()]
        unknown = [name for name in args.rows if name not in {row.name for row in GRIDS[args.grid]}]
        if unknown:
            parser.error(f"unknown row {', '.join(unknown)}; the {args.grid} grid has {_names(GRIDS[args.grid])}")
    return args


def _names(rows: list[GridRow]) -> str:
    return ", ".join(row.name for row in rows)


def run_sweep(
    data_dir: Path,
    contexts_path: Path | None,
    cache_dir: Path | None,
    device: str,
    out_dir: Path,
    grid: str = "default",
    row_names: list[str] | None = None,
    split: str = "dev",
) -> dict:
    """Run the rows of the grid that are not done yet, then write sweep.json and sweep.md. Returns sweep.json.

    row_names picks rows of the grid (all of them when None). The rows run in grid order. Each embedding model and
    the cross-encoder are loaded once, by the first row that needs them, and handed on to every later row.
    """
    if split != "dev":
        raise SystemExit(DEV_ONLY)
    rows = [row for row in GRIDS[grid] if row_names is None or row.name in row_names]
    needs_contexts = [row.name for row in rows if row.settings.context_in != "none"]
    if needs_contexts and contexts_path is None:
        raise SystemExit(f"rows {', '.join(needs_contexts)} index the chunk contexts; give them with --contexts PATH")

    plain = load_corpus(data_dir, "section")
    with_context, contexts_record = (None, None)
    if needs_contexts:
        with_context, contexts_record = add_contexts(plain, contexts_path)
    questions = load_questions(data_dir / "questions.jsonl", split, None)
    by_paper = chunks_by_paper(plain)
    gold_ids = {question["qid"]: locate_gold_chunks(question, by_paper) for question in questions}
    data_sha, code_sha = data_fingerprint(data_dir), code_fingerprint()

    # The rows of an earlier call that still belong in this table: same data, same code, same device, and the same
    # contexts file for a row that used one. The others are dropped, so one table never mixes two set-ups.
    sweep_path = out_dir / "sweep.json"
    old = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {}
    contexts_sha = None if contexts_record is None else contexts_record["sha256"]
    setup = {"data_sha256": data_sha, "code_sha256": code_sha, "device": device, "contexts_sha256": contexts_sha}
    finished = {name: row for name, row in old.get("rows", {}).items() if _same_setup(row, setup)}
    sweep = {
        "note": "Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md).",
        "papers_note": _papers_note(questions),
        "grid": grid,
        "split": split,
        "device": device,
        "data": str(data_dir),
        "data_sha256": data_sha,
        "code_sha256": code_sha,
        "contexts": contexts_record,
        "cache_dir": None if cache_dir is None else str(cache_dir),
        "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "cluster": "paper", "interval": "percentile 95%"},
        "rows": finished,
        "comparisons": [],
    }
    models: dict[str, object] = {}
    for row in rows:
        chunks = with_context if row.settings.context_in != "none" else plain
        stamp = _stamp(row, device, contexts_record if chunks is with_context else None, data_sha, code_sha)
        if _is_done(finished.get(row.name), stamp, out_dir / "retrieved" / f"{row.name}.jsonl"):
            print(f"{row.name}: done before, skipped")
            continue
        result, lines = run_row(row, chunks, questions, gold_ids, cache_dir, device, models)
        _write_atomically(_jsonl(lines), out_dir / "retrieved" / f"{row.name}.jsonl")
        sweep["rows"][row.name] = stamp | result
        sweep["rows"] = _in_grid_order(sweep["rows"], grid)
        _write_atomically(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", sweep_path)
        print(_progress(row.name, result))

    sweep["rows"] = _in_grid_order(sweep["rows"], grid)
    paper_of = {question["qid"]: question["paper_id"] for question in questions}
    sweep["comparisons"] = comparisons(sweep["rows"], paper_of)
    _write_atomically(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", sweep_path)
    _write_atomically(format_markdown(sweep) + "\n", out_dir / "sweep.md")
    return sweep


def _same_setup(row: dict, setup: dict) -> bool:
    """Does a row of an earlier call belong in the table of this call?

    Its data, code and device must be the same. A row that used contexts must have used this contexts file, but
    when this call loads none (say, only R0 runs), that cannot be checked, and the row is kept.
    """
    if any(row.get(key) != setup[key] for key in ("data_sha256", "code_sha256", "device")):
        return False
    used, now = row.get("contexts_sha256"), setup["contexts_sha256"]
    return used is None or now is None or used == now


def _stamp(row: GridRow, device: str, contexts: dict | None, data_sha: str, code_sha: str) -> dict:
    """What a finished row must match to be skipped on a rerun."""
    return {
        "settings": row.settings.as_dict(),
        "k": row.k,
        "device": device,
        "contexts_sha256": None if contexts is None else contexts["sha256"],
        "data_sha256": data_sha,
        "code_sha256": code_sha,
    }


def _is_done(finished: dict | None, stamp: dict, retrieved_path: Path) -> bool:
    """A row is done when sweep.json has it with the same stamp, and its retrieved file is there."""
    if finished is None or not retrieved_path.exists():
        return False
    return all(finished.get(key) == value for key, value in stamp.items())


def _in_grid_order(rows: dict[str, dict], grid: str) -> dict[str, dict]:
    return {row.name: rows[row.name] for row in GRIDS[grid] if row.name in rows}


def run_row(
    row: GridRow,
    chunks: list[Chunk],
    questions: list[dict],
    gold_ids: dict[str, list[str]],
    cache_dir: Path | None,
    device: str,
    models: dict[str, object],
) -> tuple[dict, list[dict]]:
    """Search every question with one row, and score it. Returns the row's result and its retrieved lines.

    models holds the models loaded so far, by model name. The row takes its models from there, and puts back any it
    had to load, so the next row that needs the same model does not load it again.
    """
    settings = row.settings
    uses_reranker = settings.fusion.startswith("rerank")
    started = time.perf_counter()
    retriever = V2Retriever(
        chunks,
        settings,
        cache_dir=cache_dir,
        device=device,
        encoder=models.get(settings.model_name),
        scorer=models.get(RERANK_MODEL) if uses_reranker else None,
    )
    models[settings.model_name] = retriever.encoder
    if uses_reranker:
        models[RERANK_MODEL] = retriever.scorer
    build_seconds = time.perf_counter() - started

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    token_counts: dict[str, int] = {}
    lines, scores = [], []
    started = time.perf_counter()
    for question in questions:
        results = retriever.search(question["question"], row.k)
        retrieved = [chunk.chunk_id for chunk, _ in results]
        lines.append(
            {
                "qid": question["qid"],
                "retrieved_chunk_ids": retrieved,
                "retrieved_scores": [round(score, 6) for _, score in results],
            }
        )
        scores.append(
            question_scores(question, retrieved, chunks_by_id, gold_ids[question["qid"]], row.k, token_counts)
        )
    search_seconds = time.perf_counter() - started
    result = {
        "label": settings.label(),
        "models": {"embedder": settings.model_name, "reranker": RERANK_MODEL if uses_reranker else None},
        "truncated": {"chunks": retriever.truncated, "rows": retriever.truncated_rows, "row_entries": retriever.n_rows},
        "seconds": {"build": round(build_seconds, 2), "search": round(search_seconds, 2)},
        "metrics": row_metrics(scores),
        "questions": scores,
    }
    return result, lines


def question_scores(
    question: dict,
    retrieved: list[str],
    chunks_by_id: dict[str, Chunk],
    gold_ids: list[str],
    k: int,
    token_counts: dict[str, int] | None = None,
) -> dict:
    """The scores of one question: the scorer's own row (score_answer with run_k = k), plus the sweep's extras.

    The extras are hit_ctx and value_ctx (the hit and value checks over the whole list), rr (1 / the rank of the
    first gold chunk within the top MRR_DEPTH, or 0), first_gold_rank (in the whole list), n_chunks and
    n_index_tokens. They are null where the scorer's own checks are null: hit_ctx and rr without a located gold
    chunk, value_ctx for an unanswerable or figure-only question. token_counts caches the token count of each chunk.
    """
    token_counts = {} if token_counts is None else token_counts
    row = score_answer(question, {"retrieved_chunk_ids": retrieved}, chunks_by_id, gold_ids, run_k=k)
    found = bool(gold_ids)
    first_gold = next((rank for rank, chunk_id in enumerate(retrieved, start=1) if chunk_id in gold_ids), None)
    text_value = question["answerable"] and not question["figure_only"]
    for chunk_id in retrieved:
        if chunk_id not in token_counts:
            token_counts[chunk_id] = len(tokenize(chunks_by_id[chunk_id].index_text))
    return row | {
        "paper_id": question["paper_id"],
        "first_gold_rank": first_gold if found else None,
        "hit_ctx": first_gold is not None if found else None,
        "value_ctx": _value_in_chunks(question, retrieved, chunks_by_id) if text_value else None,
        "rr": (1 / first_gold if first_gold is not None and first_gold <= MRR_DEPTH else 0.0) if found else None,
        "n_chunks": len(retrieved),
        "n_index_tokens": sum(token_counts[chunk_id] for chunk_id in retrieved),
    }


def row_metrics(scores: list[dict]) -> dict:
    """The metrics of one row, over its headline questions (not figure-only), as the scorer counts them.

    hit@k and value@k come from scoring.summary_metrics itself. The others are means over the questions where their
    field is set (rate). n_hit and n_value are the numbers of questions behind hit@k and value@k.
    """
    headline = [row for row in scores if not row["figure_only"]]
    summary = summary_metrics(headline)
    return {
        "n_questions": len(scores),
        "n_headline": len(headline),
        "n_hit": sum(row["hit_ctx"] is not None for row in headline),
        "n_value": sum(row["value_ctx"] is not None for row in headline),
        **{name: summary[name] for name in ("hit@1", "hit@5", "hit@10", "value@1", "value@5", "value@10")},
        "mrr@10": rate(headline, "rr"),
        "hit@ctx": rate(headline, "hit_ctx"),
        "value@ctx": rate(headline, "value_ctx"),
        "mean_chunks": rate(headline, "n_chunks"),
        "mean_index_tokens": rate(headline, "n_index_tokens"),
    }


def rate(rows: list[dict], field: str) -> float | None:
    """The mean of a field over the rows where it is set. For a true/false field, that is the share that is true."""
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def comparisons(rows: dict[str, dict], paper_of: dict[str, str]) -> list[dict]:
    """Each row against R1, and ALL-free also against R0, for the rows present. R1 is not compared with itself."""
    found = []
    for name, row in rows.items():
        baselines = [BASELINE, *EXTRA_BASELINES.get(name, ())]
        for baseline in baselines:
            if baseline in rows and baseline != name:
                found.append({"row": name, "baseline": baseline} | compare(rows[baseline], row, paper_of))
    return found


def compare(baseline: dict, row: dict, paper_of: dict[str, str]) -> dict:
    """The row minus the baseline, on the headline questions: hit@ctx wins and losses, and paired intervals.

    A win is a question whose hit@ctx is false in the baseline and true in the row; a loss is the other way round.
    Each COMPARED_METRICS metric gets bootstrap.paired_bootstrap, resampling papers (B = 2000, seed 0).
    """
    rows_a = [score for score in baseline["questions"] if not score["figure_only"]]
    rows_b = [score for score in row["questions"] if not score["figure_only"]]
    by_qid_a = {score["qid"]: score for score in rows_a}
    wins, losses = [], []
    for score in rows_b:
        before, after = by_qid_a.get(score["qid"], {}).get("hit_ctx"), score["hit_ctx"]
        if before is False and after is True:
            wins.append(score["qid"])
        elif before is True and after is False:
            losses.append(score["qid"])
    paired = {
        name: paired_bootstrap(
            rows_a,
            rows_b,
            lambda rows, field=field: rate(rows, field),
            lambda score: paper_of[score["qid"]],
            BOOTSTRAP_B,
            BOOTSTRAP_SEED,
        )
        for name, field in COMPARED_METRICS.items()
    }
    return {"wins": wins, "losses": losses, "paired": paired}


def code_fingerprint(package: Path | None = None) -> str:
    """A short hash of the CODE_FILES modules. `package` is the src/alloy_rag folder; tests pass a copy."""
    package = package or Path(__file__).parent
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode())
        digest.update((package / name).read_bytes())
    return digest.hexdigest()[:16]


def _papers_note(questions: list[dict]) -> str:
    """The warning about the width of the intervals, such as "6 dev papers: intervals are wide"."""
    return f"{len({question['paper_id'] for question in questions})} dev papers: intervals are wide"


# --- the report ---

TABLE_METRICS = [
    ("hit@1", "hit@1"),
    ("hit@5", "hit@5"),
    ("hit@10", "hit@10"),
    ("value@1", "value@1"),
    ("value@5", "value@5"),
    ("value@10", "value@10"),
    ("MRR@10", "mrr@10"),
    ("hit@ctx", "hit@ctx"),
    ("value@ctx", "value@ctx"),
]


def format_markdown(sweep: dict) -> str:
    """sweep.md: one table with the rows in grid order (never sorted best-first), then the comparisons and notes."""
    by_row = {(item["row"], item["baseline"]): item for item in sweep["comparisons"]}
    header = [
        "row",
        "settings",
        "k",
        *(label for label, _ in TABLE_METRICS),
        "chunks",
        "tokens",
        f"Δhit@ctx vs {BASELINE} [95% CI]",
        "won/lost",
        "seconds",
    ]
    lines = ["# Retrieval v2 sweep (exploratory, dev only)", "", f"{sweep['note']} {sweep['papers_note']}.", ""]
    lines += [_md_row(header), _md_row(["---"] * len(header))]
    for name, row in sweep["rows"].items():
        metrics = row["metrics"]
        versus = by_row.get((name, BASELINE))
        seconds = row["seconds"]["build"] + row["seconds"]["search"]
        lines.append(
            _md_row(
                [
                    name,
                    row["label"],
                    str(row["k"]),
                    *(_percent(metrics[key]) if key != "mrr@10" else _number(metrics[key]) for _, key in TABLE_METRICS),
                    _number(metrics["mean_chunks"], 1),
                    _number(metrics["mean_index_tokens"], 0),
                    _difference(versus, "hit@ctx"),
                    f"{len(versus['wins'])}/{len(versus['losses'])}" if versus else "-",
                    f"{seconds:.0f}",
                ]
            )
        )
    lines += ["", "## hit@ctx questions won and lost", ""]
    for item in sweep["comparisons"]:
        paired = ", ".join(f"{metric} {_difference(item, metric)}" for metric in COMPARED_METRICS)
        lines.append(f"- {item['row']} vs {item['baseline']}: {paired}")
        lines.append(f"  - won: {', '.join(item['wins']) or '-'}")
        lines.append(f"  - lost: {', '.join(item['losses']) or '-'}")
    any_row = next(iter(sweep["rows"].values()), None)
    lines += ["", "## Notes", ""]
    if any_row:
        counts = any_row["metrics"]
        lines.append(
            f"- {counts['n_questions']} dev questions searched; {counts['n_headline']} in the headline (figure-only "
            f"left out). hit@k, MRR and hit@ctx cover the {counts['n_hit']} with a located gold chunk; value@k and "
            f"value@ctx the {counts['n_value']} answerable ones."
        )
    lines += [
        "- MRR@10: 1 / rank of the first gold chunk in the top 10, else 0.",
        "- chunks and tokens: means per question; tokens are the BM25 tokens of each chunk's full text.",
        f"- Intervals: paired paper-level bootstrap, B = {BOOTSTRAP_B}, seed {BOOTSTRAP_SEED}, in percentage points.",
        f"- {sweep['papers_note']}.",
        "- Any best-of combination picked from this table is tuned on dev and optimistic.",
    ]
    return "\n".join(lines)


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def _number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _difference(item: dict | None, metric: str) -> str:
    """A paired difference in percentage points with its interval: "+4.0 [+1.0, +8.1]"."""
    if item is None:
        return "-"
    result = item["paired"][metric]
    if result["diff"] is None:
        return "-"
    interval = "" if result["lo"] is None else f" [{_signed(result['lo'])}, {_signed(result['hi'])}]"
    return f"{_signed(result['diff'])}{interval}"


def _signed(value: float) -> str:
    # Rounding first, then adding 0.0, prints a tiny negative value such as -1e-17 as "+0.0", not "-0.0".
    return f"{round(100 * value, 1) + 0.0:+.1f}"


def _progress(name: str, result: dict) -> str:
    metrics, seconds = result["metrics"], result["seconds"]
    return (
        f"{name}: built in {seconds['build']:.1f} s, searched in {seconds['search']:.1f} s; "
        f"hit@10 {_percent(metrics['hit@10'])}%, hit@ctx {_percent(metrics['hit@ctx'])}%"
    )


def _jsonl(lines: list[dict]) -> str:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)


def _write_atomically(text: str, path: Path) -> None:
    """Write to a temporary file in the same folder, then rename it into place, so a crash leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as f:
        try:
            f.write(text)
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


if __name__ == "__main__":
    main()
