"""The retrieval v2 sweep: search every dev question with each row of a grid, and measure retrieval only. No API call.

    uv run python -m alloy_rag.sweep --data DIR --split dev --contexts PATH --cache-dir DIR --device {cpu,mps}
        --grid default --out runs/sweep-dev [--rows R0,R1]

Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md), so --split test is refused. Each row
is one V2Settings and a k (10, or 20 for S3-ctrl), over section chunks. The rows that index contexts get the chunks
with the contexts of --contexts; the rows with context_in=none get the chunks without any context.

The rows' results come from sweep_metrics.py, which also explains every metric. In short: hit@k and value@k are
the scorer's own (scoring.py), plus MRR@10, hit@ctx and value@ctx over the whole returned list, and the mean chunks
and index tokens per headline question. Every row is compared with R1, and ALL-free also with R0: the questions whose
hit@ctx is won and lost, and paired paper-level bootstraps (B = 2000, seed 0). Dev has only 6 papers, so these
intervals are wide.

--grid best has two rows, R1 and BEST. BEST keeps the switches that won on dev without losing a question, so it was
picked from the dev sweep, and its dev numbers are optimistic.

Writes into --out: sweep.json (settings, device, models, truncation counts, seconds, metrics, comparisons and the
scores of every question), sweep.md (one table in grid order, never sorted best-first), and retrieved/<row>.jsonl
(qid, chunk ids, scores). sweep.json is rewritten after each row, so a crash keeps the finished rows. A rerun skips a
row only when its settings, k, device, contexts file, data hash and code hash all match what sweep.json recorded.
A row of an earlier call that no longer fits (other data, code, device or contexts file, or other settings in the
grid) is dropped from sweep.json, and its retrieved file is deleted. So a call on newer code empties a folder of
older rows before it computes them again. One --out folder holds one grid: a call with another --grid is refused, so
a run of the best grid can never drop the rows of a folder that holds the default grid.
"""

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from alloy_rag.retrieval_v2 import DEV_ONLY, V2Settings
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.splits import SPLITS
from alloy_rag.sweep_metrics import BOOTSTRAP_B, BOOTSTRAP_SEED, COMPARED_METRICS, compare, load_inputs, run_row

K = 10
# Every row is compared with R1, today's hybrid row with contexts. ALL-free uses no paid context at all, so it is also
# compared with R0, today's hybrid row without contexts.
BASELINE = "R1"
EXTRA_BASELINES = {"ALL-free": ("R0",)}
# The modules whose code decides a row's stored results: its chunks and questions, its retrieved lists and its
# metrics. When any of them changes, a finished row is run again. This file is not in the list: it only picks the rows,
# writes the files and formats the report, and the report is written again on every call. run_slice.py is in it
# because the sweep reads the contexts and the questions with its add_contexts and load_questions. Paths are relative
# to src/alloy_rag.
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
    "sweep_metrics.py",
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
    # BEST was picked from the dev sweep (runs/sweep-dev): it keeps the three switches that improved hit@ctx over R1
    # without losing a single question (S1b, S3 and S6), and leaves every other switch at its default. Because it was
    # chosen by looking at dev numbers, its dev numbers are optimistic ("tuned on dev, optimistic").
    "best": [
        _row("R1", ""),
        _row("BEST", "embedder=large,neighbours=1,query_expansion=1"),
    ],
    # The grid of analysis/EXPLORATORY-sentences.md (2026-11-30): sentence entries on top of R1 and of BEST, fixed in
    # that file before any of its numbers existed.
    "sentences": [
        _row("R1", ""),
        _row("S7", "sentences=1"),
        _row("BEST", "embedder=large,neighbours=1,query_expansion=1"),
        _row("BEST-S7", "embedder=large,neighbours=1,query_expansion=1,sentences=1"),
        # Added after the first four rows were seen (analysis/EXPLORATORY-sentences.md, "Addendum").
        _row("S7b", "sentences=bm25"),
        _row("BEST-S7b", "embedder=large,neighbours=1,query_expansion=1,sentences=bm25"),
    ],
}
# A note that sweep.md prints under its title, for the grids that need one.
GRID_NOTES = {
    "best": "BEST was picked from the dev sweep (runs/sweep-dev), so its dev numbers are tuned on dev, optimistic.",
    "sentences": "BEST was picked from the dev sweep (runs/sweep-dev), so its dev numbers are tuned on dev, optimistic.",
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
    parser.add_argument("--split", choices=SPLITS, default="dev", help="dev only: test and test2 are refused")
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
    sweep_path = out_dir / "sweep.json"
    old = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {}
    if old and old.get("grid") != grid:
        raise SystemExit(
            f"{out_dir} holds the {old.get('grid')} grid; run the {grid} grid into another --out folder, so the "
            "finished rows there are never dropped"
        )

    inputs = load_inputs(data_dir, contexts_path if needs_contexts else None, split)
    data_sha, code_sha = data_fingerprint(data_dir), code_fingerprint()
    # The rows of an earlier call that still belong in this table (see _belongs). The others are dropped, and their
    # retrieved files deleted, so the folder never mixes two set-ups.
    contexts_sha = None if inputs.contexts is None else inputs.contexts["sha256"]
    setup = {"data_sha256": data_sha, "code_sha256": code_sha, "device": device, "contexts_sha256": contexts_sha}
    finished = {name: row for name, row in old.get("rows", {}).items() if _belongs(name, row, grid, setup)}
    for name in old.get("rows", {}).keys() - finished.keys():
        (out_dir / "retrieved" / f"{name}.jsonl").unlink(missing_ok=True)
        print(f"{name}: made with another set-up, dropped")
    sweep = {
        "note": "Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md).",
        "papers_note": _papers_note(inputs.questions),
        "grid": grid,
        "split": split,
        "device": device,
        "data": str(data_dir),
        "data_sha256": data_sha,
        "code_sha256": code_sha,
        "contexts": inputs.contexts,
        "cache_dir": None if cache_dir is None else str(cache_dir),
        "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "cluster": "paper", "interval": "percentile 95%"},
        "rows": finished,
        "comparisons": [],
    }
    _write_atomically(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", sweep_path)  # the drops are final
    models: dict[str, object] = {}
    for row in rows:
        uses_contexts = row.settings.context_in != "none"
        stamp = _stamp(row, device, inputs.contexts if uses_contexts else None, data_sha, code_sha)
        if _is_done(finished.get(row.name), stamp, out_dir / "retrieved" / f"{row.name}.jsonl"):
            print(f"{row.name}: done before, skipped")
            continue
        result, lines = run_row(row.settings, row.k, inputs, cache_dir, device, models)
        _write_atomically(_jsonl(lines), out_dir / "retrieved" / f"{row.name}.jsonl")
        sweep["rows"][row.name] = stamp | result
        sweep["rows"] = _in_grid_order(sweep["rows"], grid)
        _write_atomically(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", sweep_path)
        print(_progress(row.name, result))

    paper_of = {question["qid"]: question["paper_id"] for question in inputs.questions}
    sweep["comparisons"] = comparisons(sweep["rows"], paper_of)
    _write_atomically(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", sweep_path)
    _write_atomically(format_markdown(sweep) + "\n", out_dir / "sweep.md")
    return sweep


def _belongs(name: str, row: dict, grid: str, setup: dict) -> bool:
    """Does a row of an earlier call belong in the table of this call?

    It must still be a row of the grid, with the same settings and k there. Its data, code and device must be the
    same as now. A row that used contexts must have used this contexts file; when this call loads none (say, only
    R0 runs), that cannot be checked, and the row is kept.
    """
    grid_row = next((grid_row for grid_row in GRIDS[grid] if grid_row.name == name), None)
    if grid_row is None or (row.get("settings"), row.get("k")) != (grid_row.settings.as_dict(), grid_row.k):
        return False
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


def comparisons(rows: dict[str, dict], paper_of: dict[str, str]) -> list[dict]:
    """Each row against R1, and ALL-free also against R0, for the rows present. R1 is not compared with itself."""
    found = []
    for name, row in rows.items():
        baselines = [BASELINE, *EXTRA_BASELINES.get(name, ())]
        for baseline in baselines:
            if baseline in rows and baseline != name:
                found.append({"row": name, "baseline": baseline} | compare(rows[baseline], row, paper_of))
    return found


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
    lines += [f"Device: {sweep['device']}. R0 and R1 are recomputed on this device; the paid rows ran on CPU.", ""]
    if sweep["grid"] in GRID_NOTES:
        lines += [GRID_NOTES[sweep["grid"]], ""]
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
        "- chunks and tokens: means per headline question; tokens are the BM25 tokens of each chunk's full text.",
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
