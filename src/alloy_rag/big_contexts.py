"""Write the chunk contexts of the larger corpus: the same calls as contextualize.py, several papers at a time.

    uv run python -m alloy_rag.big_contexts --big data-big --published data/cache/contexts/<file>.jsonl \
        --token-counts data-big/token_counts.json --out data-big/contexts.jsonl --budget-usd 20

The published papers keep their contexts: their lines are copied in first. Each other chunk gets one call with the
same model, prompt and settings (contextualize.context_for_chunk). The chunks of one paper go one after the other, so
the cached paper is read from the cache, and the papers go in parallel.

Claude Haiku 5.5 costs 5 times more when a prompt is over 100,000 tokens, and every call holds the whole paper. So a
paper with such a prompt is left out: --token-counts gives [paper tokens, largest prompt] of each paper, counted with
the free token counting endpoint. The papers left out are the ones the test run leaves out of every corpus.

--budget-usd is a hard stop on the cost of the whole output file, earlier runs included. A worker checks it before
each call, so the run can pass it by at most one call per worker. A rerun asks only for the chunks without an answer.
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from alloy_rag.chunking import Chunk, load_corpus
from alloy_rag.contextualize import MODEL, _paper_text, _read_rows, context_for_chunk, cost_usd

LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_FACTOR = 5
WORKERS = 12


def left_out(token_counts: dict[str, list[int]]) -> set[str]:
    """The papers with a prompt in the long-prompt price tier."""
    return {paper for paper, (_, largest) in token_counts.items() if largest > LONG_PROMPT_TOKENS}


def row_usd(row: dict) -> float:
    """What one call cost. The price tier depends on all the input tokens of the call, cached ones included."""
    tokens = [
        row[key] for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    ]
    factor = LONG_PROMPT_FACTOR if tokens[0] + tokens[2] + tokens[3] > LONG_PROMPT_TOKENS else 1
    return factor * cost_usd(*tokens)


def write_contexts(
    client,
    big_dir: Path,
    published: Path,
    token_counts: dict[str, list[int]],
    out: Path,
    budget_usd: float,
    workers: int = WORKERS,
    limit_papers: int | None = None,
) -> dict:
    """Fill `out` with one line per chunk, and return the counts and the cost. Stops early at the budget."""
    skipped = left_out(token_counts)
    by_paper: dict[str, list[Chunk]] = {}
    for chunk in load_corpus(big_dir):
        if chunk.paper_id not in skipped:
            by_paper.setdefault(chunk.paper_id, []).append(chunk)
    copied = _read_rows(published)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in copied), encoding="utf-8")
    copied_ids = {row["chunk_id"] for row in copied}
    rows = _read_rows(out)
    done = {row["chunk_id"] for row in rows if row["stop_reason"] is not None}
    lock = threading.Lock()
    state = {"spent": sum(row_usd(row) for row in rows if row["chunk_id"] not in copied_ids), "calls": 0}
    todo = {paper: [c for c in chunks if c.chunk_id not in done] for paper, chunks in sorted(by_paper.items())}
    todo = {paper: chunks for paper, chunks in todo.items() if chunks}
    papers = list(todo)[:limit_papers]
    total = sum(len(todo[paper]) for paper in papers)
    stop = threading.Event()

    def work(paper: str) -> None:
        markdown = _paper_text(big_dir, paper)
        for chunk in todo[paper]:
            if stop.is_set() or state["spent"] >= budget_usd:
                return
            try:
                row = context_for_chunk(client, markdown, chunk, MODEL)
            except Exception:
                stop.set()  # a wrong key or a rejected request would fail every later call too
                raise
            with lock:
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                state["spent"] += row_usd(row)
                state["calls"] += 1
                if state["calls"] % 1000 == 0:
                    print(f"{state['calls']} of {total} chunks, ${state['spent']:.2f}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(work, paper) for paper in papers]:
            future.result()
    latest = {row["chunk_id"]: row for row in _read_rows(out)}
    wanted = [chunk.chunk_id for chunks in by_paper.values() for chunk in chunks]
    return {
        "papers": len(by_paper),
        "papers_left_out": sorted(skipped),
        "chunks": len(wanted),
        "calls": state["calls"],
        "unanswered": sum(latest.get(chunk_id, {}).get("stop_reason") is None for chunk_id in wanted),
        "empty": sum(latest.get(chunk_id, {}).get("context", "") == "" for chunk_id in wanted),
        "usd": round(state["spent"], 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--big", type=Path, default=Path("data-big"))
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--token-counts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--limit-papers", type=int, default=None, help="only the first N unfinished papers")
    args = parser.parse_args(argv)
    counts = json.loads(args.token_counts.read_text(encoding="utf-8"))
    client = anthropic.Anthropic(max_retries=8)
    summary = write_contexts(
        client, args.big, args.published, counts, args.out, args.budget_usd, args.workers, args.limit_papers
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
