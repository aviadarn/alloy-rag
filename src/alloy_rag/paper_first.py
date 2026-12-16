"""Paper-first search: find the paper, then pass on its chunks. Dev only, retrieval only, no API call.

The plan, with its rule fixed before any row ran, is analysis/EXPLORATORY-paper-first.md.

    uv run python -m alloy_rag.paper_first --big data-big --out runs/paper-first --device mps

A paper-first row passes on more text than a top 10, and more text finds more gold chunks by itself. So each row has a
control: the plain hybrid list, cut for each question where its text reaches the length of that row's text.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from alloy_rag.chunking import Chunk, corpus_hash
from alloy_rag.corpus_scale import _dense_factory, _percent, load_big
from alloy_rag.gold_chunks import chunks_by_paper
from alloy_rag.retrieval import EMBEDDING_MODEL, BM25Retriever, HybridRetriever
from alloy_rag.sweep_metrics import compare, question_scores, row_metrics
from alloy_rag.tokenize import tokenize

K = 10  # the chunks that vote for a paper
LIST_DEPTH = 200  # the whole fused list: the top 100 of BM25 and of dense
CONTROLS = {"P1": "C1", "P2": "C2", "P2-top20": "C20"}
# The rule of the plan: net questions won on hit@ctx against the control, and papers the wins must come from.
MIN_NET_WINS = 5
MIN_WIN_PAPERS = 2


def best_papers(ranked: list[Chunk], n: int, k: int = K) -> list[str]:
    """The n papers with the most chunks in the top k. Ties go to the paper whose best chunk ranks higher."""
    top = [chunk.paper_id for chunk in ranked[:k]]
    votes = Counter(top)
    return sorted(votes, key=lambda paper: (-votes[paper], top.index(paper)))[:n]


def whole_papers(ranked: list[Chunk], by_paper: dict[str, list[Chunk]], n: int) -> list[Chunk]:
    """Every chunk of the n best papers, best paper first, each in document order."""
    return [chunk for paper in best_papers(ranked, n) for chunk in by_paper[paper]]


def best_chunks_of_papers(ranked: list[Chunk], by_paper: dict[str, list[Chunk]], n: int, limit: int) -> list[Chunk]:
    """The `limit` chunks of the n best papers that rank highest. A chunk outside the list comes last."""
    rank = {chunk.chunk_id: index for index, chunk in enumerate(ranked)}
    candidates = whole_papers(ranked, by_paper, n)
    return sorted(candidates, key=lambda chunk: rank.get(chunk.chunk_id, len(ranked)))[:limit]


def same_length_list(ranked: list[Chunk], tokens: int, length: Callable[[Chunk], int]) -> list[Chunk]:
    """The shortest start of the ranked list whose text is at least `tokens` long, or the whole list."""
    taken, total = [], 0
    for chunk in ranked:
        if total >= tokens:
            break
        taken.append(chunk)
        total += length(chunk)
    return taken


def rows_of(ranked: list[Chunk], by_paper: dict[str, list[Chunk]], length: Callable[[Chunk], int]) -> dict:
    """What every row of the plan passes on for one question, from its fused list."""
    rows = {
        "H10": ranked[:K],
        "P1": whole_papers(ranked, by_paper, 1),
        "P2": whole_papers(ranked, by_paper, 2),
        "P2-top20": best_chunks_of_papers(ranked, by_paper, 2, 20),
    }
    for row, control in CONTROLS.items():
        rows[control] = same_length_list(ranked, sum(map(length, rows[row])), length)
    return rows


def verdict(versus: dict, paper_of: dict[str, str]) -> dict:
    """The plan's rule for one row against its control."""
    papers = {paper_of[qid] for qid in versus["wins"]}
    net = len(versus["wins"]) - len(versus["losses"])
    return {"net": net, "win_papers": len(papers), "passes": net >= MIN_NET_WINS and len(papers) >= MIN_WIN_PAPERS}


def run(big_dir: Path, out_dir: Path, device: str, encoder=None) -> dict:
    """Score every row on the published and the full corpus, and write paper_first.json and paper_first.md."""
    big = load_big(big_dir)
    paper_of = {question["qid"]: question["paper_id"] for question in big.questions}
    dense_of = _dense_factory(big.chunks, EMBEDDING_MODEL, big_dir / "cache" / "embeddings", device, encoder)
    token_counts: dict[str, int] = {}

    def length(chunk: Chunk) -> int:
        if chunk.chunk_id not in token_counts:
            token_counts[chunk.chunk_id] = len(tokenize(chunk.index_text))
        return token_counts[chunk.chunk_id]

    result = {
        "note": "Exploratory, dev only, no contexts (analysis/EXPLORATORY-paper-first.md).",
        "corpus_hash": corpus_hash(big.chunks),
        "device": device,
        "corpora": [],
    }
    for corpus in (corpus for corpus in big.corpora if corpus.name in ("base", "all")):
        picked = [index for index, chunk in enumerate(big.chunks) if chunk.paper_id in corpus.papers]
        subset = [big.chunks[index] for index in picked]
        chunks_by_id, by_paper = {chunk.chunk_id: chunk for chunk in subset}, chunks_by_paper(subset)
        retriever = HybridRetriever([BM25Retriever(subset), dense_of(picked, subset)])
        scores: dict[str, list[dict]] = {}
        for question in big.questions:
            ranked = [chunk for chunk, _ in retriever.search(question["question"], LIST_DEPTH)]
            for row, passed in rows_of(ranked, by_paper, length).items():
                ids = [chunk.chunk_id for chunk in passed]
                gold = big.gold_ids[question["qid"]]
                scores.setdefault(row, []).append(
                    question_scores(question, ids, chunks_by_id, gold, K, token_counts) | {"passed": ids}
                )
        rows = {row: {"metrics": row_metrics(found), "questions": found} for row, found in scores.items()}
        for row, control in CONTROLS.items():
            rows[row]["vs_H10"] = compare(rows["H10"], rows[row], paper_of)
            rows[row]["vs_control"] = compare(rows[control], rows[row], paper_of)
            rows[row]["verdict"] = verdict(rows[row]["vs_control"], paper_of)
        result["corpora"].append({"corpus": corpus.name, "papers": len(corpus.papers), "rows": rows})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper_first.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out_dir / "paper_first.md").write_text(format_report(result) + "\n", encoding="utf-8")
    return result


def format_report(result: dict) -> str:
    lines = ["# Paper-first search (exploratory, dev only)", "", result["note"], ""]
    for corpus in result["corpora"]:
        lines += [
            f"## {corpus['papers']} papers",
            "",
            "| row | hit@ctx | value@ctx | chunks | tokens | hit@ctx vs control [95 % CI] | won/lost | rule |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, row in corpus["rows"].items():
            metrics = row["metrics"]
            cells = [name, _percent(metrics["hit@ctx"]), _percent(metrics["value@ctx"])]
            cells += [f"{metrics['mean_chunks']:.1f}", f"{metrics['mean_index_tokens']:.0f}"]
            if name in CONTROLS:
                versus, rule = row["vs_control"], row["verdict"]
                paired = versus["paired"]["hit@ctx"]
                cells.append(f"{100 * paired['diff']:+.1f} [{100 * paired['lo']:+.1f}, {100 * paired['hi']:+.1f}]")
                cells.append(f"{len(versus['wins'])}/{len(versus['losses'])}")
                cells.append(f"{'passes' if rule['passes'] else 'fails'} ({rule['win_papers']} papers)")
            else:
                cells += ["-", "-", "-"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--big", type=Path, default=Path("data-big"))
    parser.add_argument("--out", type=Path, default=Path("runs/paper-first"))
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args(argv)
    print(format_report(run(args.big, args.out, args.device)))


if __name__ == "__main__":
    main()
