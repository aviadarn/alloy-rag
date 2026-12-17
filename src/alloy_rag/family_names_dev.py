"""The practice run of family_names: hybrid search with contexts, with and without the switch. Search only, no API call.

The plan and its rule are in analysis/EXPLORATORY-family-names.md. The questions are those of the 6 dev papers in the corpus of
1,468 papers, and those of the 21 papers of the second-try test in their corpus of 1,446 papers. The lists without the switch must equal
the saved lists of the earlier runs, or the run stops.
"""

import argparse
import json
from pathlib import Path

from alloy_rag.chunking import Chunk, load_corpus
from alloy_rag.corpus_scale_test import compare_rows
from alloy_rag.family_names import chunk_tokens, question_tokens
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from alloy_rag.run_slice import add_contexts, load_questions
from alloy_rag.sweep_metrics import question_scores

# The two papers whose misses gave the idea.
SOURCE_PAPERS = ("doi_10_1038__s41598_019_39570_y", "doi_10_1016__j_matdes_2022_110442")
# (name, corpus, contexts, split, saved runs of the plain search)
SETS = (
    (
        "dev",
        Path("data-big/corpus-1468"),
        Path("data-big/contexts.jsonl"),
        "dev",
        (Path("runs/retry-dev/search-ctx-10"), Path("runs/retry-dev/search-ctx-20")),
    ),
    (
        "second-try",
        Path("data-big/corpus-retry"),
        Path("data-big/contexts-retry.jsonl"),
        "test",
        (Path("runs/retry-not-found/first"), Path("runs/retry-not-found/second")),
    ),
)
CACHE = Path("data-big/cache/embeddings")
DEPTHS = (10, 20)


def changed_lists(ranked: dict[str, list[str]], saved: list[dict]) -> list[str]:
    """The questions whose plain list does not start with the saved list."""
    lists = {line["qid"]: line["retrieved_chunk_ids"] for line in saved}
    return [qid for qid, ids in lists.items() if qid in ranked and ranked[qid][: len(ids)] != ids]


def verdict(base: list[dict], switched: list[dict], paper_of: dict[str, str]) -> dict:
    """The two conditions of the plan on hit_ctx, and whether the switch passes."""
    everything = compare_rows(base, switched, "hit_ctx", paper_of)
    outside = [row for row in base if row["paper_id"] not in SOURCE_PAPERS]
    others = compare_rows(outside, [r for r in switched if r["paper_id"] not in SOURCE_PAPERS], "hit_ctx", paper_of)
    first = everything["won"] > everything["lost"] and everything["without_one_paper"][0] > 0
    second = others["lost"] <= others["won"]
    return {"all": everything, "outside": others, "first": first, "second": second, "passes": first and second}


def both_searches(chunks: list[Chunk], device: str) -> dict[str, HybridRetriever]:
    """Hybrid search without the switch ("plain") and with it ("switch"). Both share the dense part."""
    dense = DenseRetriever(chunks, cache_dir=CACHE, device=device)
    switched = BM25Retriever(chunks, chunk_tokens=chunk_tokens, query_tokens=question_tokens)
    return {
        "plain": HybridRetriever([BM25Retriever(chunks), dense]),
        "switch": HybridRetriever([switched, dense]),
    }


def depth_rows(question: dict, ids: list[str], gold: list[str], by_id: dict[str, Chunk]) -> dict[int, dict]:
    """The scores of one question at each depth, with the rank of its passage in the whole list."""
    rank = next((i for i, chunk_id in enumerate(ids, start=1) if chunk_id in gold), None)
    return {
        k: question_scores(question, ids[:k], by_id, gold, k) | {"gold_rank_200": rank, "passed": ids[:k]}
        for k in DEPTHS
    }


def run(out: Path, device: str) -> dict:
    rows: dict[str, list[dict]] = {f"{name}@{k}": [] for name in ("plain", "switch") for k in DEPTHS}
    for name, data, contexts, split, saved_runs in SETS:
        chunks, _ = add_contexts(load_corpus(data), contexts)
        by_id, by_paper = {chunk.chunk_id: chunk for chunk in chunks}, chunks_by_paper(chunks)
        questions = [q for q in load_questions(data / "questions.jsonl", split, None) if q["answerable"]]
        searches = both_searches(chunks, device)
        for search, retriever in searches.items():
            ranked = {q["qid"]: [c.chunk_id for c, _ in retriever.search(q["question"], 200)] for q in questions}
            if search == "plain":
                for folder in saved_runs:
                    lines = (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()
                    saved = [line for line in map(json.loads, lines) if line["qid"] in ranked]
                    if not saved or (changed := changed_lists(ranked, saved)):
                        raise SystemExit(
                            f"{len(changed) if saved else 'all'} plain lists differ from {folder}; stopped"
                        )
                    print(f"check: {len(saved)} plain lists equal the saved ones in {folder}", flush=True)
            for question in questions:
                gold = locate_gold_chunks(question, by_paper)
                for k, row in depth_rows(question, ranked[question["qid"]], gold, by_id).items():
                    rows[f"{search}@{k}"].append(row | {"set": name})
    result = summary(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps({"summary": result, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    return result


def summary(rows: dict[str, list[dict]]) -> dict:
    paper_of = {row["qid"]: row["paper_id"] for row in rows["plain@10"]}
    result: dict = {"verdict": verdict(rows["plain@10"], rows["switch@10"], paper_of), "reported": {}}
    parts = {
        "all": lambda row: True,
        "dev": lambda row: row["set"] == "dev",
        "second-try": lambda row: row["set"] == "second-try",
        "outside the two papers": lambda row: row["paper_id"] not in SOURCE_PAPERS,
    }
    for k in DEPTHS:
        for part, keep in parts.items():
            a, b = ([row for row in rows[f"{name}@{k}"] if keep(row)] for name in ("plain", "switch"))
            for field in ("hit_ctx", "value_ctx"):
                result["reported"][f"{part}, top {k}, {field}"] = compare_rows(a, b, field, paper_of)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("runs/family-names"))
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args(argv)
    result = run(args.out, args.device)
    for name, c in result["reported"].items():
        low, high = c["without_one_paper"]
        print(
            f"{name}: n {c['n']}, {100 * c['a']:.1f} -> {100 * c['b']:.1f}, {100 * c['diff']:+.1f} "
            f"[{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}], won {c['won']}, lost {c['lost']}, "
            f"one paper left out {100 * low:+.1f} to {100 * high:+.1f}"
        )
    print({key: result["verdict"][key] for key in ("first", "second", "passes")})


if __name__ == "__main__":
    main()
