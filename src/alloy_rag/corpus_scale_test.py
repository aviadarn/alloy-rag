"""The one pre-registered test run on the larger corpus. Retrieval only, no API call.

    uv run python -m alloy_rag.corpus_scale_test --prereg analysis/PREREGISTRATION-corpus-scale-test.md

It runs only when git tracks the pre-registration with no uncommitted change, this module and the modules it uses
have none either, and no earlier result is in --out. Every row, comparison and verdict below is described there.
"""

import argparse
import json
import subprocess
from pathlib import Path

from alloy_rag.big_contexts import left_out
from alloy_rag.bootstrap import paired_bootstrap
from alloy_rag.chunking import Chunk, corpus_hash, load_corpus
from alloy_rag.corpus_scale import _dense_factory, load_big
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.paper_first import LIST_DEPTH, K, best_chunks_of_papers, same_length_list
from alloy_rag.retrieval import BM25Retriever, HybridRetriever
from alloy_rag.retrieval_v2 import V2Settings
from alloy_rag.run_slice import add_contexts, load_questions
from alloy_rag.sweep_metrics import BOOTSTRAP_B, BOOTSTRAP_SEED, question_scores, rate, row_metrics
from alloy_rag.tokenize import tokenize

# hit@10 and value@10 of the published 169-paper rows, from results/<split>-hybrid[-ctx]-score.txt.
PUBLISHED = {
    "dev": {"hybrid@169": (76.8, 75.7), "hybrid+ctx@169": (90.9, 91.0)},
    "test": {"hybrid@169": (75.3, 77.7), "hybrid+ctx@169": (92.6, 93.1)},
}
# name: (row A, row B, the metric that decides). The difference is B minus A.
COMPARISONS = {
    "C1 contexts in the large corpus": ("hybrid@big", "hybrid+ctx@big", "value_ctx"),
    "C2 contexts row, 169 papers to large": ("hybrid+ctx@169", "hybrid+ctx@big", "value_ctx"),
    "C3 paper-first against the same text": ("C20@big", "P2-top20@big", "hit_ctx"),
    "C4 larger embedder in the large corpus": ("hybrid@big", "hybrid-large@big", "value_ctx"),
}
METRICS = ("value_ctx", "hit_ctx")


def blocked(prereg: Path, out: Path) -> str | None:
    """Why the test run may not start, or None."""
    if (out / "test.json").exists():
        return f"{out} already holds a test result, and the plan allows one run"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(prereg)], capture_output=True, check=False)
    if tracked.returncode:
        return f"git does not track {prereg}"
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", str(prereg), "src/alloy_rag"], capture_output=True, text=True, check=True
    ).stdout
    return f"uncommitted changes:\n{changed}" if changed.strip() else None


def compare_rows(a: list[dict], b: list[dict], field: str, paper_of: dict[str, str]) -> dict:
    """B minus A on one metric: the paired paper-level bootstrap, won and lost, and the smallest and largest
    difference with one paper left out. Clear: the interval excludes 0, and no paper left out changes the sign."""
    a, b = ([row for row in rows if not row["figure_only"] and row[field] is not None] for rows in (a, b))
    of_a = {row["qid"]: row for row in a}
    paired = paired_bootstrap(
        a, b, lambda rows: rate(rows, field), lambda row: paper_of[row["qid"]], BOOTSTRAP_B, BOOTSTRAP_SEED
    )
    without = {}
    for paper in sorted({paper_of[row["qid"]] for row in b}):
        rest = [row for row in b if paper_of[row["qid"]] != paper]
        without[paper] = sum(row[field] - of_a[row["qid"]][field] for row in rest) / len(rest)
    low, high = min(without.values()), max(without.values())
    same_sign = low > 0 or high < 0
    return {
        "n": len(b),
        "papers": len(without),
        **{key: paired[key] for key in ("a", "b", "diff", "lo", "hi")},
        "won": sum(row[field] > of_a[row["qid"]][field] for row in b),
        "lost": sum(row[field] < of_a[row["qid"]][field] for row in b),
        "without_one_paper": [low, high],
        "by_paper_left_out": without,
        "clear": (paired["lo"] > 0 or paired["hi"] < 0) and same_sign,
    }


def check_published(split: str, name: str, scores: list[dict]) -> None:
    """Stop when a 169-paper row is more than one question away from its published hit@10 or value@10."""
    metrics = row_metrics(scores)
    for key, count, want in zip(("hit@10", "value@10"), ("n_hit", "n_value"), PUBLISHED[split][name], strict=True):
        got = 100 * metrics[key]
        if abs(got - want) > 100 / metrics[count] + 0.05:
            raise SystemExit(f"{name} gives {key} {got:.1f}, not the published {want}; stopped")
        print(f"check: {name} {key} {got:.1f}, published {want}", flush=True)


def search_rows(
    retriever: HybridRetriever,
    chunks: list[Chunk],
    questions: list[dict],
    gold_ids: dict[str, list[str]],
    paper_first: bool,
) -> dict[str, list[dict]]:
    """The scores of the top 10, and with paper_first those of P2-top20 and its same-text control C20."""
    chunks_by_id, by_paper = {chunk.chunk_id: chunk for chunk in chunks}, chunks_by_paper(chunks)
    token_counts: dict[str, int] = {}

    def length(chunk: Chunk) -> int:
        if chunk.chunk_id not in token_counts:
            token_counts[chunk.chunk_id] = len(tokenize(chunk.index_text))
        return token_counts[chunk.chunk_id]

    found: dict[str, list[dict]] = {}
    for question in questions:
        ranked = [chunk for chunk, _ in retriever.search(question["question"], LIST_DEPTH)]
        passed = {"top10": ranked[:K]}
        if paper_first:
            passed["P2-top20"] = best_chunks_of_papers(ranked, by_paper, 2, 20)
            passed["C20"] = same_length_list(ranked, sum(map(length, passed["P2-top20"])), length)
        for row, picked in passed.items():
            ids = [chunk.chunk_id for chunk in picked]
            scores = question_scores(question, ids, chunks_by_id, gold_ids[question["qid"]], K, token_counts)
            found.setdefault(row, []).append(scores | {"passed": ids})
    return found


def run(big_dir: Path, contexts: Path, token_counts: Path, out: Path, device: str, split: str = "test") -> dict:
    big = load_big(big_dir)
    skipped = left_out(json.loads(token_counts.read_text(encoding="utf-8")))
    papers = {
        "169": next(c.papers for c in big.corpora if c.name == "base"),
        "big": next(c.papers for c in big.corpora if c.name == "all") - skipped,
    }
    plain_all = load_corpus(big_dir, "section")  # with the papers left out, so the saved embeddings still fit
    with_ctx, info = add_contexts([c for c in plain_all if c.paper_id not in skipped], contexts)
    if info["n_with_context"] != len(with_ctx):
        print(f"{len(with_ctx) - info['n_with_context']} of {len(with_ctx)} chunks have no context", flush=True)
    questions = load_questions(big_dir / "questions.jsonl", split, None)
    by_paper_all = chunks_by_paper(plain_all)
    gold_ids = {q["qid"]: locate_gold_chunks(q, by_paper_all) for q in questions}
    paper_of = {q["qid"]: q["paper_id"] for q in questions}

    rows: dict[str, list[dict]] = {}
    for suffix, chunks in (("", plain_all), ("+ctx", with_ctx)):
        for name, settings in (("hybrid", ""), ("hybrid-large", "embedder=large")):
            model = V2Settings.parse(settings).model_name
            dense_of = _dense_factory(chunks, model, big_dir / "cache" / "embeddings", device, None)
            for corpus, members in papers.items():
                picked = [index for index, chunk in enumerate(chunks) if chunk.paper_id in members]
                subset = [chunks[index] for index in picked]
                found = search_rows(
                    HybridRetriever([BM25Retriever(subset), dense_of(picked, subset)]),
                    subset,
                    questions,
                    gold_ids,
                    paper_first=name == "hybrid" and corpus == "big",
                )
                for row, scores in found.items():
                    rows[f"{name if row == 'top10' else row}{suffix}@{corpus}"] = scores
            print(f"{name}{suffix}: done", flush=True)
            if f"{name}{suffix}@169" in PUBLISHED[split]:
                check_published(split, f"{name}{suffix}@169", rows[f"{name}{suffix}@169"])
    result = {
        "split": split,
        "device": device,
        "corpus_hash": corpus_hash(with_ctx),
        "papers": {name: len(members) for name, members in papers.items()},
        "papers_left_out": sorted(skipped),
        "contexts": info,
        "rows": {name: {"metrics": row_metrics(scores), "questions": scores} for name, scores in rows.items()},
        "comparisons": {
            name: {"a": a, "b": b, "decides": field}
            | {metric: compare_rows(rows[a], rows[b], metric, paper_of) for metric in METRICS}
            for name, (a, b, field) in COMPARISONS.items()
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out / f"{split}.md").write_text(format_result(result) + "\n", encoding="utf-8")
    return result


def format_result(result: dict) -> str:
    lines = [f"# The larger corpus on the {result['split']} split (retrieval only)", ""]
    lines += [f"Papers: {result['papers']['169']} and {result['papers']['big']}.", ""]
    lines += ["| row | value@ctx | hit@ctx | chunks | tokens |", "| --- | --- | --- | --- | --- |"]
    for name, row in result["rows"].items():
        m = row["metrics"]
        lines.append(
            f"| {name} | {100 * m['value@ctx']:.1f} | {100 * m['hit@ctx']:.1f} | {m['mean_chunks']:.1f} | "
            f"{m['mean_index_tokens']:.0f} |"
        )
    lines += ["", "| comparison (B - A) | metric | diff [95 % CI] | won/lost | one paper left out | verdict |"]
    lines += ["| --- | --- | --- | --- | --- | --- |"]
    for name, item in result["comparisons"].items():
        for metric in METRICS:
            c = item[metric]
            verdict = ("clear" if c["clear"] else "not clear") if metric == item["decides"] else "(secondary)"
            low, high = c["without_one_paper"]
            lines.append(
                f"| {name} | {metric} | {100 * c['diff']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}] | "
                f"{c['won']}/{c['lost']} | {100 * low:+.1f} to {100 * high:+.1f} | {verdict} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prereg", type=Path, default=None)
    parser.add_argument("--big", type=Path, default=Path("data-big"))
    parser.add_argument("--contexts", type=Path, default=Path("data-big/contexts.jsonl"))
    parser.add_argument("--token-counts", type=Path, default=Path("data-big/token_counts.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/corpus-scale-test"))
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--split", choices=["dev", "test"], default="test", help="dev is a rehearsal of the code")
    args = parser.parse_args(argv)
    if args.split == "test":
        if args.prereg is None:
            parser.error("the test split needs --prereg")
        if problem := blocked(args.prereg, args.out):
            raise SystemExit(f"test run refused: {problem}")
    print(format_result(run(args.big, args.contexts, args.token_counts, args.out, args.device, args.split)))


if __name__ == "__main__":
    main()
