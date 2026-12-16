"""Does search hold up in a larger corpus? Dev only, retrieval only, no API call.

The plan, fixed before any number existed, is analysis/EXPLORATORY-corpus-scale.md.

    uv run python -m alloy_rag.corpus_scale build --data data --big data-big
    uv run python -m alloy_rag.corpus_scale curve --big data-big --out runs/corpus-scale --device mps --rows bm25,dense,hybrid

build makes data-big/: the gold papers and the 150 distractors of data/ with the same text, plus every other open
paper on high-entropy alloys that passes the same rules. data/ is only read. The candidate list is saved in
data-big/candidates.csv before the first fetch, and a rerun reads it again, so the corpus does not drift.

curve searches every dev question in nested corpora of growing size. Each chunk is embedded once, and each corpus
takes its rows of that one matrix, so more sizes and seeds cost no more embedding. The vectors do not depend on the
other chunks, so this gives the same ranking as a DenseRetriever built on that corpus alone. BM25 does depend on the
corpus (its IDF and mean length), so it is built again for every corpus.
"""

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import httpx
import numpy as np

from alloy_rag.chunking import Chunk, corpus_hash, load_corpus
from alloy_rag.cli import read_candidates_csv
from alloy_rag.data.distractors import (
    QUERY,
    Candidate,
    DistractorRecord,
    _atomic_write_text,
    _get,
    fetch_fulltext_xml,
    search_candidates,
    select_distractors,
)
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retrieval import QUERY_PREFIX, BM25Retriever, DenseRetriever, HybridRetriever, _normalize
from alloy_rag.retrieval_v2 import V2Settings
from alloy_rag.run_slice import load_questions
from alloy_rag.sweep_metrics import compare, question_scores, rate, row_metrics

BROAD_QUERY = '("high entropy alloy" OR "high-entropy alloy") AND OPEN_ACCESS:y AND HAS_FT:y'
USER_AGENT = "research-script/0.1"
SEARCH_CAP = 5000
# NCBI's bulk copy of the same open-access articles. Europe PMC took 11 to 34 seconds per paper on 2026-12-15.
MIRROR_URL = "https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{pmcid}.1.xml"
K = 10
DEEP_K = 100
SIZES = (500, 1000)  # papers, gold included, between the published corpus and the full one
SEEDS = (0, 1, 2, 3, 4)
ROWS = ("bm25", "dense", "hybrid", "hybrid-large")
# The published dev numbers of the hybrid row without contexts (results/v2-sweep-dev.md, R0).
PUBLISHED = {"hit@10": 76.8, "value@10": 75.7}


# --- build ---


def merge_pools(
    original: list[Candidate], strict: list[Candidate], broad: list[Candidate]
) -> list[tuple[str, Candidate]]:
    """The candidates of the three lists in that order, each paper once, with the pool it comes from.

    The original list was found by the strict query, so its papers count as strict too.
    """
    merged: dict[str, tuple[str, Candidate]] = {}
    for pool, candidates in (("strict", original), ("strict", strict), ("broad", broad)):
        for candidate in candidates:
            merged.setdefault(candidate.pmcid, (pool, candidate))
    return list(merged.values())


def build(data_dir: Path, big_dir: Path, client: httpx.Client, log: Callable[[str], None] = print) -> Counter:
    """Build big_dir from data_dir (read only) and Europe PMC. Returns the number of papers by (pool, status)."""
    if big_dir.resolve() == data_dir.resolve():
        raise SystemExit("--big must not be the published data folder")
    published = _papers(data_dir / "papers" / "distractors")
    candidates_path = big_dir / "candidates.csv"
    if candidates_path.exists():
        log(f"candidates from {candidates_path}")
    else:
        # A page takes Europe PMC 20 to 50 seconds whatever its size, so the pages are as large as it allows.
        strict = search_candidates(client, SEARCH_CAP, QUERY, SEARCH_CAP, "lite", 1000)
        log(f"strict query: {len(strict)} papers")
        broad = search_candidates(client, SEARCH_CAP, BROAD_QUERY, SEARCH_CAP, "lite", 1000)
        log(f"broad query: {len(broad)} papers")
        merged = merge_pools(read_candidates_csv(data_dir / "distractors.csv"), strict, broad)
        names = [f.name for f in fields(Candidate)]
        _write_csv(candidates_path, ["pool", *names], [{"pool": pool} | vars(c) for pool, c in merged])
    with candidates_path.open(newline="", encoding="utf-8") as f:
        pool_of = {row["pmcid"]: row["pool"] for row in csv.DictReader(f)}
    candidates = read_candidates_csv(candidates_path)

    raw_dir = big_dir / "raw" / "europepmc"
    if not raw_dir.exists():
        shutil.copytree(data_dir / "raw" / "europepmc", raw_dir)
    with (data_dir / "ground_truth.csv").open(newline="", encoding="utf-8") as f:
        gold_keys = {row["composition_key"] for row in csv.DictReader(f) if row["composition_key"]}
    asked = 0

    def fetch(pmcid: str) -> str | None:
        nonlocal asked
        asked += 1
        if asked % 100 == 0:
            log(f"{asked} papers asked for")
        return fetch_paper(client, pmcid, raw_dir, big_dir / "raw" / "mirror")

    records = select_distractors(candidates, fetch, gold_keys, target_n=len(candidates))
    kept = {record.pmcid: record.markdown for record in records if record.status == "kept"}
    # The published distractors must be in the corpus with the text the published runs searched.
    changed = [pmcid for pmcid, text in published.items() if kept.get(pmcid) != text]
    if changed:
        raise SystemExit(f"{len(changed)} published distractors are missing or changed: {', '.join(changed[:5])}")

    for name in ("gold", "distractors"):
        shutil.rmtree(big_dir / "papers" / name, ignore_errors=True)
    shutil.copytree(data_dir / "papers" / "gold", big_dir / "papers" / "gold")
    (big_dir / "papers" / "distractors").mkdir(parents=True)
    for pmcid, markdown in kept.items():
        (big_dir / "papers" / "distractors" / f"{pmcid}.md").write_text(markdown, encoding="utf-8")
    shutil.copy(data_dir / "questions.jsonl", big_dir / "questions.jsonl")
    names = [f.name for f in fields(DistractorRecord) if f.name != "markdown"]
    rows = [
        {"pool": pool_of[r.pmcid], "published": r.pmcid in published} | {name: getattr(r, name) for name in names}
        for r in records
    ]
    _write_csv(big_dir / "distractors.csv", ["pool", "published", *names], rows)
    return Counter((pool_of[r.pmcid], r.status) for r in records)


def fetch_paper(client: httpx.Client, pmcid: str, europepmc_dir: Path, mirror_dir: Path) -> str | None:
    """The JATS XML of a paper: the cached Europe PMC copy, else the mirror's, else Europe PMC's over the network.

    The cached Europe PMC copy comes first, so the published distractors keep the text the published runs searched.
    """
    if not (europepmc_dir / f"{pmcid}.xml").exists():
        path = mirror_dir / f"{pmcid}.xml"
        if path.exists():
            return path.read_text(encoding="utf-8")
        response = _get(client, MIRROR_URL.format(pmcid=pmcid))
        if response.status_code == 200:
            text = response.content.decode("utf-8")
            _atomic_write_text(path, text)
            return text
    return fetch_fulltext_xml(client, pmcid, cache_dir=europepmc_dir)


def _papers(folder: Path) -> dict[str, str]:
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.md"))}


def _write_csv(path: Path, names: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


# --- curve ---


@dataclass(frozen=True)
class Corpus:
    """One point of the curve: its name, its shuffle seed (None when nothing is drawn) and its papers."""

    name: str
    seed: int | None
    papers: frozenset[str]


def nested_corpora(
    base: set[str],
    strict: set[str],
    broad: set[str],
    sizes: tuple[int, ...] = SIZES,
    seeds: tuple[int, ...] = SEEDS,
) -> list[Corpus]:
    """The corpora of the plan. base is the published corpus; strict and broad are the added papers of each pool.

    Every corpus holds base. For each seed the added papers are shuffled once, and each size takes the first ones it
    needs, so the smaller corpora of a seed are inside its larger ones. A size that the papers cannot fill, or that
    is not larger than base, is left out.
    """
    added = sorted(strict | broad)
    corpora = [Corpus("base", None, frozenset(base))]
    for size in sizes:
        if not len(base) < size < len(base) + len(added):
            continue
        for seed in seeds:
            shuffled = random.Random(seed).sample(added, len(added))
            corpora.append(Corpus(str(size), seed, frozenset(base | set(shuffled[: size - len(base)]))))
    corpora.append(Corpus("strict", None, frozenset(base | strict)))
    corpora.append(Corpus("all", None, frozenset(base | strict | broad)))
    return corpora


class SubsetDense:
    """DenseRetriever's ranking over some of the chunks, from vectors that were computed once for all of them."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, query_vector: Callable[[str], np.ndarray]):
        self.chunks = chunks
        self.vectors = vectors
        self.query_vector = query_vector

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scores = self.vectors @ self.query_vector(query)
        ranked = sorted(range(len(self.chunks)), key=lambda index: (-scores[index], self.chunks[index].chunk_id))
        return [(self.chunks[index], float(scores[index])) for index in ranked[:k]]


def score_corpus(retriever, questions: list[dict], chunks: list[Chunk], gold_ids: dict[str, list[str]]) -> list[dict]:
    """The sweep's scores of every question at k = 10, plus hit100 and gold_paper10, from one search to depth 100."""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    token_counts: dict[str, int] = {}
    rows = []
    for question in questions:
        deep = [chunk.chunk_id for chunk, _ in retriever.search(question["question"], DEEP_K)]
        gold = gold_ids[question["qid"]]
        row = question_scores(question, deep[:K], chunks_by_id, gold, K, token_counts)
        rank = next((rank for rank, chunk_id in enumerate(deep, start=1) if chunk_id in gold), None)
        papers = {chunks_by_id[chunk_id].paper_id for chunk_id in deep[:K]}
        rows.append(
            row
            | {
                "gold_rank100": rank if gold else None,
                "hit100": rank is not None if gold else None,
                "gold_paper10": question["paper_id"] in papers if question["answerable"] else None,
                "retrieved": deep[:K],
            }
        )
    return rows


def corpus_metrics(scores: list[dict]) -> dict:
    """The sweep's metrics of the headline questions, plus hit@100 and goldpaper@10."""
    headline = [row for row in scores if not row["figure_only"]]
    return row_metrics(scores) | {"hit@100": rate(headline, "hit100"), "goldpaper@10": rate(headline, "gold_paper10")}


@dataclass(frozen=True)
class BigCorpus:
    """What the curve searches: every chunk, the corpora over them, the dev questions and their gold chunks.

    pools is the number of papers of the published corpus ("base") and of those each pool adds to it.
    """

    chunks: list[Chunk]
    corpora: list[Corpus]
    questions: list[dict]
    gold_ids: dict[str, list[str]]
    pools: dict[str, int]


def load_big(big_dir: Path) -> BigCorpus:
    with (big_dir / "distractors.csv").open(newline="", encoding="utf-8") as f:
        records = [row for row in csv.DictReader(f) if row["status"] == "kept"]
    gold = {path.stem for path in (big_dir / "papers" / "gold").glob("*.md")}
    base = gold | {row["pmcid"] for row in records if row["published"] == "True"}
    pools = {pool: {row["pmcid"] for row in records if row["pool"] == pool} - base for pool in ("strict", "broad")}
    chunks = load_corpus(big_dir, "section")
    questions = load_questions(big_dir / "questions.jsonl", "dev", None)
    by_paper = chunks_by_paper(chunks)
    return BigCorpus(
        chunks=chunks,
        corpora=nested_corpora(base, pools["strict"], pools["broad"]),
        questions=questions,
        gold_ids={question["qid"]: locate_gold_chunks(question, by_paper) for question in questions},
        pools={"base": len(base), **{pool: len(papers) for pool, papers in pools.items()}},
    )


def run_curve(big_dir: Path, out_dir: Path, rows: list[str], device: str, encoders: dict | None = None) -> dict:
    """Score the rows on every corpus, and write curve.json and curve.md to out_dir.

    Finished rows of an earlier call over the same chunks stay in curve.json, so the rows can be run one by one.
    encoders maps a model name to an encoder, for the tests. Dev questions only.
    """
    big = load_big(big_dir)
    chunks, corpora, questions, gold_ids = big.chunks, big.corpora, big.questions, big.gold_ids
    paper_of = {question["qid"]: question["paper_id"] for question in questions}

    stamp = {"corpus_hash": corpus_hash(chunks), "device": device, "k": K}
    path = out_dir / "curve.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    points = [p for p in old.get("points", []) if p["row"] not in rows] if old.get("stamp") == stamp else []
    result = {
        "note": "Exploratory, dev only, no contexts (analysis/EXPLORATORY-corpus-scale.md).",
        "stamp": stamp,
        "pools": big.pools,
        "points": points,
    }

    for row in rows:
        dense_of = None
        if row != "bm25":
            model = V2Settings.parse("embedder=large" if row == "hybrid-large" else "").model_name
            dense_of = _dense_factory(
                chunks, model, big_dir / "cache" / "embeddings", device, (encoders or {}).get(model)
            )
        first: dict | None = None
        for corpus in corpora:
            picked = [index for index, chunk in enumerate(chunks) if chunk.paper_id in corpus.papers]
            subset = [chunks[index] for index in picked]
            retrievers = []
            if row != "dense":
                retrievers.append(BM25Retriever(subset))
            if dense_of is not None:
                retrievers.append(dense_of(picked, subset))
            retriever = retrievers[0] if len(retrievers) == 1 else HybridRetriever(retrievers)
            scores = score_corpus(retriever, questions, subset, gold_ids)
            point = {
                "row": row,
                "corpus": corpus.name,
                "seed": corpus.seed,
                "papers": len(corpus.papers),
                "chunks": len(subset),
                "metrics": corpus_metrics(scores),
                "questions": scores,
            }
            first = first or point
            if point is not first:
                point["vs_base"] = compare(first, point, paper_of)
            points.append(point)
            metrics = point["metrics"]
            print(
                f"{row} {corpus.name} seed={corpus.seed} papers={len(corpus.papers)} chunks={len(subset)} "
                f"hit@10={_percent(metrics['hit@10'])} value@10={_percent(metrics['value@10'])} "
                f"hit@100={_percent(metrics['hit@100'])}",
                flush=True,
            )
            if row == "hybrid" and corpus.name == "base" and encoders is None:
                _check_published(metrics)
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        (out_dir / "curve.md").write_text(format_curve(result) + "\n", encoding="utf-8")
    return result


def _dense_factory(chunks: list[Chunk], model: str, cache_dir: Path, device: str, encoder) -> Callable:
    """A function that builds the dense retriever of a corpus from one embedding of all the chunks."""
    full = DenseRetriever(chunks, model_name=model, encoder=encoder, cache_dir=cache_dir, device=device)
    query_vectors: dict[str, np.ndarray] = {}

    def query_vector(query: str) -> np.ndarray:
        if query not in query_vectors:
            query_vectors[query] = _normalize(full.encoder.encode([QUERY_PREFIX + query], show_progress_bar=False))[0]
        return query_vectors[query]

    return lambda picked, subset: SubsetDense(subset, full._vectors[picked], query_vector)


def _check_published(metrics: dict) -> None:
    """Stop when the 169-paper hybrid does not give the published dev numbers (the plan's check)."""
    got = {name: round(100 * metrics[name], 1) for name in PUBLISHED}
    if got != PUBLISHED:
        raise SystemExit(f"the 169-paper hybrid gives {got}, not the published {PUBLISHED}; stopped")
    print(f"check passed: the 169-paper hybrid gives the published {PUBLISHED}", flush=True)


def format_curve(result: dict) -> str:
    """curve.md: per row and corpus, the mean over the seeds with the lowest and the highest, and the paired change."""
    metrics = ("hit@10", "value@10", "hit@100", "goldpaper@10")
    lines = [
        "# Search in a larger corpus (exploratory, dev only)",
        "",
        result["note"] + " 6 dev papers: intervals are wide.",
        "",
        _pools_line(result["pools"]),
        "",
        "| row | corpus | papers | chunks | " + " | ".join(metrics) + " | hit@10 vs base [95 % CI] | won/lost |",
        "| " + " | ".join(["---"] * (6 + len(metrics))) + " |",
    ]
    groups: dict[tuple[str, str], list[dict]] = {}
    for point in result["points"]:
        groups.setdefault((point["row"], point["corpus"]), []).append(point)
    for (row, corpus), points in groups.items():
        cells = [row, corpus, str(points[0]["papers"]), str(round(sum(p["chunks"] for p in points) / len(points)))]
        for name in metrics:
            values = [p["metrics"][name] for p in points]
            text = _percent(sum(values) / len(values))
            cells.append(text if len(values) == 1 else f"{text} ({_percent(min(values))}-{_percent(max(values))})")
        versus = points[0].get("vs_base") if len(points) == 1 else None
        if versus:
            paired = versus["paired"]["hit@10"]
            cells.append(f"{100 * paired['diff']:+.1f} [{100 * paired['lo']:+.1f}, {100 * paired['hi']:+.1f}]")
            cells.append(f"{len(versus['wins'])}/{len(versus['losses'])}")
        else:
            cells += ["-", "-"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Sizes with a range are the mean over {len(SEEDS)} random draws, with the lowest and the highest."]
    return "\n".join(lines)


def _pools_line(pools: dict[str, int]) -> str:
    added = f"plus {pools['strict']} from the strict query and {pools['broad']} more from the broad one"
    return f"Papers: {pools['base']} published, {added}."


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--data", type=Path, default=Path("data"))
    build_parser.add_argument("--big", type=Path, default=Path("data-big"))
    curve_parser = commands.add_parser("curve")
    curve_parser.add_argument("--big", type=Path, default=Path("data-big"))
    curve_parser.add_argument("--out", type=Path, default=Path("runs/corpus-scale"))
    curve_parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    curve_parser.add_argument("--rows", default="bm25,dense,hybrid")
    args = parser.parse_args(argv)
    if args.command == "build":
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True) as client:
            counts = build(args.data, args.big, client, lambda line: print(line, file=sys.stderr, flush=True))
        for (pool, status), n in sorted(counts.items()):
            print(f"{pool:<8}{status:<22}{n:>6}")
        return
    rows = args.rows.split(",")
    unknown = [row for row in rows if row not in ROWS]
    if unknown:
        parser.error(f"unknown row {', '.join(unknown)}; choose from {', '.join(ROWS)}")
    print(format_curve(run_curve(args.big, args.out, rows, args.device)))


if __name__ == "__main__":
    main()
