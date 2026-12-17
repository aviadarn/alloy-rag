"""Inspect a run: what search returned for each question, where the gold chunk really ranked, and why fusion lost it.

    uv run python -m alloy_rag.inspect --run runs/<run_id> --data data --qid q0009 [--deep]
    uv run python -m alloy_rag.inspect --run runs/<run_id> --data data --failures [--deep]
    uv run python -m alloy_rag.inspect --run runs/<run_id> --data data --html [PATH] [--all] [--deep]

This is a tool for tuning search on dev. It reads the run folder, the data and the embedding cache, and rebuilds the
run's retrieval on this machine. It never changes a result, and it makes no API call.

--qid prints the view of one question: the question, its gold value and gold chunks, the answer, and the chunks the
run retrieved. Each retrieved chunk is marked GOLD (a located gold chunk), has_value (its text writes the gold value,
read as value@k reads it), cited (the answer cited it) and same paper (it comes from the gold paper). Then comes the
gold chunk itself, with the chunks just before and after it in its paper. For a run whose search uses BM25, the view
also lists the question's tokens that the gold chunk shares and those it lacks.

--deep rebuilds the run's retriever from its config.json and searches the question again, 200 deep, to find where
the gold chunk really ranked. A hybrid run shows its two lists and their fusion, such as "BM25 #87, dense #9,
fused #14", and how the fused score was made. Dense reads the cached chunk embeddings (--cache-dir, default
<data>/cache/embeddings) or computes them on the CPU, and writes them to that cache. Loading the embedding model may
contact the Hugging Face Hub, unless HF_HUB_OFFLINE=1 is set.

--failures prints one summary line for each failed headline question, then the view of each. A question fails when
it is answerable and the answer is not correct, or unanswerable and the answer did not abstain. Figure-only
questions are left out. The verdicts come from the run's scores.jsonl when it exists. A search-only run has no
answers, so there a question fails when its located gold chunk is not in the top k.

--html writes the views into one local HTML page, with the full text of every chunk in collapsible blocks. The
default path is runs/<run_id>/inspect.html. The page holds paper text, so it stays local and is never committed.
When the page is inside a git work tree and git does not ignore it, the tool prints a loud warning.
It shows the failed questions, or every question with --all, or one question with --qid.

A run on the test split gets a banner at the top of every output: look at it, but do not tune on it.
"""

import argparse
import html
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from alloy_rag.chunking import Chunk, load_corpus
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever, make_retriever
from alloy_rag.run_slice import add_contexts, data_fingerprint

# The corpus check and the number reader are the scorer's own, so this tool reads them exactly as the scorer does.
from alloy_rag.score import UNRANKED_RETRIEVERS, corpus_warning, run_retriever
from alloy_rag.scoring import LABEL, WRITTEN_NUMBER, is_match, numbers_in, score_answer
from alloy_rag.tokenize import tokenize

# How deep --deep searches each list. The hybrid fuses only the top 100 of each list, so 200 shows what it missed.
DEEP_DEPTH = 200
PREVIEW_WORDS = 12
GOLD_PREVIEW_WORDS = 25
TEST_BANNER = "TEST SPLIT — look, do not tune (see analysis/PREREGISTRATION.md)"
TEST2_BANNER = "TEST2 SPLIT, silver labels — look, do not tune (see analysis/PREREGISTRATION-test2.md)"


def banner(split: str) -> str | None:
    """The warning banner for a guarded split, or None for dev. Example: banner("test2") is TEST2_BANNER."""
    return {"test": TEST_BANNER, "test2": TEST2_BANNER}.get(split)


# The retrievers whose search reads BM25 tokens, so the token overlap explains part of their ranking.
BM25_RETRIEVERS = ("bm25", "hybrid", "hybrid_rerank")
# The rank bins of the failures summary. The first bin is the run's own top k.
RANK_BINS = ((11, 20), (21, 50))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    inspection = load_inspection(args.run, args.data, args.contexts)
    deep = None
    if args.deep:
        deep = inspection.deep_ranker(args.cache_dir or args.data / "cache" / "embeddings", args.device)
    if args.qid:
        if args.qid not in inspection.answers:
            raise SystemExit(f"run {args.run} has no answer line for {args.qid}")
        qids = [args.qid]
    else:
        qids = list(inspection.answers) if args.all else failed_qids(inspection)
    views = [question_view(inspection, qid, deep) for qid in qids]

    top_banner = banner(inspection.split)
    lines = [top_banner] if top_banner else []
    lines += [f"note: {note}" for note in inspection.notes]
    if args.html is not None:
        path = Path(args.html) if args.html else args.run / "inspect.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_html(inspection, views), encoding="utf-8")
        lines += summary_lines(inspection, views)
        lines.append(f"wrote {path} with {len(views)} questions. It holds paper text: keep it local.")
        warning = commit_warning(path)
        if warning:
            lines.append(warning)
    else:
        if not args.qid:
            lines += [*summary_lines(inspection, views), ""]
        lines += [render_text(view) for view in views]
    print("\n".join(lines))


def commit_warning(path: Path) -> str | None:
    """A loud warning when git could commit the HTML page: it is inside a git work tree, and git does not ignore it.

    The page holds the full text of copyrighted papers, so it must never be committed. `git check-ignore` exits with 0
    when git ignores the path (runs/ is in .gitignore), with 1 when the path is in a work tree and not ignored, and
    with 128 when it is not in a work tree at all. Only 1 gets the warning. The page's folder must exist.
    """
    try:
        check = subprocess.run(
            ["git", "-C", str(path.parent), "check-ignore", "-q", path.name], capture_output=True, check=False
        )
    except FileNotFoundError:  # git is not installed, so nothing can be committed
        return None
    if check.returncode != 1:
        return None
    return (
        f"!!! WARNING: {path} is inside a git work tree and git does not ignore it. The page holds paper text: "
        "never commit it. Write it under runs/, or outside the repository. !!!"
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="the run folder, runs/<run_id>")
    parser.add_argument("--data", type=Path, required=True, help="folder with papers/ and questions.jsonl")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--qid", help="show this one question")
    which.add_argument("--failures", action="store_true", help="show every failed headline question")
    which.add_argument("--all", action="store_true", help="show every question of the run")
    parser.add_argument("--deep", action="store_true", help="rebuild the search and find the gold chunk's true rank")
    parser.add_argument(
        "--html", nargs="?", const="", metavar="PATH", help="write a local HTML page (default runs/<id>/inspect.html)"
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="default <data>/cache/embeddings")
    parser.add_argument("--device", default=None, help="where the embedding model runs; default the run's device")
    parser.add_argument("--contexts", type=Path, default=None, help="the run's contexts file, if it moved")
    args = parser.parse_args(argv)
    if not (args.qid or args.failures or args.all or args.html is not None):
        parser.error("one of --qid, --failures, --all or --html is needed")
    return args


# --- Loading a run ---


@dataclass
class Inspection:
    """One run, with everything its views need.

    answers and rows (the scorer's row of each question) are keyed by qid, in qid order. chunks are the run's own
    chunks: its chunking, with its contexts when the run used them. notes are warnings to print first.
    deep_blocked says why the run's search cannot be rebuilt, or is None when it can.
    """

    run_dir: Path
    config: dict
    retriever: str
    split: str
    k: int
    answers: dict[str, dict]
    rows: dict[str, dict]
    questions: dict[str, dict]
    chunks: list[Chunk]
    chunks_by_id: dict[str, Chunk]
    by_paper: dict[str, list[Chunk]]
    notes: list[str]
    deep_blocked: str | None
    has_answers: bool

    def deep_ranker(self, cache_dir: Path | None, device: str | None = None) -> "DeepRanker":
        """The run's retriever, rebuilt here with its own settings: retriever, chunks, contexts, dense weight
        and family names.

        The device is the run's own unless one is given. When the search cannot be rebuilt, the ranker only
        carries the reason, and every view shows it.
        """
        if self.deep_blocked:
            return DeepRanker(None, skipped=self.deep_blocked)
        args = self.config["args"]
        retriever = make_retriever(
            self.retriever,
            self.chunks,
            cache_dir=cache_dir,
            device=device or args.get("device", "cpu"),
            dense_weight=args.get("dense_weight", 1.0),
            family_names=args.get("family_names", False),
        )
        return DeepRanker(retriever)


def load_inspection(run_dir: Path, data_dir: Path, contexts: Path | None = None) -> Inspection:
    """Read the run folder and the data, and load the corpus as the run chunked it.

    contexts is the run's contexts file, when it is no longer at the path that config.json records.
    """
    config = _read_json(run_dir / "config.json")
    answers = {line["qid"]: line for line in _read_lines(run_dir / "answers.jsonl")}
    answers = dict(sorted(answers.items()))
    questions = {record["qid"]: record for record in _read_lines(data_dir / "questions.jsonl")}
    missing = [qid for qid in answers if qid not in questions]
    if missing:
        raise SystemExit(f"{data_dir / 'questions.jsonl'} has no question {', '.join(missing)}; is it the run's data?")

    notes = []
    if config.get("data_sha256") != data_fingerprint(data_dir):
        notes.append(f"the data files changed since run {run_dir.name}: chunks and gold chunks may not be the run's")
    chunks = load_corpus(data_dir, config["args"].get("chunking", "section"))
    warning = corpus_warning(run_dir.name, config.get("corpus", {}), chunks)
    if warning:
        notes.append(warning)
    chunks, deep_blocked = _with_run_contexts(chunks, config, data_dir, contexts, notes)
    retriever = run_retriever(config)
    if retriever in UNRANKED_RETRIEVERS:
        deep_blocked = f"the {retriever} row does not search, so there is no rank to rebuild"

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    by_paper = chunks_by_paper(chunks)
    has_answers = any("not_found" in line for line in answers.values())
    if not has_answers:
        notes.append("this run has no answers, so a failure here means the located gold chunk is not in the top k")
    run_k = 0 if retriever in UNRANKED_RETRIEVERS else config["args"]["k"]
    rows = _score_rows(run_dir, answers, questions, chunks_by_id, by_paper, run_k)
    return Inspection(
        run_dir=run_dir,
        config=config,
        retriever=retriever,
        split=config["args"]["split"],
        k=config["args"]["k"],
        answers=answers,
        rows=rows,
        questions=questions,
        chunks=chunks,
        chunks_by_id=chunks_by_id,
        by_paper=by_paper,
        notes=notes,
        deep_blocked=deep_blocked,
        has_answers=has_answers,
    )


def _with_run_contexts(
    chunks: list[Chunk], config: dict, data_dir: Path, override: Path | None, notes: list[str]
) -> tuple[list[Chunk], str | None]:
    """The chunks with the run's contexts, and the reason the deep rank must be skipped, if any.

    The run's retriever indexed the contexts, so a search rebuilt without them would rank other text. So when the
    contexts file is missing here, or is not the file the run used (its hash differs), the chunks stay without
    contexts and the deep rank is skipped. The rest of the view still works, because chunk ids and bodies do not
    depend on the contexts. A relative path is tried as it is, then from the folder that holds the data folder,
    because run_slice is run from the repository root.
    """
    record = config.get("contexts")
    if not record:
        return chunks, None
    recorded = Path(record["path"])
    candidates = [override] if override else [recorded, data_dir.parent / recorded]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        reason = f"the run indexed the contexts in {record['path']}, which is not here (pass --contexts PATH)"
        notes.append(f"{reason}; deep rank skipped")
        return chunks, reason
    try:
        with_context, found = add_contexts(chunks, path)
    except SystemExit as error:
        notes.append(f"the contexts in {path} do not fit these chunks ({error}); deep rank skipped")
        return chunks, f"the contexts in {path} do not fit these chunks"
    if found["sha256"] != record.get("sha256"):
        reason = f"{path} is not the contexts file the run used (hash {found['sha256']}, run {record.get('sha256')})"
        notes.append(f"{reason}; deep rank skipped")
        return chunks, reason
    return with_context, None


def _score_rows(
    run_dir: Path,
    answers: dict[str, dict],
    questions: dict[str, dict],
    chunks_by_id: dict[str, Chunk],
    by_paper: dict[str, list[Chunk]],
    run_k: int,
) -> dict[str, dict]:
    """The scorer's row of each question: from scores.jsonl when the run was scored, else scored here the same way."""
    path = run_dir / "scores.jsonl"
    saved = {row["qid"]: row for row in _read_lines(path)} if path.exists() else {}
    rows = {}
    for qid, line in answers.items():
        if qid in saved:
            rows[qid] = saved[qid]
        else:
            gold_ids = locate_gold_chunks(questions[qid], by_paper)
            rows[qid] = score_answer(questions[qid], line, chunks_by_id, gold_ids, run_k)
    return rows


# --- Failures ---


def failed_qids(inspection: Inspection) -> list[str]:
    """The failed headline questions, in qid order. Figure-only questions are never in the headline.

    With answers, a question fails when it is answerable and not correct, or unanswerable and not abstained. A
    search-only run has no answers, so there a question fails when its located gold chunk is not in the top k. A
    question with no located gold chunk cannot fail that way.
    """
    failed = []
    for qid, row in inspection.rows.items():
        if row["figure_only"]:
            continue
        if inspection.has_answers:
            fails = not row["correct"] if row["answerable"] else not row["abstained"]
        else:
            retrieved = inspection.answers[qid]["retrieved_chunk_ids"]
            fails = bool(row["gold_chunk_ids"]) and not any(cid in row["gold_chunk_ids"] for cid in retrieved)
        if fails:
            failed.append(qid)
    return failed


# --- The gold value in a text ---


def gold_value_spans(question: dict, text: str) -> list[tuple[int, int]]:
    """Where the text writes the question's gold value, as (start, end) positions.

    The numbers are read as value@k reads them (scoring._value_in_chunks): the scorer's number reader, its D10
    tolerance, the sign ignored, and the label numbers left out (citations such as [12], "Table 2", list numbers).
    An unanswerable question has no gold value, so it gets no span.
    """
    if not question["answerable"] or question["gold_value"] is None:
        return []
    gold = abs(question["gold_value"])
    labels = [match.span() for match in LABEL.finditer(text)]
    spans = []
    for match in WRITTEN_NUMBER.finditer(text):
        if any(start < match.end() and match.start() < end for start, end in labels):
            continue
        if any(is_match(number, gold, question["qualifier"]) for number in numbers_in(match.group())):
            spans.append(match.span())
    return spans


def has_gold_value(question: dict, text: str) -> bool:
    return bool(gold_value_spans(question, text))


# --- The deep rank ---


class DeepRanker:
    """The run's retriever rebuilt here, and each list it fuses, so a question can be searched again DEEP_DEPTH deep.

    lists holds (label, retriever) pairs in display order, and the last one is the run's own retriever. A hybrid run
    has BM25, dense and fused. A hybrid_rerank run adds reranked. skipped is the reason when nothing could be rebuilt.
    """

    def __init__(self, retriever, skipped: str | None = None):
        self.skipped = skipped
        self.lists = _labelled_lists(retriever) if retriever is not None else []
        self.hybrid = next((r for _, r in self.lists if isinstance(r, HybridRetriever)), None)
        self.reranker = next((r for _, r in self.lists if isinstance(r, RerankRetriever)), None)

    def ranks(self, query: str, gold_ids: list[str], stored_ids: list[str], k: int) -> dict:
        """Search the question again in every list, and find each gold chunk's rank (None when it is not there).

        rebuilt_matches_run says whether the rebuilt top k equals the top k stored in answers.jsonl. When it does
        not, the data, the code or the embeddings changed since the run, and the ranks may not be the run's.
        """
        if self.skipped:
            return {"skipped": self.skipped}
        found = {label: retriever.search(query, DEEP_DEPTH) for label, retriever in self.lists}
        ids = {label: [chunk.chunk_id for chunk, _ in results] for label, results in found.items()}
        own = ids[self.lists[-1][0]]
        deep = {
            "lists": list(ids),
            "ranks": {gold: {label: _rank(ids[label], gold) for label in ids} for gold in gold_ids},
            "absent": {label: self._absent(label, len(ids[label])) for label in ids},
            "rebuilt_matches_run": own[:k] == stored_ids[:k],
            "shared_with_run": len(set(own[:k]) & set(stored_ids[:k])),
            "k": k,
        }
        if self.hybrid is not None:
            # The k-th fused score is the bar the gold chunk had to pass, but only when the run kept the fused list.
            fused = found["fused"]
            cutoff = fused[k - 1][1] if self.lists[-1][0] == "fused" and len(fused) >= k else None
            deep["fusion"] = {gold: self._fusion(deep["ranks"][gold], cutoff) for gold in gold_ids}
        return deep

    def _fusion(self, ranks: dict[str, int | None], cutoff: float | None) -> dict:
        """How the hybrid made the gold chunk's fused score: one term w / (k_rrf + rank) for each list that has it.

        A list adds a term only when the chunk is in its top `depth` (100), because the hybrid fuses no deeper.
        cutoff is the fused score of the k-th chunk, the last one the run kept.
        """
        hybrid = self.hybrid
        terms = []
        for (label, _), weight in zip(_labelled_lists(hybrid)[:-1], hybrid.weights):
            rank = ranks[label]
            if rank is not None and rank <= hybrid.depth:
                terms.append({"label": label, "weight": weight, "rank": rank})
        score = sum(term["weight"] / (hybrid.k_rrf + term["rank"]) for term in terms)
        return {"terms": terms, "score": score, "cutoff": cutoff, "k_rrf": hybrid.k_rrf, "depth": hybrid.depth}

    def _absent(self, label: str, found: int) -> str:
        """What a missing rank means in this list."""
        if label == "fused":
            return "unranked"
        if label == "reranked":
            return f"unranked (outside the fused top {self.reranker.top_n})"
        if label == "BM25" and found < DEEP_DEPTH:
            return "no shared token"
        return f">{DEEP_DEPTH}"


def _labelled_lists(retriever) -> list[tuple[str, object]]:
    """The lists a retriever is made of, each with its label, ending with the retriever itself."""
    if isinstance(retriever, RerankRetriever):
        return [*_labelled_lists(retriever.base), ("reranked", retriever)]
    if isinstance(retriever, HybridRetriever):
        return [*(pair for part in retriever.retrievers for pair in _labelled_lists(part)), ("fused", retriever)]
    if isinstance(retriever, BM25Retriever):
        return [("BM25", retriever)]
    if isinstance(retriever, DenseRetriever):
        return [("dense", retriever)]
    return [(type(retriever).__name__, retriever)]


def _rank(ids: list[str], chunk_id: str) -> int | None:
    return ids.index(chunk_id) + 1 if chunk_id in ids else None


# --- The question view ---


def question_view(inspection: Inspection, qid: str, deep: DeepRanker | None = None) -> dict:
    """Everything the text and HTML views show for one question, as plain data."""
    question = inspection.questions[qid]
    line = inspection.answers[qid]
    gold_ids = locate_gold_chunks(question, inspection.by_paper)
    retrieved_ids = line["retrieved_chunk_ids"]
    scores = line.get("retrieved_scores") or [None] * len(retrieved_ids)
    cited = set(line.get("cited_chunk_ids") or [])
    retrieved = []
    for rank, (chunk_id, score) in enumerate(zip(retrieved_ids, scores), start=1):
        chunk = inspection.chunks_by_id.get(chunk_id)
        retrieved.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "score": score,
                "gold": chunk_id in gold_ids,
                "has_value": chunk is not None and has_gold_value(question, chunk.body),
                "cited": chunk_id in cited,
                "same_paper": chunk_id.rsplit("::", 1)[0] == question["paper_id"],
                "section": chunk.section if chunk else None,
                "preview": _first_words(chunk.body, PREVIEW_WORDS) if chunk else "(not in the corpus loaded now)",
                "chunk": chunk,
            }
        )
    with_tokens = inspection.retriever in BM25_RETRIEVERS
    return {
        "qid": qid,
        "question": question,
        "answer": line if "not_found" in line else None,
        "verdict": _verdict(inspection.rows[qid]),
        "k": inspection.k,
        "gold_chunk_ids": gold_ids,
        "gold_rank_in_run": next((row["rank"] for row in retrieved if row["gold"]), None),
        "retrieved": retrieved,
        "gold_chunks": [_gold_chunk(inspection, question, gold, retrieved_ids, with_tokens) for gold in gold_ids],
        "deep": None if deep is None else deep.ranks(question["question"], gold_ids, retrieved_ids, inspection.k),
    }


def _gold_chunk(
    inspection: Inspection, question: dict, chunk_id: str, retrieved_ids: list[str], with_tokens: bool
) -> dict:
    """One gold chunk: its header, first words and value, the chunks before and after it, and the shared tokens."""
    chunk = inspection.chunks_by_id[chunk_id]
    paper = inspection.by_paper[chunk.paper_id]
    index = paper.index(chunk)
    return {
        "chunk_id": chunk_id,
        "chunk": chunk,
        "header": chunk.header,
        "preview": _first_words(chunk.body, GOLD_PREVIEW_WORDS),
        "has_value": has_gold_value(question, chunk.body),
        "retrieved_rank": _rank(retrieved_ids, chunk_id),
        "before": _neighbour(paper[index - 1], retrieved_ids) if index > 0 else None,
        "after": _neighbour(paper[index + 1], retrieved_ids) if index + 1 < len(paper) else None,
        "tokens": token_overlap(question["question"], chunk) if with_tokens else None,
    }


def _neighbour(chunk: Chunk, retrieved_ids: list[str]) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "chunk": chunk,
        "section": chunk.section,
        "preview": _first_words(chunk.body, PREVIEW_WORDS),
        "retrieved_rank": _rank(retrieved_ids, chunk.chunk_id),
    }


def token_overlap(question: str, chunk: Chunk) -> dict[str, list[str]]:
    """The question's BM25 tokens that the chunk's indexed text has (shared) and lacks (missing), in question order."""
    chunk_tokens = set(tokenize(chunk.index_text))
    question_tokens = list(dict.fromkeys(tokenize(question)))
    return {
        "shared": [token for token in question_tokens if token in chunk_tokens],
        "missing": [token for token in question_tokens if token not in chunk_tokens],
    }


def _verdict(row: dict) -> str:
    """The scorer's verdict on the answer, in words."""
    if "correct" not in row:
        return "no answer (a search-only run)"
    if not row["answerable"]:
        return "correct: abstained" if row["correct"] else "wrong: answered an unanswerable question"
    if row["correct"]:
        return "correct"
    if row["abstained"]:
        return "wrong: abstained on an answerable question"
    if row.get("wrong_state"):
        return "wrong: the value of the same alloy in another state"
    return "wrong value"


def _first_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + ("…" if len(words) > n else "")


# --- Text ---


def summary_lines(inspection: Inspection, views: list[dict]) -> list[str]:
    """One line per question: qid, the gold chunk in the top k, its deep rank if any, the answer and not_found.

    With deep ranks, a last line counts the questions by the rank of their best gold chunk.
    """
    lines = []
    for view in views:
        parts = [view["qid"], f"gold in top {view['k']}: {_gold_in_top_k(view)}"]
        best = _best_deep(view)
        if best:
            parts.append(f"deep: {best}")
        answer = view["answer"]
        if answer is None:
            parts.append("answer: none (a search-only run)")
        else:
            parts += [f"answer: {_value_text(answer)}", f"not_found {str(answer['not_found']).lower()}"]
        lines.append("  ".join(parts))
    if views and any(view["deep"] and "ranks" in view["deep"] for view in views):
        lines.append(_rank_distribution(views, inspection.k))
    return lines


def _gold_in_top_k(view: dict) -> str:
    if not view["gold_chunk_ids"]:
        return "no gold chunk located"
    rank = view["gold_rank_in_run"]
    if rank and rank > view["k"]:  # a second try, and v2 with neighbours, pass on more than k chunks
        return f"no, but passed on at #{rank}"
    return f"#{rank}" if rank else "no"


def _best_gold(view: dict) -> str | None:
    """The gold chunk with the best rank in the run's own rebuilt list, or None without deep ranks."""
    deep = view["deep"]
    if not deep or "ranks" not in deep or not deep["ranks"]:
        return None
    own = deep["lists"][-1]
    return min(deep["ranks"], key=lambda gold: (deep["ranks"][gold][own] or float("inf"), gold))


def _best_deep(view: dict) -> str | None:
    gold = _best_gold(view)
    return _ranks_text(view["deep"], gold) if gold else None


def _ranks_text(deep: dict, gold: str) -> str:
    """'BM25 #87, dense #9, fused #14' for one gold chunk."""
    ranks = deep["ranks"][gold]
    return ", ".join(
        f"{label} #{ranks[label]}" if ranks[label] else f"{label} {deep['absent'][label]}" for label in deep["lists"]
    )


def _rank_distribution(views: list[dict], k: int) -> str:
    """How many questions have their best gold chunk in the top k, in each RANK_BINS bin, and beyond.

    The rank is the one in the run's own rebuilt list. A question with no located gold chunk is counted apart.
    """
    counts = {"top": 0, **{bin_: 0 for bin_ in RANK_BINS}, "beyond": 0, "none": 0}
    for view in views:
        gold = _best_gold(view)
        if gold is None:
            counts["none"] += 1
            continue
        rank = view["deep"]["ranks"][gold][view["deep"]["lists"][-1]]
        if rank is not None and rank <= k:
            counts["top"] += 1
            continue
        bin_ = next((b for b in RANK_BINS if rank is not None and b[0] <= rank <= b[1]), "beyond")
        counts[bin_] += 1
    bins = ", ".join(f"{low}-{high}: {counts[(low, high)]}" for low, high in RANK_BINS)
    beyond = RANK_BINS[-1][1]
    return (
        f"best gold rank in the rebuilt search: top {k}: {counts['top']}, {bins}, over {beyond} or unranked: "
        f"{counts['beyond']}, no gold chunk located: {counts['none']}"
    )


def render_text(view: dict) -> str:
    """The text view of one question."""
    question = view["question"]
    kind = ", ".join(
        part
        for part in (
            question["split"],
            question["source_type"] or "no source",
            "answerable" if question["answerable"] else "unanswerable",
            "figure-only" if question["figure_only"] else "",
        )
        if part
    )
    lines = [
        f"== {view['qid']} ({kind}) ==",
        f"question: {question['question']}",
        f"gold: {_gold_text(question)}   source: {question['source'] or '-'}",
        f"gold chunks: {', '.join(view['gold_chunk_ids']) or 'none located'}",
        _answer_text(view["answer"]),
        f"verdict: {view['verdict']}",
        "",
        f"retrieved: {len(view['retrieved'])} chunks, gold in top {view['k']}: {_gold_in_top_k(view)}",
    ]
    for row in view["retrieved"]:
        score = "-" if row["score"] is None else f"{row['score']:.4g}"
        flags = "  ".join(_flags(row))
        lines.append(f"  #{row['rank']:<3} {score:<8} {row['chunk_id']}  {flags}".rstrip())
        lines.append(f"        [{row['section'] or '?'}] {row['preview']}")
    for gold in view["gold_chunks"]:
        lines += ["", *_gold_lines(gold)]
    if view["deep"] is not None:
        lines += ["", *_deep_lines(view["deep"])]
    return "\n".join(lines) + "\n"


def _flags(row: dict) -> list[str]:
    names = (("gold", "GOLD"), ("has_value", "has_value"), ("cited", "cited"), ("same_paper", "same paper"))
    return [text for field, text in names if row[field]]


def _gold_text(question: dict) -> str:
    if question["gold_value"] is None:
        return "none (unanswerable)"
    qualifier = f" ({question['qualifier']})" if question["qualifier"] else ""
    return f"{question['gold_value']} {question['gold_unit']}{qualifier}"


def _answer_text(answer: dict | None) -> str:
    if answer is None:
        return "answer: none (a search-only run)"
    cited = ", ".join(answer.get("cited_chunk_ids") or []) or "none"
    return (
        f"answer: {_value_text(answer)}  not_found {str(answer['not_found']).lower()}  cited {cited}  "
        f"stop_reason {answer.get('stop_reason')}  error {answer.get('error') or 'none'}"
    )


def _value_text(answer: dict) -> str:
    return "none" if answer["value"] is None else f"{answer['value']} {answer['unit'] or ''}".rstrip()


def _retrieved_text(rank: int | None) -> str:
    return f"retrieved #{rank}" if rank else "not retrieved"


def _gold_lines(gold: dict) -> list[str]:
    value = ", has_value" if gold["has_value"] else ""
    chunk = gold["chunk"]
    lines = [
        f"gold chunk {gold['chunk_id']} ({chunk.kind}{value}): {_retrieved_text(gold['retrieved_rank'])}",
        f"  {gold['header']}",
        f"  {gold['preview']}",
    ]
    for side in ("before", "after"):
        neighbour = gold[side]
        if neighbour is None:
            lines.append(f"  {side}: none (the {'first' if side == 'before' else 'last'} chunk of its paper)")
        else:
            lines.append(
                f"  {side}: {neighbour['chunk_id']} ({_retrieved_text(neighbour['retrieved_rank'])}) "
                f"[{neighbour['section']}] {neighbour['preview']}"
            )
    if gold["tokens"] is not None:
        lines.append(f"  BM25 tokens shared with the question: {' '.join(gold['tokens']['shared']) or 'none'}")
        lines.append(f"  question tokens missing from it: {' '.join(gold['tokens']['missing']) or 'none'}")
    return lines


def _deep_lines(deep: dict) -> list[str]:
    if "skipped" in deep:
        return [f"deep rank skipped: {deep['skipped']}"]
    lines = [f"deep rank (the run's search rebuilt here, each list {DEEP_DEPTH} deep):"]
    if not deep["ranks"]:
        lines.append("  no gold chunk located, so there is nothing to rank")
    for gold in deep["ranks"]:
        lines.append(f"  {gold}: {_ranks_text(deep, gold)}")
        if "fusion" in deep:
            lines.append(f"    {_fusion_text(deep['fusion'][gold], deep['k'])}")
    if not deep["rebuilt_matches_run"]:
        lines.append(
            f"  note: the rebuilt top {deep['k']} differs from the run's stored top {deep['k']} "
            f"({deep['shared_with_run']} shared): these ranks may not be the run's"
        )
    return lines


def _fusion_text(fusion: dict, k: int) -> str:
    """'fused score 0.02512 = 1/(60+87) + 1/(60+9); the fused #10 scored 0.02438'."""
    if not fusion["terms"]:
        text = f"not fused: the hybrid fuses only the top {fusion['depth']} of each list, and it is in neither"
    else:
        terms = " + ".join(f"{term['weight']:g}/({fusion['k_rrf']}+{term['rank']})" for term in fusion["terms"])
        text = f"fused score {fusion['score']:.5f} = {terms}"
    if fusion["cutoff"] is not None:
        text += f"; the fused #{k} scored {fusion['cutoff']:.5f}"
    if len(fusion["terms"]) == 1:
        text += f" (a list adds nothing past its top {fusion['depth']})"
    return text


# --- HTML ---

CSS = """
:root { --bg: #ffffff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dedee3; --gold: #b7791f; --gold-bg: #fff7e0;
  --mark: #ffe066; --banner: #b42318; --code-bg: #f5f5f7; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161618; --fg: #ececf0; --muted: #a0a0a8; --line: #38383d; --gold: #f0b429; --gold-bg: #2e2612;
    --mark: #8a6d00; --banner: #ff6b5b; --code-bg: #222226; }
}
body { background: var(--bg); color: var(--fg); font: 15px/1.5 -apple-system, system-ui, sans-serif;
  max-width: 980px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.4em; } h2 { font-size: 1.2em; margin-top: 2.5em; border-top: 1px solid var(--line);
  padding-top: 1em; } h3 { font-size: 1em; margin-bottom: 0.3em; }
.banner { border: 2px solid var(--banner); color: var(--banner); font-weight: 700; padding: 8px 12px; }
.muted { color: var(--muted); } code { background: var(--code-bg); padding: 0 3px; border-radius: 3px; }
table.facts td { padding: 2px 12px 2px 0; vertical-align: top; } table.facts td:first-child { color: var(--muted); }
details { border: 1px solid var(--line); border-radius: 6px; margin: 4px 0; padding: 4px 8px; }
details.gold { border-left: 5px solid var(--gold); background: var(--gold-bg); }
summary { cursor: pointer; } pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 13px; }
.flag { font-size: 12px; border: 1px solid var(--line); border-radius: 9px; padding: 0 6px; margin-left: 4px; }
.flag.GOLD { border-color: var(--gold); color: var(--gold); font-weight: 700; }
mark { background: var(--mark); color: inherit; }
ol.toc li { margin: 2px 0; }
"""


def render_html(inspection: Inspection, views: list[dict]) -> str:
    """One self-contained local page: no scripts and no external files, only inline CSS."""
    run = inspection.run_dir.name
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Inspect {_e(run)}</title><style>{CSS}</style></head><body>",
    ]
    if banner(inspection.split):
        parts.append(f'<p class="banner">{_e(banner(inspection.split))}</p>')
    parts.append(f"<h1>Inspect run {_e(run)}</h1>")
    parts.append(
        f'<p class="muted">retriever {_e(inspection.retriever)}, k {inspection.k}, split {_e(inspection.split)}, '
        f"{len(views)} questions. Local only: this page holds paper text.</p>"
    )
    parts += [f'<p class="muted">note: {_e(note)}</p>' for note in inspection.notes]
    summaries = summary_lines(inspection, views)
    parts.append('<ol class="toc">')
    for view, summary in zip(views, summaries):
        rest = summary.removeprefix(view["qid"])
        parts.append(f'<li><a href="#{_e(view["qid"])}">{_e(view["qid"])}</a>{_e(rest)}</li>')
    parts.append("</ol>")
    if len(summaries) > len(views):
        parts.append(f'<p class="muted">{_e(summaries[-1])}</p>')
    parts += [_question_html(view) for view in views]
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def _question_html(view: dict) -> str:
    question = view["question"]
    facts = [
        ("question", _e(question["question"])),
        ("gold", f"{_e(_gold_text(question))}, source {_e(question['source'] or '-')}"),
        ("gold chunks", ", ".join(f"<code>{_e(gold)}</code>" for gold in view["gold_chunk_ids"]) or "none located"),
        ("answer", _e(_answer_text(view["answer"]).removeprefix("answer: "))),
        ("verdict", _e(view["verdict"])),
        ("gold in top k", _e(_gold_in_top_k(view))),
    ]
    rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in facts)
    parts = [
        f'<section id="{_e(view["qid"])}">',
        f'<h2>{_e(view["qid"])} <span class="muted">{_e(view["verdict"])}</span></h2>',
        f'<table class="facts">{rows}</table>',
        f"<h3>Retrieved ({len(view['retrieved'])})</h3>",
    ]
    for row in view["retrieved"]:
        score = "-" if row["score"] is None else f"{row['score']:.4g}"
        flags = "".join(f'<span class="flag {flag.split()[0]}">{_e(flag)}</span>' for flag in _flags(row))
        summary = (
            f'#{row["rank"]} <span class="muted">{score}</span> <code>{_e(row["chunk_id"])}</code>{flags} '
            f'<span class="muted">[{_e(row["section"] or "?")}]</span> {_e(row["preview"])}'
        )
        parts.append(_chunk_details(summary, row["chunk"], question, row["gold"]))
    for gold in view["gold_chunks"]:
        parts.append(_gold_html(gold, question))
    if view["deep"] is not None:
        parts.append("<h3>Deep rank</h3>")
        parts.append(f"<pre>{_e(chr(10).join(_deep_lines(view['deep'])))}</pre>")
    parts.append("</section>")
    return "\n".join(parts)


def _gold_html(gold: dict, question: dict) -> str:
    value = " has_value" if gold["has_value"] else ""
    summary = (
        f'<code>{_e(gold["chunk_id"])}</code> <span class="flag GOLD">GOLD</span>{_e(value)} '
        f"{_e(_retrieved_text(gold['retrieved_rank']))}"
    )
    parts = [f"<h3>Gold chunk {_e(gold['chunk_id'])}</h3>", _chunk_details(summary, gold["chunk"], question, True)]
    for side in ("before", "after"):
        neighbour = gold[side]
        if neighbour is None:
            parts.append(f'<p class="muted">{side}: none</p>')
            continue
        summary = (
            f"{side}: <code>{_e(neighbour['chunk_id'])}</code> {_e(_retrieved_text(neighbour['retrieved_rank']))} "
            f'<span class="muted">[{_e(neighbour["section"])}]</span> {_e(neighbour["preview"])}'
        )
        parts.append(_chunk_details(summary, neighbour["chunk"], question, False))
    if gold["tokens"] is not None:
        shared = " ".join(gold["tokens"]["shared"]) or "none"
        missing = " ".join(gold["tokens"]["missing"]) or "none"
        parts.append(f"<p>BM25 tokens shared with the question: <code>{_e(shared)}</code><br>")
        parts.append(f"question tokens missing from it: <code>{_e(missing)}</code></p>")
    return "\n".join(parts)


def _chunk_details(summary_html: str, chunk: Chunk | None, question: dict, gold: bool) -> str:
    """A collapsible block: the summary line, then the chunk's full indexed text with the gold value marked."""
    css = ' class="gold"' if gold else ""
    text = _marked(chunk.index_text, question) if chunk else "(not in the corpus loaded now)"
    return f"<details{css}><summary>{summary_html}</summary><pre>{text}</pre></details>"


def _marked(text: str, question: dict) -> str:
    """The text, escaped for HTML, with each place that writes the gold value inside <mark>."""
    parts, start = [], 0
    for begin, end in gold_value_spans(question, text):
        parts += [_e(text[start:begin]), f"<mark>{_e(text[begin:end])}</mark>"]
        start = end
    parts.append(_e(text[start:]))
    return "".join(parts)


def _e(text: str) -> str:
    return html.escape(str(text))


# --- Files ---


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
