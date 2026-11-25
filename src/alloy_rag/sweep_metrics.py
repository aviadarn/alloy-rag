"""The part of the retrieval v2 sweep that decides a row's results: what it searches, what it retrieves, and every
number computed from that. sweep.py holds the grids, the command line, the files and the report.

The split exists for the sweep's code fingerprint (sweep.CODE_FILES). This module is in it, with every module it
uses, so an edit here makes the next sweep compute its finished rows again. An edit to the report in sweep.py does
not, because the report is written again from sweep.json on every call anyway.

The metrics use the scorer's own rules, so they mean what score.py means (scoring.py explains them):

- Every dev question is searched, but the metrics cover only the headline questions: figure-only questions are left
  out. hit@k (and MRR, hit@ctx) need a located gold chunk, and value@k (and value@ctx) an answerable question.
- hit@1, hit@5, hit@10 and value@1, value@5, value@10, from scoring.score_answer and scoring.summary_metrics.
- MRR@10: 1 / the rank of the first gold chunk in the top 10, or 0 when none is there, averaged over the questions.
  Example: gold first at rank 4 gives 0.25 for that question.
- hit@ctx and value@ctx: the same checks over the whole returned list, which is longer than 10 only for S3 (k + 10),
  S3-ctrl (k = 20), the ALL rows and BEST.
- The mean number of chunks returned, and the mean number of index tokens, per headline question: the BM25 tokens
  (tokenize.py) of each returned chunk's full text, header, context and body. They show how much text a row hands on.
- compare: the questions whose hit@ctx is won and lost against a baseline row, and the paired paper-level bootstrap of
  the difference (bootstrap.paired_bootstrap, B = 2000, seed 0) for hit@ctx, hit@10 and value@ctx.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from alloy_rag.bootstrap import paired_bootstrap
from alloy_rag.chunking import Chunk, load_corpus
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retrieval import RERANK_MODEL
from alloy_rag.retrieval_v2 import V2Retriever, V2Settings
from alloy_rag.run_slice import add_contexts, load_questions
from alloy_rag.scoring import _value_in_chunks, score_answer, summary_metrics
from alloy_rag.tokenize import tokenize

# MRR looks for the first gold chunk in the top 10 only, like hit@10.
MRR_DEPTH = 10
# The paired comparisons: B = 2000 resamples of the papers, seed 0, as in score.py (D19).
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
COMPARED_METRICS = {"hit@ctx": "hit_ctx", "hit@10": "hit10", "value@ctx": "value_ctx"}


@dataclass
class SweepInputs:
    """What every row of a sweep searches and is scored against.

    plain are the section chunks without any context. with_context are the same chunks with the contexts of the
    contexts file, or None when no row of this call indexes contexts. contexts is the record of that file (path,
    sha256, n_with_context), as run_slice writes it into config.json. gold_ids holds the located gold chunks of
    each question, by qid.
    """

    plain: list[Chunk]
    with_context: list[Chunk] | None
    contexts: dict | None
    questions: list[dict]
    gold_ids: dict[str, list[str]]

    def chunks_for(self, settings: V2Settings) -> list[Chunk]:
        """The chunks a row searches: with the contexts when it indexes them, and without any context otherwise."""
        return self.with_context if settings.context_in != "none" else self.plain


def load_inputs(data_dir: Path, contexts_path: Path | None, split: str) -> SweepInputs:
    """The chunks, the contexts (only when a path is given), the questions of the split and their gold chunks."""
    plain = load_corpus(data_dir, "section")
    with_context, contexts = add_contexts(plain, contexts_path) if contexts_path else (None, None)
    questions = load_questions(data_dir / "questions.jsonl", split, None)
    by_paper = chunks_by_paper(plain)
    gold_ids = {question["qid"]: locate_gold_chunks(question, by_paper) for question in questions}
    return SweepInputs(plain, with_context, contexts, questions, gold_ids)


def run_row(
    settings: V2Settings,
    k: int,
    inputs: SweepInputs,
    cache_dir: Path | None,
    device: str,
    models: dict[str, object],
) -> tuple[dict, list[dict]]:
    """Search every question with one row, and score it. Returns the row's result and its retrieved lines.

    models holds the models loaded so far, by model name. The row takes its models from there, and puts back any it
    had to load, so the next row that needs the same model does not load it again.
    """
    chunks = inputs.chunks_for(settings)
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
    for question in inputs.questions:
        results = retriever.search(question["question"], k)
        retrieved = [chunk.chunk_id for chunk, _ in results]
        lines.append(
            {
                "qid": question["qid"],
                "retrieved_chunk_ids": retrieved,
                "retrieved_scores": [round(score, 6) for _, score in results],
            }
        )
        gold = inputs.gold_ids[question["qid"]]
        scores.append(question_scores(question, retrieved, chunks_by_id, gold, k, token_counts))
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
