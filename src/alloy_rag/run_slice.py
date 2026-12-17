"""Run the thin slice: retrieval for each question and, with --llm, the answer step.

    uv run python -m alloy_rag.run_slice --data data --split dev --limit 20 --k 10 [--retriever bm25] [--llm]
        [--effort low] [--chunking section] [--dense-weight 1] [--family-names] [--retry-k 20] [--contexts PATH]
        [--v2 SETTINGS] [--run-id NAME]

The retriever is one of bm25 (the default), dense, hybrid, hybrid_rerank, none, agent and v2. none retrieves
nothing, which is the closed-book row. The dense ones cache the chunk embeddings in <data>/cache/embeddings unless
--cache-dir says otherwise. --dense-weight is the weight of dense in the hybrid's fusion (BM25 has weight 1).
--family-names makes BM25 read alloy names with an x, such as AlxCoCrFeNi (family_names.py). It is off by default, so
the published rows stay as they are. It was tested with hybrid, --contexts and --k 10 only
(analysis/RESULTS-family-names-answers.md).
--retry-k 20 asks a question again with 20 chunks when the answer is "not found", and keeps the second answer. It is off
by default and needs --llm. The line of such a question holds the chunks of the second call, the tokens of both calls
and "tries": 2. It was tested with hybrid, --contexts and --k 10 only (analysis/RESULTS-retry-not-found.md).

agent is the exploratory agent row (agent.py): the answer model searches the hybrid index up to 5 times, then
answers. It needs --llm, section chunks and no --contexts. Its retrieved_chunk_ids are the union of its searches, and
its timing.jsonl seconds cover the whole question, model turns included.

v2 is the exploratory retrieval v2 (retrieval_v2.py and analysis/EXPLORATORY-retrieval-v2.md), on dev only.
--v2 "embedder=large,neighbours=1" sets its switches; a switch left out keeps its default. It needs section chunks
and takes no --dense-weight. It needs --contexts unless context_in=none, and then it refuses them. With
neighbours=1, retrieved_chunk_ids holds up to k + 10 chunks; the scorer still reads only the first k for hit@k.
v2 on the test split is refused, with one exception: --prereg PATH names a pre-registration that git tracks with no
uncommitted change, that holds this run's --v2 settings in their fixed spelling and the line "k = 10", and the run's
--k is 10. config.json then records the file's path, hash and commit, and a resume must keep them.

Two reference rows are not real systems. oracle gives each question exactly its gold chunks and skips a question
with none. whole_paper gives each question every chunk of its gold paper, and caches the paper in the prompt. Both
need section chunks.
--chunking fixed cuts the papers into fixed windows instead of section-aware chunks.
--contexts PATH is the contextual retrieval row: it puts the context sentences that contextualize.py wrote into the
chunks, before the retriever indexes them. The answer model sees them too.

Writes runs/<run_id>/config.json, answers.jsonl (one line per question), timing.jsonl and cost.json. The oracle also
writes skipped.jsonl, the questions it skipped. Each line is appended as soon as its question is done, so a crash
keeps the finished work, and a rerun with the same run_id skips those questions. The retrieval seconds go in
timing.jsonl and not in answers.jsonl, because answers.jsonl is committed and two identical runs must give the same
lines, apart from the model's own output.
"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import anthropic

from alloy_rag.agent import agent_settings, run_agent
from alloy_rag.answer import MODEL, USD_PER_MILLION_TOKENS, answer_question
from alloy_rag.chunking import CHUNKING_STRATEGIES, Chunk, corpus_hash, load_corpus
from alloy_rag.contextualize import load_contexts, matching_contexts, with_contexts
from alloy_rag.retrieval import RETRIEVER_NAMES, QuestionAwareRetriever, Retriever, make_retriever, truncated_chunks
from alloy_rag.retrieval_v2 import DEV_ONLY, V2Retriever, V2Settings
from alloy_rag.splits import SPLITS, TEST_SPLITS, silver_lines

# A rerun that resumes a run must keep these, the same data files and the same code, or answers.jsonl would mix
# two runs.
# The device is in the list because a GPU can embed slightly differently than the CPU, and so retrieve other chunks.
SETTINGS_THAT_CHANGE_ANSWERS = (
    "data",
    "split",
    "k",
    "llm",
    "effort",
    "retriever",
    "device",
    "chunking",
    "dense_weight",
    "family_names",
    "retry_k",
    "v2",
)
# Only these modules decide what a question's answer line contains: the chunks, the retrievers, the gold chunk
# locator (the oracle row's retriever), the tokenizer (with family_names.py, and data/compositions.py, which both use),
# the prompt, the code that reads and applies the contexts, the agent loop, retrieval v2 with its query expansion (and
# data/aliases.py, which the expansion reads), and this file. The scorer, the unit code and
# the wording code run after the answers are saved. Editing them must not block resuming a paid run, which would pay
# again. Paths are relative to src/alloy_rag.
CODE_FILES_THAT_CHANGE_ANSWERS = (
    "answer.py",
    "retrieval.py",
    "chunking.py",
    "gold_chunks.py",
    "contextualize.py",
    "tokenize.py",
    "family_names.py",
    "agent.py",
    "retrieval_v2.py",
    "query_expansion.py",
    "run_slice.py",
    "data/compositions.py",
    "data/aliases.py",
)
# A second try only makes sense for a search that can return more chunks. v2 has its own pre-registered settings.
RETRY_RETRIEVERS = ("bm25", "dense", "hybrid", "hybrid_rerank")
# A v2 run on the test split must be pre-registered with this k, and its file must hold this line (see prereg_problem).
PREREG_K = 10
PREREG_K_LINE = f"k = {PREREG_K}"
# A test2 run also needs this line, so the pre-registration of the test split cannot open test2 by accident.
PREREG_SPLIT_LINE = "split = test2"
# --contexts stops the run when fewer chunks than this share have a non-empty context. A file written for another
# corpus, or a context run that did not finish, would otherwise mix chunks with and without context.
MIN_CONTEXT_COVERAGE = 0.99


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args)
    print(format_summary(summary, args))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with papers/ and questions.jsonl")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions of the split")
    parser.add_argument("--k", type=int, default=10, help="chunks retrieved per question")
    parser.add_argument(
        "--retriever", choices=[*RETRIEVER_NAMES, "agent", "v2"], default="bm25", help="none means closed book"
    )
    parser.add_argument("--chunking", choices=CHUNKING_STRATEGIES, default="section", help="fixed: 300-token windows")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="weight of dense in the hybrid's fusion")
    parser.add_argument(
        "--family-names", action="store_true", help="BM25 reads alloy names with an x (tested with hybrid and --k 10)"
    )
    parser.add_argument(
        "--retry-k", type=int, default=None, help='after "not found", ask again with this many chunks (tested: 20)'
    )
    parser.add_argument("--contexts", type=Path, default=None, help="a contexts file from contextualize.py")
    parser.add_argument("--v2", default=None, help='with --retriever v2: its switches, such as "embedder=large"')
    parser.add_argument(
        "--prereg", type=Path, default=None, help="with --retriever v2 --split test: its pre-registration"
    )
    parser.add_argument("--device", default="cpu", help="where the embedding and re-rank models run")
    parser.add_argument("--cache-dir", type=Path, default=None, help="default <data>/cache/embeddings")
    parser.add_argument("--llm", action="store_true", help="also ask the answer model")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="low")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    if args.contexts and args.chunking != "section":
        # The contexts are keyed by section chunk id. Fixed windows reuse the same id format ("<paper>::0003"), so
        # the contexts would silently attach to the wrong windows.
        parser.error("--contexts needs --chunking section: the contexts belong to section chunks")
    if args.retriever == "oracle" and args.chunking != "section":
        # The gold chunks are located with section rules: a table chunk must start with its caption, which a window
        # almost never does.
        parser.error(
            "--retriever oracle needs --chunking section: fixed windows locate almost no table chunks, "
            "so the oracle would skip most table questions"
        )
    if args.retriever == "whole_paper" and args.chunking != "section":
        parser.error(
            "--retriever whole_paper needs --chunking section: the windows hold the same text, with their overlaps "
            "repeated"
        )
    if args.retriever == "agent":
        # The agent row asks whether searching again beats one hybrid search, so it searches exactly the hybrid row's
        # index: section chunks, no contexts and the plain weight (--dense-weight is refused just below).
        if not args.llm:
            parser.error(
                "--retriever agent needs --llm: the agent is the answer model searching, so nothing runs without it"
            )
        if args.chunking != "section":
            parser.error("--retriever agent needs --chunking section: it searches the same chunks as the hybrid row")
        if args.contexts:
            parser.error("--retriever agent does not take --contexts: it searches the same chunks as the hybrid row")
    if args.retriever == "v2":
        _check_v2_args(parser, args)
    elif args.v2 is not None:
        parser.error("--v2 goes with --retriever v2")
    elif args.prereg is not None:
        parser.error("--prereg goes with --retriever v2 --split test: no other run is opened by a pre-registration")
    if args.dense_weight != 1.0 and args.retriever not in ("hybrid", "hybrid_rerank"):
        # Only the hybrid fuses two lists (hybrid_rerank fuses them before it re-ranks), so the weight would do nothing.
        parser.error("--dense-weight goes with --retriever hybrid or hybrid_rerank: no other retriever fuses lists")
    if args.family_names and args.retriever not in ("bm25", "hybrid", "hybrid_rerank"):
        parser.error("--family-names goes with --retriever bm25, hybrid or hybrid_rerank: it changes their BM25 list")
    if args.retry_k is not None:
        if args.retriever not in RETRY_RETRIEVERS:
            parser.error(f"--retry-k goes with --retriever {', '.join(RETRY_RETRIEVERS)}")
        if not args.llm:
            parser.error('--retry-k needs --llm: only an answer can be "not found"')
        if not 0 < args.k < args.retry_k:
            parser.error("--retry-k must be more than --k, and --k at least 1: the second try needs more chunks")
    return args


def _check_v2_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop on v2 arguments that make no sense, and write the v2 settings in their one fixed spelling.

    The fixed spelling names every switch in a fixed order, so "neighbours=1,embedder=large" and
    "embedder=large,neighbours=1" are the same run for the resume guard.
    """
    try:
        settings = V2Settings.parse(args.v2 or "")
    except ValueError as error:
        parser.error(f"--v2: {error}")
    if args.split in TEST_SPLITS:
        if args.prereg is None:
            parser.error(
                f"{DEV_ONLY}. A run on a test split (test or test2) needs --prereg PATH, "
                "a committed pre-registration of its settings"
            )
        problem = prereg_problem(args.prereg, settings.as_string(), args.k, args.split)
        if problem:
            parser.error(f"--prereg: {problem}")
    elif args.prereg is not None:
        parser.error("--prereg goes with --split test or test2: a dev run is exploratory and needs no pre-registration")
    if args.chunking != "section":
        parser.error("--retriever v2 needs --chunking section: neighbours and table rows follow the section chunks")
    if args.dense_weight != 1.0:
        parser.error("--retriever v2 does not take --dense-weight: its rrf fusion weighs BM25 and dense 1 and 1")
    if settings.context_in != "none" and not args.contexts:
        parser.error(
            f"--retriever v2 with context_in={settings.context_in} needs --contexts: it indexes the chunk contexts"
        )
    if settings.context_in == "none" and args.contexts:
        parser.error("--retriever v2 with context_in=none does not take --contexts: that row uses no context at all")
    args.v2 = settings.as_string()


def prereg_problem(path: Path, settings: str, k: int, split: str = "test") -> str | None:
    """Why this pre-registration does not open the test split for this v2 run, or None when it does.

    It opens it only when all of these hold: the run's k is PREREG_K (10); git tracks the file, and the file has no
    uncommitted change, staged or not; and the file holds the run's settings string, exactly in the fixed spelling
    run_slice stores (V2Settings.as_string), and a line that reads "k = 10". So a test run can only use settings that
    were committed before it, word for word.
    For the test2 split the file must also hold a line that reads "split = test2". So the pre-registration of the
    test split, which has no such line, does not open test2.
    Example: --v2 "neighbours=1" is stored as "embedder=small,context_in=both,neighbours=1,fusion=rrf,table_rows=0,
    query_expansion=0", and that whole string must be in the file.
    """
    if k != PREREG_K:
        return f"the test run is pre-registered with k = {PREREG_K}, but this run has --k {k}"
    if not path.is_file():
        return f"{path} is not a file"
    folder, name = path.resolve().parent, path.name
    try:
        _git(["ls-files", "--error-unmatch", "--", name], folder)
    except (OSError, subprocess.CalledProcessError):
        return f"{path} is not tracked by git; commit it first"
    try:
        changes = _git(["status", "--porcelain", "--", name], folder)
    except (OSError, subprocess.CalledProcessError):
        return f"git cannot tell whether {path} has uncommitted changes"
    if changes:
        return f"{path} has uncommitted changes; the pre-registration must be committed as it is"
    lines = path.read_text(encoding="utf-8").splitlines()
    if not any(settings in line for line in lines):
        return f"{path} does not hold this run's settings {settings!r}, in that exact spelling"
    if PREREG_K_LINE not in (line.strip() for line in lines):
        return f'{path} has no line "{PREREG_K_LINE}"'
    if split == "test2" and PREREG_SPLIT_LINE not in (line.strip() for line in lines):
        return f'{path} has no line "{PREREG_SPLIT_LINE}"'
    return None


def prereg_record(path: Path) -> dict:
    """The pre-registration for config.json: its path, a hash of the file, and the last commit that changed it."""
    commit = _git(["log", "-1", "--format=%H", "--", path.name], path.resolve().parent)
    return {"path": str(path), "sha256": _file_sha256(path), "commit": commit}


def run(args: argparse.Namespace, client=None) -> dict:
    """Retrieve (and with --llm, answer) every question of the split that this run has not finished yet.

    The client is created here only for an --llm run without one; tests pass a fake client instead.
    Returns the summary of every question in answers.jsonl, including those finished by an earlier call.
    """
    if args.llm and client is None:
        # This builds even with no API key. A missing key fails at the first request, with an error that
        # answer_question does not catch, so the run stops before it writes a line for that question.
        client = anthropic.Anthropic()
    if args.retriever == "v2" and args.split in TEST_SPLITS:
        # parse_args stops this too; this guard also covers args built another way, and a file changed since then.
        if args.prereg is None:
            raise SystemExit(DEV_ONLY)
        problem = prereg_problem(args.prereg, V2Settings.parse(args.v2 or "").as_string(), args.k, args.split)
        if problem:
            raise SystemExit(f"--prereg: {problem}")
    run_dir = args.runs_dir / args.run_id
    chunks = load_corpus(args.data, args.chunking)
    contexts = None
    if args.contexts:
        # Before the retriever is built, so the contexts are indexed. The embedding cache key hashes index_text,
        # which holds the context, so the contextual vectors get their own cache file.
        chunks, contexts = add_contexts(chunks, args.contexts)
        print(f"contexts: {contexts['n_with_context']} of {len(chunks)} chunks have one, from {args.contexts}")
    questions = load_questions(args.data / "questions.jsonl", args.split, args.limit)
    if args.retriever == "whole_paper":
        # The questions about one paper go one after another, so the cached paper is still there for the next one.
        # A cache entry lives 5 minutes after its last use. sorted keeps the file order within each paper.
        questions = sorted(questions, key=lambda record: record["paper_id"])
    config = _config(args, chunks, contexts)
    config_path = run_dir / "config.json"
    _check_same_settings(config_path, config)

    started = time.perf_counter()
    cache_dir = args.cache_dir or args.data / "cache" / "embeddings"
    # The agent searches with the plain hybrid retriever, the same one as the hybrid row (D25).
    index = "hybrid" if args.retriever == "agent" else args.retriever
    if args.retriever == "v2":
        retriever = V2Retriever(chunks, V2Settings.parse(args.v2 or ""), cache_dir=cache_dir, device=args.device)
    else:
        retriever = make_retriever(
            index,
            chunks,
            cache_dir=cache_dir,
            device=args.device,
            dense_weight=args.dense_weight,
            family_names=args.family_names,
        )
    build_seconds = time.perf_counter() - started
    if not config_path.exists():  # a resume keeps the config of the run it continues
        # The config is written after the retriever is built, because the truncation count comes from it.
        config["embedding_truncated"] = _truncation(retriever, len(chunks))
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(config, config_path)
    answers_path = run_dir / "answers.jsonl"
    timing_path = run_dir / "timing.jsonl"
    finished = {line["qid"] for line in _read_lines(answers_path)}
    answer_client = client if args.llm else None
    cache_excerpts = args.retriever == "whole_paper"  # D17: the whole-paper row caches the paper in the prompt
    skipped_path = run_dir / "skipped.jsonl"
    skipped = {line["qid"] for line in _read_lines(skipped_path)}
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for record in questions:
        if record["qid"] in finished:
            continue
        started = time.perf_counter()
        if args.retriever == "agent":
            # The agent searches while it answers, so its seconds cover the whole question, model turns included.
            line = agent_line(record, retriever, client, args.effort, args.k, chunks_by_id)
            seconds = time.perf_counter() - started
        else:
            results = retrieve(record, retriever, args.k)
            seconds = time.perf_counter() - started
            if args.retriever == "oracle" and not results:
                # No gold chunk was located, so there is no ceiling to measure: no API call and no answer line. The
                # qid is listed, so a reader sees that the oracle's accuracy covers fewer questions than the other
                # rows. A resume tries the question again and skips it again, so the list keeps each qid once.
                if record["qid"] not in skipped:
                    _append_line({"qid": record["qid"], "reason": "no located gold chunk"}, skipped_path)
                    skipped.add(record["qid"])
                continue
            # A v2 run with neighbours returns more than k chunks; its gold-paper count reads the first k, as the
            # scorer does. The reference rows ignore k, so they count every chunk they give.
            counted = args.k if args.retriever == "v2" else None
            line = question_line(record, results, answer_client, args.effort, cache_excerpts, counted)
            if args.retry_k and line["not_found"] is True:
                started = time.perf_counter()
                results = retrieve(record, retriever, args.retry_k)
                seconds += time.perf_counter() - started
                line = second_try(line, question_line(record, results, answer_client, args.effort, counted=args.k))
            elif args.retry_k:
                line["tries"] = 1
        _append_line(line, answers_path)
        _append_line({"qid": record["qid"], "seconds": round(seconds, 4)}, timing_path)

    if args.retriever == "oracle":
        # The count goes into the config too, so the scorer can print it next to the oracle's accuracy.
        _write_json(json.loads(config_path.read_text(encoding="utf-8")) | {"oracle_skipped": len(skipped)}, config_path)
    lines = _read_lines(answers_path)
    cost = cost_summary(lines)
    _write_json(cost, run_dir / "cost.json")
    seconds = {row["qid"]: row["seconds"] for row in _read_lines(timing_path)}
    return summarize(lines, cost, seconds) | {"build_seconds": build_seconds, "skipped": len(skipped)}


def add_contexts(chunks: list[Chunk], path: Path) -> tuple[list[Chunk], dict]:
    """The chunks with their context from the contexts file, and the record of that file for config.json.

    A context counts only when it was written for the chunk's current body (its body_sha matches), so a file written
    before the papers or the chunking changed does not attach old contexts to shifted text. Stops when the file is
    missing, or when under 99 % of the chunks get a non-empty context. The record holds the path, a hash of the file
    (the resume guard compares it) and how many chunks got a context.
    """
    if not path.exists():
        raise SystemExit(f"no contexts file {path}; write it with: uv run python -m alloy_rag.contextualize")
    contexts = matching_contexts(chunks, load_contexts(path))
    n_with_context = sum(1 for chunk in chunks if contexts.get(chunk.chunk_id))
    if n_with_context < MIN_CONTEXT_COVERAGE * len(chunks):
        raise SystemExit(
            f"only {n_with_context} of {len(chunks)} chunks have a context in {path} that was written for their "
            f"current text; at least {MIN_CONTEXT_COVERAGE:.0%} must. Is the file for this corpus, and did its run "
            "finish?"
        )
    record = {"path": str(path), "sha256": _file_sha256(path), "n_with_context": n_with_context}
    return with_contexts(chunks, contexts), record


def load_questions(path: Path, split: str, limit: int | None) -> list[dict]:
    """The questions of one split, in file order, cut to the first `limit` when a limit is given."""
    records = _read_lines(path)
    in_split = [record for record in records if record["split"] == split]
    return in_split if limit is None else in_split[:limit]


def retrieve(record: dict, retriever: Retriever | QuestionAwareRetriever, k: int) -> list[tuple[Chunk, float]]:
    """The chunks for one question.

    A real retriever gets the question text only. A reference row (oracle or whole_paper) gets the whole record,
    because it picks chunks from the gold paper and the source pointer.
    """
    if isinstance(retriever, QuestionAwareRetriever):
        return retriever.search_for(record, k)
    return retriever.search(record["question"], k)


def question_line(
    record: dict,
    results: list[tuple[Chunk, float]],
    client,
    effort: str,
    cache_excerpts: bool = False,
    counted: int | None = None,
) -> dict:
    """The answers.jsonl line of one question: its retrieved chunks and, when a client is given, the answer.

    Only the question text and the chunks go to the answer model. The gold value in the record never does.
    cache_excerpts puts the chunks in a cached block of the prompt (the whole-paper row). gold_paper_chunks counts the
    first `counted` chunks, or all of them when counted is None.
    """
    line = {
        "qid": record["qid"],
        "paper_id": record["paper_id"],
        "retrieved_chunk_ids": [chunk.chunk_id for chunk, _ in results],
        "retrieved_scores": [round(score, 6) for _, score in results],
        "gold_paper_chunks": sum(chunk.paper_id == record["paper_id"] for chunk, _ in results[:counted]),
    }
    if client is not None:
        chunks = [chunk for chunk, _ in results]
        line |= answer_question(client, record["question"], chunks, effort, cache_excerpts=cache_excerpts)
    return line


def second_try(first: dict, later: dict) -> dict:
    """The one line of a question that was asked again: the second answer, whatever it is, with the tokens of both calls."""
    tokens = {kind: first.get(kind, 0) + later.get(kind, 0) for kind in USD_PER_MILLION_TOKENS}
    return later | tokens | {"tries": 2}


def agent_line(record: dict, retriever: Retriever, client, effort: str, k: int, chunks_by_id: dict[str, Chunk]) -> dict:
    """The answers.jsonl line of one question for the agent row: what its searches returned, and its answer.

    Only the question text goes to the agent. The gold value in the record never does. retrieved_chunk_ids is the
    union of the agent's searches, each id once, in the order they first came back. The scorer reads its first k
    for hit@k and value@k, as for any row, and gold_paper_chunks counts the same first k. But the union is not one
    ranking: a chunk from the first search comes before a better one from the third. There are no retrieved_scores,
    because the scores of different searches cannot be compared.
    """
    result = run_agent(client, record["question"], retriever, effort)
    top_k = result["retrieved_chunk_ids"][:k]
    line = {
        "qid": record["qid"],
        "paper_id": record["paper_id"],
        "retrieved_chunk_ids": result["retrieved_chunk_ids"],
        "gold_paper_chunks": sum(chunks_by_id[chunk_id].paper_id == record["paper_id"] for chunk_id in top_k),
    }
    return line | result


def cost_summary(lines: list[dict]) -> dict:
    """Sum each kind of token over every answered question, and price them with USD_PER_MILLION_TOKENS.

    The kinds are input ($4 per million), output ($20), cache writes ($5) and cache reads ($0.20). A line without a
    kind of token, such as a line from before cache tokens were recorded, counts 0 of it.
    """
    tokens = {kind: sum(line.get(kind, 0) for line in lines) for kind in USD_PER_MILLION_TOKENS}
    est_usd = sum(tokens[kind] * price for kind, price in USD_PER_MILLION_TOKENS.items()) / 1_000_000
    return {"model": MODEL, **tokens, "est_usd": round(est_usd, 4)}


def summarize(lines: list[dict], cost: dict, seconds: dict[str, float]) -> dict:
    """How often retrieval reached the gold paper, how fast it was, how many answers failed, and what it cost.

    `seconds` is the retrieval time of each qid from timing.jsonl. A question with no entry is left out of the mean.
    mean_searches is the agent row's mean number of searches per question, and None for the other rows. asked_again
    counts the questions with a second try (--retry-k).
    """
    n = len(lines)
    timed = [seconds[line["qid"]] for line in lines if line["qid"] in seconds]
    searches = [line["n_searches"] for line in lines if "n_searches" in line]
    return {
        "questions": n,
        "mean_gold_chunks": sum(line["gold_paper_chunks"] for line in lines) / n if n else 0.0,
        "gold_paper_in_top_k": sum(line["gold_paper_chunks"] > 0 for line in lines) / n if n else 0.0,
        "refusals": sum(line.get("stop_reason") == "refusal" for line in lines),
        "errors": sum(line.get("error") is not None for line in lines),
        "seconds_per_query": sum(timed) / len(timed) if timed else 0.0,
        "mean_searches": sum(searches) / len(searches) if searches else None,
        "asked_again": sum(line.get("tries") == 2 for line in lines),
        "cost": cost,
    }


def format_summary(summary: dict, args: argparse.Namespace) -> str:
    cost = summary["cost"]
    timing = f"built in {summary['build_seconds']:.1f} s, {summary['seconds_per_query']:.3f} s per query"
    lines = [
        f"run {args.run_id}: {summary['questions']} {args.split} questions",
        f"retriever {args.retriever}, chunking {args.chunking}: {timing}",
        f"mean chunks from the gold paper in the top {args.k}: {summary['mean_gold_chunks']:.2f}",
        f"questions with the gold paper in the top {args.k}: {summary['gold_paper_in_top_k']:.0%}",
    ]
    if args.retriever == "oracle":
        lines.append(f"questions skipped, with no located gold chunk: {summary['skipped']}")
    if args.llm:
        lines.append(f"refusals: {summary['refusals']}, errors: {summary['errors']}")
    if args.retry_k:
        lines.append(f"asked again with {args.retry_k} chunks after not found: {summary['asked_again']}")
    if summary["mean_searches"] is not None:
        lines.append(f"searches per question: {summary['mean_searches']:.2f} on average")
    tokens = (
        f"{cost['input_tokens']} input, {cost['output_tokens']} output, "
        f"{cost['cache_creation_input_tokens']} cache write, {cost['cache_read_input_tokens']} cache read tokens"
    )
    lines.append(f"cost: ${cost['est_usd']:.4f} ({tokens})")
    lines.append(f"written to {args.runs_dir / args.run_id}")
    lines += silver_lines(args.split)
    return "\n".join(lines)


def _config(args: argparse.Namespace, chunks: list[Chunk], contexts: dict | None) -> dict:
    return {
        "args": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "data_sha256": data_fingerprint(args.data),
        "code_sha256": _code_fingerprint(),
        "git_commit": _git_commit(),
        "corpus": {
            "papers": len({chunk.paper_id for chunk in chunks}),
            "chunks": len(chunks),
            "oversize_chunks": sum(chunk.oversize for chunk in chunks),
            # The scorer compares this hash with the corpus it loads, so it can tell when chunk ids name other text.
            "sha256": corpus_hash(chunks),
        },
        "model": MODEL if args.llm else None,
        "device": args.device,
        "contexts": contexts,
        "agent": agent_settings() if args.retriever == "agent" else None,
        "v2": V2Settings.parse(args.v2 or "").as_dict() if args.retriever == "v2" else None,
        "prereg": prereg_record(args.prereg) if args.prereg else None,
    }


def _truncation(retriever: Retriever, n_chunks: int) -> dict | None:
    """How many chunks the embedding model cut short and their share of all chunks, or None for bm25 and none.

    The model reads at most max_seq_length tokens and silently drops the rest of a longer chunk, so the share says
    how much of the corpus the dense rows could not see in full. A v2 run also gives how many table-row mini-chunks
    were cut short ("rows"; 0 without table_rows).
    """
    if isinstance(retriever, V2Retriever):
        share = round(retriever.truncated / n_chunks, 4) if n_chunks else 0.0
        return {"chunks": retriever.truncated, "share": share, "rows": retriever.truncated_rows}
    cut = truncated_chunks(retriever)
    return None if cut is None else {"chunks": cut, "share": round(cut / n_chunks, 4) if n_chunks else 0.0}


def _check_same_settings(config_path: Path, config: dict) -> None:
    """Stop when this run_id already exists with other settings. A rerun resumes the run, so it must match."""
    if not config_path.exists():
        return
    old = json.loads(config_path.read_text(encoding="utf-8"))
    # .get, because a run made before a setting existed has no value for it, and then counts as changed.
    changed = [name for name in SETTINGS_THAT_CHANGE_ANSWERS if old["args"].get(name) != config["args"][name]]
    if old.get("data_sha256") != config["data_sha256"]:
        changed.append("data files")
    if old.get("code_sha256") != config["code_sha256"]:
        changed.append("code (the modules that change answers)")
    # The contexts are compared by the hash of their file, not by its path. A run without contexts has none.
    if (old.get("contexts") or {}).get("sha256") != (config["contexts"] or {}).get("sha256"):
        changed.append("contexts")
    # The agent's limits. A run made before the agent row has none, like every row that is not the agent.
    if old.get("agent") != config["agent"]:
        changed.append("agent settings")
    # The pre-registration of a test run: its path, hash and commit. A run made before --prereg existed has none.
    if old.get("prereg") != config["prereg"]:
        changed.append("pre-registration")
    if changed:
        raise SystemExit(f"run {config['args']['run_id']} exists with other {', '.join(changed)}; use a new --run-id")


def data_fingerprint(data_dir: Path) -> str:
    """A short hash of questions.jsonl and every paper, so a run records exactly which data it saw."""
    digest = hashlib.sha256()
    for path in [data_dir / "questions.jsonl", *sorted((data_dir / "papers").glob("*/*.md"))]:
        digest.update(path.relative_to(data_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    """A short hash of one file, as short as the data and code hashes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _code_fingerprint(package: Path | None = None) -> str:
    """A short hash of the modules in CODE_FILES_THAT_CHANGE_ANSWERS, so a resume can tell that they changed.

    The git commit is not enough: it misses uncommitted edits, and a new commit may change only tests or docs.
    `package` is the src/alloy_rag folder to read. Tests pass a copy of it.
    """
    package = package or Path(__file__).parent
    digest = hashlib.sha256()
    for name in CODE_FILES_THAT_CHANGE_ANSWERS:
        digest.update(name.encode())
        digest.update((package / name).read_bytes())
    return digest.hexdigest()[:16]


def _git_commit() -> str:
    """The commit of the code that made this run, with "-dirty" when tracked files have uncommitted changes."""
    here = Path(__file__).parent
    try:
        commit = _git(["rev-parse", "HEAD"], here)
        dirty = _git(["status", "--porcelain", "--untracked-files=no"], here)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def _git(command: list[str], cwd: Path) -> str:
    return subprocess.run(["git", *command], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_line(line: dict, path: Path) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
