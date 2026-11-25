"""Contextual retrieval: an LLM writes 1-2 sentences that place each chunk within its whole paper.

This is Anthropic's "contextual retrieval" recipe. The sentences go into Chunk.context, so they are indexed and shown
to the answer model through Chunk.index_text. A table that never names its alloy can then still be found through the
alloy the context names.

Every call holds the whole paper. The paper block is marked for prompt caching, and all chunks of one paper are
processed one after the other, so only the first chunk of a paper pays the full input price.

Run it with: uv run python -m alloy_rag.contextualize --data data
"""

import argparse
import hashlib
import json
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import anthropic

from alloy_rag.chunking import Chunk, corpus_hash, load_corpus

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 300
# With thinking on, the model may spend tokens thinking before it writes, so it gets more room.
MAX_TOKENS_WITH_THINKING = 1024
MAX_ERROR_CHARS = 300
PROGRESS_EVERY = 200
RETRYABLE_STATUSES = {408, 409, 429}
# Errors that a retry cannot fix, such as a wrong API key or a wrong model name. They stop the run, because they
# would fail every later chunk too. (A BadRequestError gets one special try, see context_for_chunk.)
FATAL_ERRORS = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError)

# Claude Haiku 5.5 prices in US dollars per million tokens, for prompts up to 100K tokens.
# The input and output prices are the published ones. The cache prices are ASSUMED, not read from a price list:
# a cache write costs 1.25x the input price and a cache read costs 0.1x the input price.
USD_PER_MILLION_TOKENS = {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01}

INSTRUCTION = (
    "Give a short, succinct context (1-2 sentences) to situate this chunk within the overall document, for the "
    "purpose of improving search retrieval of the chunk. Name the alloy, the processing state and the property the "
    "chunk is about when the chunk itself does not say so. Answer only with the context and nothing else."
)
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def build_messages(paper_markdown: str, chunk: Chunk) -> list[dict]:
    """One user message with two text blocks: the whole paper (cached), then the chunk and the instruction."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"<document>\n{paper_markdown}\n</document>",
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": "Here is the chunk we want to situate within the whole document:\n"
                    f"<chunk>\n{chunk.body}\n</chunk>\n{INSTRUCTION}",
                },
            ],
        }
    ]


def context_for_chunk(client, paper_markdown: str, chunk: Chunk, model: str, thinking_disabled: bool = True) -> dict:
    """Ask the model for the context of one chunk. Returns one record, the same shape as a line of the output file.

    A refusal or an empty end_turn answer gives the context "" and the reason in "error"; the stop_reason is kept, so
    the chunk is not asked again. An empty answer that stopped at max_tokens is a FAILED attempt: the stop_reason is
    null, so a rerun asks again. A retryable API error is tried once more, and if it fails again it is recorded in
    "error" (stop_reason null) and the context is "".
    The FATAL_ERRORS are raised. A BadRequestError whose message mentions "thinking" may mean that the API rejects
    thinking={"type": "disabled"} for this model. The first one is therefore answered by one more call without the
    thinking setting (the model then thinks, with effort "low" and a larger max_tokens). "thinking" in the record
    says which mode answered. Any other BadRequestError, and a second one, is raised.
    "body_sha" is a short hash of the chunk body the context was written for. If the papers or the chunking change
    later, a chunk can keep its id but get another body, and run_slice then ignores the old context.
    """
    record = {
        "chunk_id": chunk.chunk_id,
        "context": "",
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "stop_reason": None,
        "error": None,
        "thinking": "disabled" if thinking_disabled else "default",
        "body_sha": body_sha(chunk.body),
    }
    retried = False
    while True:
        kwargs = {
            "model": model,
            "max_tokens": MAX_TOKENS if record["thinking"] == "disabled" else MAX_TOKENS_WITH_THINKING,
            "output_config": {"effort": "low"},
            "messages": build_messages(paper_markdown, chunk),
        }
        if record["thinking"] == "disabled":
            kwargs["thinking"] = {"type": "disabled"}
        try:
            response = client.messages.create(**kwargs)
        except anthropic.BadRequestError as error:
            if record["thinking"] == "default" or "thinking" not in str(error).lower():
                raise
            record["thinking"] = "default"
            continue
        except FATAL_ERRORS:
            raise
        except anthropic.APIError as error:
            if not _is_retryable(error):
                raise
            record["error"] = _describe(error)
            if retried:
                return record
            retried = True
            continue
        break

    record["error"] = None
    for key in USAGE_KEYS:
        record[key] = getattr(response.usage, key, 0) or 0
    record["stop_reason"] = response.stop_reason
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if response.stop_reason == "refusal":
        record["error"] = "the model refused (stop_reason refusal)"
    elif not text:
        record["error"] = f"the reply held no text (stop_reason {response.stop_reason})"
        if response.stop_reason == "max_tokens":
            # The model used up max_tokens (for example on thinking) before it wrote. Ask again on a rerun.
            record["stop_reason"] = None
    else:
        record["context"] = text
    return record


def generate_contexts(client, data_dir: Path, out_path: Path, model: str = MODEL, limit: int | None = None) -> dict:
    """Write the context of every chunk to out_path, one JSON line per chunk, and return the totals.

    Papers go in sorted order and the chunks of a paper in id order, one after the other, so the cached paper is
    read from the cache. Each line is written as soon as it is done. A rerun skips the chunks that already have a
    line, with no API call. A chunk whose API call failed (stop_reason null) is asked again.
    limit handles only the first N chunks, for a smoke run.
    The calls, tokens and est_usd count this run only. empty_contexts and mode_counts cover the whole file, earlier
    runs included. They read only the latest line of each chunk, so a chunk that failed and was then asked again
    counts once, with the context it has now (the same line load_contexts keeps).
    """
    chunks = load_corpus(data_dir)
    if limit is not None:
        chunks = chunks[:limit]
    by_paper: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_paper.setdefault(chunk.paper_id, []).append(chunk)

    done = {row["chunk_id"] for row in _read_rows(out_path) if row["stop_reason"] is not None}
    totals = dict.fromkeys(("calls", *USAGE_KEYS), 0)
    thinking_disabled = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handled = 0
    for paper_id in sorted(by_paper):
        paper_chunks = sorted(by_paper[paper_id], key=lambda chunk: chunk.chunk_id)
        todo = [chunk for chunk in paper_chunks if chunk.chunk_id not in done]
        paper_markdown = _paper_text(data_dir, paper_id) if todo else ""
        for chunk in todo:
            record = context_for_chunk(client, paper_markdown, chunk, model, thinking_disabled)
            thinking_disabled = record["thinking"] == "disabled"
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            totals["calls"] += 1
            for key in USAGE_KEYS:
                totals[key] += record[key]
            handled += 1
            if handled % PROGRESS_EVERY == 0:
                print(f"{handled} chunks done, {len(chunks) - len(done) - handled} to go", flush=True)
    # A later line of a chunk replaces an earlier one, as in load_contexts.
    latest = {row["chunk_id"]: row for row in _read_rows(out_path)}.values()
    return {
        **totals,
        "empty_contexts": sum(1 for row in latest if row["context"] == ""),
        "mode_counts": dict(Counter(row.get("thinking", "unknown") for row in latest)),
        "est_usd": round(
            cost_usd(
                totals["input_tokens"],
                totals["output_tokens"],
                totals["cache_creation_input_tokens"],
                totals["cache_read_input_tokens"],
            ),
            4,
        ),
    }


def cost_usd(input_tokens: int, output_tokens: int, cache_write_tokens: int, cache_read_tokens: int) -> float:
    """The price in US dollars. The API counts cache tokens apart from input_tokens, so the four never overlap."""
    price = USD_PER_MILLION_TOKENS
    return (
        input_tokens * price["input"]
        + output_tokens * price["output"]
        + cache_write_tokens * price["cache_write"]
        + cache_read_tokens * price["cache_read"]
    ) / 1_000_000


def load_contexts(path: Path) -> dict[str, tuple[str, str | None]]:
    """Map chunk_id to (context, body_sha). When a chunk has several lines, the latest one wins.

    A row written before body_sha existed has None. A missing file gives {}.
    """
    return {row["chunk_id"]: (row["context"], row.get("body_sha")) for row in _read_rows(path)}


def matching_contexts(chunks: list[Chunk], contexts: dict[str, tuple[str, str | None]]) -> dict[str, str]:
    """The contexts written for the current body of their chunk, as {chunk_id: context}.

    A row whose body_sha is not the hash of the chunk's body now, or that has no body_sha, is left out, so that chunk
    has no context. Example: a paper is edited after the contexts were written, and its chunk "<paper>::0003" now
    holds the text that "<paper>::0004" held before. Its old context describes other text, so it is dropped.
    """
    current = {chunk.chunk_id: body_sha(chunk.body) for chunk in chunks}
    return {
        chunk_id: context
        for chunk_id, (context, sha) in contexts.items()
        if sha is not None and sha == current.get(chunk_id)
    }


def body_sha(body: str) -> str:
    """The first 12 hex characters of the sha256 of a chunk body: enough to tell two bodies apart."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


def with_contexts(chunks: list[Chunk], contexts: dict[str, str]) -> list[Chunk]:
    """Copies of the chunks with their context set. A chunk with no context in the dict stays as it is."""
    return [
        replace(chunk, context=contexts[chunk.chunk_id]) if chunk.chunk_id in contexts else chunk for chunk in chunks
    ]


def contexts_path(data_dir: Path, model: str) -> Path:
    """data_dir/cache/contexts/<model>-<corpus hash>.jsonl. The hash covers every chunk id and body, so a changed
    corpus or a changed chunking gets a new file. (--contexts can still be given an older file; the body_sha of each
    row catches that.)
    """
    return data_dir / "cache" / "contexts" / f"{model}-{corpus_hash(load_corpus(data_dir))}.jsonl"


def _paper_text(data_dir: Path, paper_id: str) -> str:
    """The markdown of one paper, from the same files load_corpus reads."""
    for folder in ("gold", "distractors"):
        path = data_dir / "papers" / folder / f"{paper_id}.md"
        if path.exists():
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"no paper file for {paper_id} in {data_dir / 'papers'}")


def _read_rows(path: Path) -> list[dict]:
    """The saved lines. A cut-off last line, left by a crash while writing, is dropped from the file."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lines and not _is_json(lines[-1]):
        warnings.warn(f"dropping the cut-off last line of {path}; that chunk is asked again", stacklevel=2)
        lines = lines[:-1]
        # Rewrite the file, so the next append starts on a clean line.
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return [json.loads(line) for line in lines]


def _is_json(line: str) -> bool:
    try:
        json.loads(line)
    except json.JSONDecodeError:
        return False
    return True


def _is_retryable(error: anthropic.APIError) -> bool:
    """A dropped connection, a timeout, a rate limit or a server error may pass on a second try."""
    if isinstance(error, anthropic.APIConnectionError):
        return True
    return isinstance(error, anthropic.APIStatusError) and (
        error.status_code in RETRYABLE_STATUSES or error.status_code >= 500
    )


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:MAX_ERROR_CHARS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a context sentence for every chunk with an LLM.")
    parser.add_argument("--data", type=Path, required=True, help="the data directory, with papers/ inside")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=None, help="handle only the first N chunks, for a smoke run")
    parser.add_argument("--out", type=Path, default=None, help="default: data/cache/contexts/<model>-<hash>.jsonl")
    args = parser.parse_args()

    out_path = args.out or contexts_path(args.data, args.model)
    print(f"writing contexts to {out_path}")
    client = anthropic.Anthropic()
    totals = generate_contexts(client, args.data, out_path, args.model, args.limit)
    print(json.dumps(totals, indent=2))
    print(f"chunks with an empty context: {totals['empty_contexts']}; thinking modes: {totals['mode_counts']}")
    print(f"estimated cost of this run: ${totals['est_usd']}")


if __name__ == "__main__":
    main()
