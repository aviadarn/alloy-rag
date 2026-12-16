"""Count the tokens of the context prompts of the larger corpus, with the free token counting endpoint.

    uv run python analysis/count_prompt_tokens.py --big data-big --data data --out data-big/token_counts.json

For each paper that the published corpus (--data) does not have, the output holds [the tokens of the paper, the tokens
of its largest context prompt]. big_contexts.py leaves out the papers whose largest prompt is over 100,000 tokens,
because Claude Haiku 5.5 costs 5 times more there. It needs ANTHROPIC_API_KEY and costs nothing.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from alloy_rag.big_contexts import left_out
from alloy_rag.chunking import load_corpus
from alloy_rag.contextualize import MODEL, build_messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--big", type=Path, default=Path("data-big"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    client = anthropic.Anthropic(max_retries=6)
    published = {path.stem for path in (args.data / "papers").glob("*/*.md")}
    chunks = defaultdict(list)
    for chunk in load_corpus(args.big):
        if chunk.paper_id not in published:
            chunks[chunk.paper_id].append(chunk)

    def tokens(messages: list[dict]) -> int:
        return client.messages.count_tokens(model=MODEL, messages=messages, thinking={"type": "disabled"}).input_tokens

    def count(paper: str) -> tuple[str, list[int]]:
        text = (args.big / "papers" / "distractors" / f"{paper}.md").read_text(encoding="utf-8")
        largest = max(chunks[paper], key=lambda chunk: len(chunk.body))
        alone = [{"role": "user", "content": [{"type": "text", "text": f"<document>\n{text}\n</document>"}]}]
        return paper, [tokens(alone), tokens(build_messages(text, largest))]

    with ThreadPoolExecutor(8) as pool:
        counts = dict(pool.map(count, chunks))
    args.out.write_text(json.dumps(counts), encoding="utf-8")
    print(f"{len(counts)} papers counted; left out by big_contexts.py: {sorted(left_out(counts))}")


if __name__ == "__main__":
    main()
