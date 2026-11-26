"""Record files shared by every silver step: append-only JSONL, token prices and the budget line."""

import json
import warnings
from pathlib import Path

from alloy_rag import answer, contextualize

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
OPUS_PRICES = answer.USD_PER_MILLION_TOKENS
# contextualize names its prices input/output/cache_write/cache_read. Here they get the four usage key names,
# so that cost_usd can multiply a usage dict with either price table.
HAIKU_PRICES = {
    "input_tokens": contextualize.USD_PER_MILLION_TOKENS["input"],
    "output_tokens": contextualize.USD_PER_MILLION_TOKENS["output"],
    "cache_creation_input_tokens": contextualize.USD_PER_MILLION_TOKENS["cache_write"],
    "cache_read_input_tokens": contextualize.USD_PER_MILLION_TOKENS["cache_read"],
}


def silver_path(data_dir: Path, name: str) -> Path:
    """A file of the silver pipeline, for example silver_path(Path("data-v2"), "pool.jsonl") is data-v2/silver/pool.jsonl."""
    return data_dir / "silver" / name


def usage_of(response) -> dict[str, int]:
    """The four token counts of an API response. A cache count that the API leaves as None counts as 0."""
    return {key: getattr(response.usage, key, 0) or 0 for key in USAGE_KEYS}


def cost_usd(usage: dict, prices: dict) -> float:
    """The price of one usage dict in US dollars. 1,000,000 input tokens at $4 per million cost $4."""
    return sum(usage.get(key, 0) * prices[key] for key in USAGE_KEYS) / 1_000_000


def _is_json(line: str) -> bool:
    try:
        json.loads(line)
    except json.JSONDecodeError:
        return False
    return True


def read_jsonl(path: Path) -> list[dict]:
    """Read every record of a JSONL file. A missing file has no records.

    A crash while writing can leave a cut-off last line. It is dropped with a warning and the file is rewritten
    without it, so the next append starts on a clean line. Every complete line is kept byte for byte.
    A complete last line that only lacks its newline gets the newline, for the same reason.
    """
    if not path.exists():
        return []
    lines = [line for line in path.read_bytes().decode("utf-8").splitlines(keepends=True) if line.strip()]
    if lines and not _is_json(lines[-1]):
        warnings.warn(f"dropping the cut-off last line of {path}; that item is done again", stacklevel=2)
        lines = lines[:-1]
        path.write_text("".join(lines), encoding="utf-8", newline="")
    elif lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
        path.write_text("".join(lines), encoding="utf-8", newline="")
    return [json.loads(line) for line in lines]


def append_jsonl(path: Path, record: dict) -> None:
    """Add one record as one line, creating the folders. Nothing is ever rewritten, so a crash loses at most this line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest_by(records: list[dict], key: str = "paper_id") -> dict[str, dict]:
    """The last record for each value of key. If paper "a" has two lines, the later line wins."""
    return {record[key]: record for record in records}


def spent_usd(records: list[dict]) -> float:
    """The money recorded in a file: the sum of the cost_usd of all its lines."""
    return sum(record.get("cost_usd", 0.0) for record in records)


def cost_line(this_run: float, total: float, budget: float) -> str:
    return f"cost: ${this_run:.2f} this run, ${total:.2f} recorded in total, budget ${budget:.2f}"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
