"""Corpus statistics: format-leak check between gold and distractor text, and quote location rate."""

import re
from collections.abc import Iterable

from alloy_rag.data.ground_truth import GroundTruthRow

_CAPTION = re.compile(r"^(?:Table|Fig\.?|Figure)\s*\d+", re.IGNORECASE)
# Leftover LaTeX: a dollar sign or a backslash command.
_LATEX = re.compile(r"\$|\\[A-Za-z]+")


def format_stats(texts: list[str]) -> dict[str, float]:
    """Format features of a corpus. Gold and distractors should look alike on all of them."""
    n_papers = max(len(texts), 1)
    words = sum(len(t.split()) for t in texts)
    lines = [ln.strip() for t in texts for ln in t.splitlines() if ln.strip()]
    n_lines = max(len(lines), 1)
    latex = sum(len(_LATEX.findall(t)) for t in texts)
    return {
        "words_mean": words / n_papers,
        "table_line_frac": sum(ln.startswith("|") for ln in lines) / n_lines,
        "heading_frac": sum(ln.startswith("#") for ln in lines) / n_lines,
        "latex_residue_per_10k_words": latex / max(words, 1) * 10_000,
        "caption_lines_per_paper": sum(bool(_CAPTION.match(ln)) for ln in lines) / n_papers,
    }


def _collapse(text: str) -> str:
    return " ".join(text.split())


def quote_located_rate(rows: Iterable[GroundTruthRow], gold_texts: dict[str, str]) -> float:
    """Share of quote rows whose source text is found in the paper text, ignoring whitespace differences."""
    collapsed = {pid: _collapse(t) for pid, t in gold_texts.items()}
    quotes = [r for r in rows if r.source_type == "quote"]
    if not quotes:
        return 0.0
    found = sum(_collapse(r.source) in collapsed.get(r.paper_id, "") for r in quotes)
    return found / len(quotes)
