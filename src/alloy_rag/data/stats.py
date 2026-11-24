"""Corpus statistics: format-leak check between gold and distractor text, and quote location rate."""

import re
from collections.abc import Iterable

from alloy_rag.data.ground_truth import GroundTruthRow

_CAPTION = re.compile(r"^(?:Table|Fig\.?|Figure)\s*\d+", re.IGNORECASE)
# Leftover LaTeX: a dollar sign or a backslash command.
_LATEX = re.compile(r"\$|\\[A-Za-z]+")
# A numeric citation in brackets, such as [12], [2, 3] or [4–6].
_CITATION = re.compile(r"\[\d+(?:\s*[,;–-]\s*\d+)*\]")
# Brackets left empty when the citation numbers inside were dropped, such as [] or [,].
_EMPTY_BRACKET = re.compile(r"\[[\s,;–-]*\]")


def format_stats(texts: list[str]) -> dict[str, float]:
    """Format features of a corpus. Gold and distractors should look alike on all of them."""
    n_papers = max(len(texts), 1)
    words = sum(len(t.split()) for t in texts)
    lines = [ln.strip() for t in texts for ln in t.splitlines() if ln.strip()]
    n_lines = max(len(lines), 1)

    def per_10k_words(pattern: re.Pattern[str]) -> float:
        return sum(len(pattern.findall(t)) for t in texts) / max(words, 1) * 10_000

    return {
        "words_mean": words / n_papers,
        "table_line_frac": sum(ln.startswith("|") for ln in lines) / n_lines,
        "tables_per_paper": sum(_count_tables(t) for t in texts) / n_papers,
        "heading_frac": sum(ln.startswith("#") for ln in lines) / n_lines,
        "latex_residue_per_10k_words": per_10k_words(_LATEX),
        "caption_lines_per_paper": sum(bool(_CAPTION.match(ln)) for ln in lines) / n_papers,
        "citation_markers_per_10k_words": per_10k_words(_CITATION),
        "empty_bracket_per_10k_words": per_10k_words(_EMPTY_BRACKET),
    }


def _count_tables(text: str) -> int:
    """Count the tables: every run of consecutive lines that start with "|" is one table."""
    lines = [ln.strip() for ln in text.splitlines()]
    return sum(ln.startswith("|") and not (i > 0 and lines[i - 1].startswith("|")) for i, ln in enumerate(lines))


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
