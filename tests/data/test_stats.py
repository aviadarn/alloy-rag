from alloy_rag.data.ground_truth import GroundTruthRow
from alloy_rag.data.stats import format_stats, quote_located_rate


def test_format_stats():
    s = format_stats(["## A\n\ntext text\n\n| a | b |\n| --- | --- |\n\nTable 1. cap", "## B\n\nmore $x$ words"])
    assert s["heading_frac"] > 0 and s["table_line_frac"] > 0
    assert s["latex_residue_per_10k_words"] > 0
    assert s["caption_lines_per_paper"] == 0.5


def _row(source: str, source_type: str) -> GroundTruthRow:
    return GroundTruthRow(
        "p1", "m", "n", "c", "k", "", "[]", "bulk", "", "hardness", "1", 1.0, "", "HV", source, source_type
    )


def test_quote_located_rate():
    rows = [_row("the  alloy\nwas melted", "quote"), _row("not in paper", "quote"), _row("whatever", "table")]
    rate = quote_located_rate(rows, {"p1": "First the alloy was melted twice."})
    assert rate == 0.5


def test_citation_and_empty_bracket_rates():
    # Three numeric bracket citations, and two empty brackets left behind when citation numbers are dropped.
    text = "Alloys [1] are strong [2, 3] and tough [4–6] as shown before [] and later [,] in other works."
    n_words = len(text.split())
    s = format_stats([text])
    assert s["citation_markers_per_10k_words"] == 3 / n_words * 10_000
    assert s["empty_bracket_per_10k_words"] == 2 / n_words * 10_000


def test_tables_per_paper_counts_blocks_of_table_lines():
    one = "Text.\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\nMore.\n\n| c |\n| --- |"
    s = format_stats([one, "No tables here."])
    assert s["tables_per_paper"] == 1.0
