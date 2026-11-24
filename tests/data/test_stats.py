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
