import csv

from alloy_rag.cli import _sync_kept_markdown, _write_distractors_csv
from alloy_rag.data.distractors import DistractorRecord


def _rec(pmcid, status, md=""):
    return DistractorRecord(pmcid, "10.1/x", "T", 2020, "J", "cc by", status=status, markdown=md)


def test_csv_has_no_markdown_column_or_paper_text(tmp_path):
    path = tmp_path / "d.csv"
    _write_distractors_csv([_rec("PMC1", "kept", "SECRET PAPER TEXT")], path)
    text = path.read_text()
    assert "SECRET PAPER TEXT" not in text
    header = next(csv.reader(text.splitlines()))
    assert "markdown" not in header and "error" in header and "gold_mentions_max" in header


def test_stale_markdown_is_removed(tmp_path):
    (tmp_path / "PMC9.md").write_text("stale")
    (tmp_path / "PMC1.md").write_text("old")
    _sync_kept_markdown([_rec("PMC1", "kept", "new"), _rec("PMC2", "dropped_collision", "x")], tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["PMC1.md"]
    assert (tmp_path / "PMC1.md").read_text() == "new"
