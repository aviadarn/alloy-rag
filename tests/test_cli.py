import csv

import pytest

from alloy_rag import cli
from alloy_rag.cli import _sync_kept_markdown, _write_distractors_csv, read_candidates_csv
from alloy_rag.data.distractors import Candidate, DistractorRecord


def _rec(pmcid, status, md="", title="T"):
    return DistractorRecord(pmcid, f"10.1/{pmcid}", title, 2020, "J", "cc by", status=status, markdown=md)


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


def never_search(*args, **kwargs):
    pytest.fail("a live search ran although the candidate list exists")


def _long_article(n_words):
    return "<article><body><p>" + "word " * n_words + "</p></body></article>"


def test_read_candidates_keeps_the_order_and_cleans_old_titles(tmp_path):
    path = tmp_path / "distractors.csv"
    records = [_rec("PMC3", "kept", title="AlCoCrFeNi<sub>2.1</sub> alloy"), _rec("PMC1", "not_needed")]
    _write_distractors_csv(records, path)
    candidates = read_candidates_csv(path)
    assert [c.pmcid for c in candidates] == ["PMC3", "PMC1"]
    assert candidates[0].title == "AlCoCrFeNi2.1 alloy"  # lists written before titles were cleaned
    assert candidates[0].year == 2020 and candidates[0].doi == "10.1/PMC3"


def test_build_data_rebuilds_from_the_list_without_a_search_and_warns_when_short(tmp_path, monkeypatch, capsys):
    _write_distractors_csv([_rec("PMC1", "not_needed"), _rec("PMC2", "kept")], tmp_path / "distractors.csv")
    monkeypatch.setattr(cli, "search_candidates", never_search)
    texts = {"PMC1": _long_article(1600), "PMC2": None}
    monkeypatch.setattr(cli, "fetch_fulltext_xml", lambda client, pmcid, cache_dir: texts[pmcid])

    cli.build_data(n_distractors=2, out=tmp_path)

    with (tmp_path / "distractors.csv").open(encoding="utf-8") as f:
        status = {row["pmcid"]: row["status"] for row in csv.DictReader(f)}
    assert status == {"PMC1": "kept", "PMC2": "dropped_no_fulltext"}  # the rules are applied again
    assert [p.name for p in (tmp_path / "papers" / "distractors").iterdir()] == ["PMC1.md"]
    out, err = capsys.readouterr()
    assert "only 1 of 2 distractors kept" in err
    assert "from the list in" in out


@pytest.mark.parametrize("with_list", [False, True])
def test_build_data_searches_without_a_list_or_with_refresh_search(tmp_path, monkeypatch, capsys, with_list):
    if with_list:
        _write_distractors_csv([_rec("PMC1", "kept")], tmp_path / "distractors.csv")
    found = [Candidate("PMC7", "10.1/7", "T", 2026, "J", "cc by")]
    monkeypatch.setattr(cli, "search_candidates", lambda client, max_results: found)
    monkeypatch.setattr(cli, "fetch_fulltext_xml", lambda client, pmcid, cache_dir: _long_article(1600))

    cli.build_data(n_distractors=1, out=tmp_path, refresh_search=with_list)

    with (tmp_path / "distractors.csv").open(encoding="utf-8") as f:
        assert [row["pmcid"] for row in csv.DictReader(f)] == ["PMC7"]
    assert "from a live search" in capsys.readouterr().out


def test_refresh_search_flag_reaches_build_data(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "build_data", lambda *args, **kwargs: calls.append(kwargs))
    cli.main(["build-data", "--refresh-search"])
    cli.main(["build-data"])
    assert [c["refresh_search"] for c in calls] == [True, False]
