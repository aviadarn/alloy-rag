"""Tests for step 0, the candidate pool. Nothing here touches the network: fetch and search are fakes."""

from collections import Counter
from pathlib import Path

from alloy_rag.data.distractors import Candidate
from alloy_rag.silver import pool
from alloy_rag.silver.ledger import latest_by, read_jsonl
from alloy_rag.silver.pool import (
    POOL_FILE,
    candidate_text,
    fetch_pool,
    pool_candidates,
    refresh_candidates,
)

JATS_SMALL = (Path(__file__).parent.parent / "fixtures" / "jats_small.xml").read_text(encoding="utf-8")


def _pool_lines(data_dir):
    return latest_by(read_jsonl(data_dir / "silver" / POOL_FILE), "pmcid")


def test_the_pool_is_the_not_needed_rows_in_file_order(data_v2):
    assert [c.pmcid for c in pool_candidates(data_v2 / "distractors.csv")] == ["PMC200", "PMC201", "PMC202"]


def test_fetching_writes_the_markdown_and_skips_gold_and_corrections_without_fetching(data_v2):
    fetched = []

    def fetch(pmcid):
        fetched.append(pmcid)
        return JATS_SMALL

    counts = fetch_pool(pool_candidates(data_v2 / "distractors.csv"), fetch, data_v2)
    assert fetched == ["PMC200"] and counts == Counter(fetched=1, gold_doi=1, correction=1)
    assert (data_v2 / "silver" / "candidates" / "PMC200.md").exists()
    assert not (data_v2 / "silver" / "candidates" / "PMC201.md").exists()
    line = _pool_lines(data_v2)["PMC200"]
    assert line["origin"] == "distractors_not_needed" and line["status"] == "fetched"
    assert line["n_words"] == len(candidate_text(data_v2, "PMC200").split()) > 0
    assert line["doi"] == "10.1000/c" and line["error"] == ""


def test_a_fetch_error_is_recorded_and_tried_again_on_rerun(data_v2):
    calls = []

    def flaky(pmcid):
        calls.append(pmcid)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return JATS_SMALL

    cands = pool_candidates(data_v2 / "distractors.csv")
    assert fetch_pool(cands, flaky, data_v2)["fetch_error"] == 1
    assert "RuntimeError: boom" in _pool_lines(data_v2)["PMC200"]["error"]
    counts = fetch_pool(cands, flaky, data_v2)
    assert counts == Counter(fetched=1) and calls == ["PMC200", "PMC200"]
    assert _pool_lines(data_v2)["PMC200"]["status"] == "fetched"
    assert fetch_pool(cands, flaky, data_v2) == Counter() and len(calls) == 2


def test_a_404_is_no_fulltext_and_is_not_tried_again(data_v2):
    calls = []

    def missing(pmcid):
        calls.append(pmcid)

    cands = pool_candidates(data_v2 / "distractors.csv")
    assert fetch_pool(cands, missing, data_v2)["no_fulltext"] == 1
    assert fetch_pool(cands, missing, data_v2) == Counter() and calls == ["PMC200"]
    assert not (data_v2 / "silver" / "candidates" / "PMC200.md").exists()


def test_a_paper_that_shares_a_pmcid_or_doi_with_another_row_or_the_pool_is_a_duplicate(data_v2):
    cands = [
        Candidate("PMC100", "", "Same pmcid as a kept row", 2020, "J", "cc"),
        Candidate("PMC900", "https://doi.org/10.1000/A", "Same DOI as a kept row", 2020, "J", "cc"),
        Candidate("PMC901", "10.1000/new", "First of two", 2020, "J", "cc"),
        Candidate("PMC902", "10.1000/NEW", "Same DOI as the pool paper above", 2020, "J", "cc"),
    ]
    fetched = []

    def fetch(pmcid):
        fetched.append(pmcid)
        return JATS_SMALL

    counts = fetch_pool(cands, fetch, data_v2)
    assert counts == Counter(duplicate=3, fetched=1) and fetched == ["PMC901"]


def test_refresh_adds_only_new_candidates(data_v2):
    fetch_pool(pool_candidates(data_v2 / "distractors.csv"), lambda p: JATS_SMALL, data_v2)
    asked = []

    def search(n):
        asked.append(n)
        return [
            Candidate("PMC100", "10.1000/a", "In the csv", 2020, "J", "cc"),
            Candidate("PMC200", "10.1000/c", "In the pool", 2020, "J", "cc"),
            Candidate("PMC300", "10.1000/new", "New", 2020, "J", "cc"),
            Candidate("PMC301", "10.1000/new", "New again, same DOI", 2020, "J", "cc"),
        ]

    assert [c.pmcid for c in refresh_candidates(search, data_v2, 50)] == ["PMC300"] and asked == [50]


def test_main_wires_the_client_and_prints_counts(data_v2, monkeypatch, capsys):
    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen = {}

    def fake_fetch(client, pmcid, cache_dir=None):
        seen["cache_dir"] = cache_dir
        return JATS_SMALL

    monkeypatch.setattr(pool, "make_client", FakeClient)
    monkeypatch.setattr(pool, "fetch_fulltext_xml", fake_fetch)
    pool.main(["--data", str(data_v2)])
    assert seen["cache_dir"] == data_v2 / "raw" / "europepmc"
    out = capsys.readouterr().out
    assert "fetched" in out and "gold_doi" in out and "correction" in out
