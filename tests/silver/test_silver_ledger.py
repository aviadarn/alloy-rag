"""Tests for the silver record files, prices and budget line."""

import json
from types import SimpleNamespace

import pytest

from alloy_rag.silver.ledger import (
    HAIKU_PRICES,
    OPUS_PRICES,
    append_jsonl,
    cost_line,
    cost_usd,
    latest_by,
    read_jsonl,
    silver_path,
    spent_usd,
    usage_of,
    write_json,
)


def test_a_cut_off_last_line_is_dropped_with_a_warning_and_the_file_is_rewritten(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"paper_id": "a", "cost_usd": 1.0}\n{"paper_id": "b", "co', encoding="utf-8")
    with pytest.warns(UserWarning, match="cut-off"):
        assert read_jsonl(path) == [{"paper_id": "a", "cost_usd": 1.0}]
    assert path.read_bytes() == b'{"paper_id": "a", "cost_usd": 1.0}\n'
    append_jsonl(path, {"paper_id": "b", "cost_usd": 2.0})
    assert [r["paper_id"] for r in read_jsonl(path)] == ["a", "b"] and spent_usd(read_jsonl(path)) == 3.0


def test_complete_lines_stay_byte_identical_when_the_cut_off_line_is_removed(tmp_path):
    path = tmp_path / "x.jsonl"
    complete = '{"paper_id":"a","note":"é",  "cost_usd": 1}\n{"paper_id": "b"}\n'
    path.write_bytes((complete + '{"paper').encode("utf-8"))
    with pytest.warns(UserWarning):
        read_jsonl(path)
    assert path.read_bytes() == complete.encode("utf-8")


def test_a_complete_last_line_without_newline_gets_one(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"paper_id": "a"}', encoding="utf-8")
    assert read_jsonl(path) == [{"paper_id": "a"}]
    append_jsonl(path, {"paper_id": "b"})
    assert [r["paper_id"] for r in read_jsonl(path)] == ["a", "b"]


def test_a_missing_file_has_no_records_and_append_creates_folders(tmp_path):
    path = tmp_path / "a" / "b" / "x.jsonl"
    assert read_jsonl(path) == []
    append_jsonl(path, {"k": 1})
    assert read_jsonl(path) == [{"k": 1}]


def test_prices():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }
    assert cost_usd(usage, OPUS_PRICES) == pytest.approx(4 + 20 + 5 + 0.20)
    assert cost_usd(usage, HAIKU_PRICES) == pytest.approx(0.10 + 0.50 + 0.125 + 0.01)


def test_usage_of_reads_a_none_cache_count_as_zero():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10, output_tokens=5, cache_creation_input_tokens=None, cache_read_input_tokens=3
        )
    )
    assert usage_of(response) == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 3,
    }


def test_latest_line_wins():
    records = [{"paper_id": "a", "v": 1}, {"paper_id": "b", "v": 2}, {"paper_id": "a", "v": 3}]
    assert latest_by(records) == {"a": {"paper_id": "a", "v": 3}, "b": {"paper_id": "b", "v": 2}}
    assert latest_by([{"qid": "q1", "v": 1}], key="qid") == {"q1": {"qid": "q1", "v": 1}}


def test_cost_line_silver_path_and_write_json(tmp_path):
    assert cost_line(0.42, 3.1, 5) == "cost: $0.42 this run, $3.10 recorded in total, budget $5.00"
    assert silver_path(tmp_path, "pool.jsonl") == tmp_path / "silver" / "pool.jsonl"
    write_json(tmp_path / "n" / "x.json", {"a": 1})
    assert json.loads((tmp_path / "n" / "x.json").read_text(encoding="utf-8")) == {"a": 1}


def test_line_separator_characters_inside_a_record_do_not_split_it(tmp_path):
    path = tmp_path / "x.jsonl"
    middle = {"paper_id": "a", "t": "x y z\u0085w\x0b\x0c\x1c"}
    last = {"paper_id": "b", "t": "x y\u0085"}
    append_jsonl(path, middle)
    append_jsonl(path, {"paper_id": "c"})
    append_jsonl(path, last)
    assert " " in path.read_text(encoding="utf-8")  # the character really is written raw
    assert read_jsonl(path) == [middle, {"paper_id": "c"}, last]


def test_a_line_cut_inside_a_multi_byte_character_is_dropped_as_cut_off(tmp_path):
    path = tmp_path / "x.jsonl"
    complete = '{"paper_id": "a", "t": "é"}\n'.encode()
    cut = '{"paper_id": "b", "t": "é"}'.encode()
    path.write_bytes(complete + cut[: cut.index("é".encode()) + 1])  # only the first byte of é
    with pytest.warns(UserWarning, match="cut-off"):
        assert read_jsonl(path) == [{"paper_id": "a", "t": "é"}]
    assert path.read_bytes() == complete


def test_a_bad_line_in_the_middle_still_raises(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"b": \n{"c": 3}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)
