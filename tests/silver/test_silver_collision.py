"""Tests for the collision helpers: which alloys a paper studies and which distractors a new paper would remove."""

import json

from alloy_rag.data.compositions import composition_key
from alloy_rag.silver import collision
from alloy_rag.silver.collision import (
    gold_alloy_keys,
    likely_alloys,
    promoted_alloy_keys,
    removed_distractors,
    studies_any,
)

KEY = composition_key("Al0.5CoCrFeNi")


def test_an_alloy_written_five_times_is_likely_and_four_times_is_not():
    assert likely_alloys("Al0.5CoCrFeNi " * 5) == {KEY}
    assert likely_alloys("Al0.5CoCrFeNi " * 4) == set()


def test_studies_any_gives_the_most_mentioned_alloy_and_its_count():
    assert studies_any("Al0.5CoCrFeNi " * 6, {KEY}) == (KEY, 6)
    assert studies_any("Al0.5CoCrFeNi " * 4, {KEY}) is None
    assert studies_any("nothing here", {KEY}) is None


def test_a_distractor_that_studies_the_alloy_would_be_removed(data_v2):
    texts = {p.stem: p.read_text() for p in (data_v2 / "papers" / "distractors").glob("*.md")}
    assert removed_distractors({KEY}, texts) == {"PMC101": 6}


def test_the_limits_are_in_one_place():
    assert (collision.MIN_MENTIONS, collision.MAX_REMOVED_PER_PAPER, collision.MAX_REMOVED_TOTAL) == (5, 5, 30)


def test_gold_alloy_keys_come_from_the_litxbench_rows():
    keys = gold_alloy_keys()
    assert "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012" in keys  # Inconel 718, a gold alloy
    assert "" not in keys


def test_promoted_alloy_keys_are_the_union_and_empty_without_the_file(data_v2):
    assert promoted_alloy_keys(data_v2) == set()
    promoted = {
        "target": 2,
        "promoted": [
            {"paper_id": "a", "alloys": ["K1", "K2"], "removed": {"PMC1": 5}},
            {"paper_id": "b", "alloys": ["K2", "K3"], "removed": {}},
        ],
        "removed_total": 1,
    }
    (data_v2 / "silver" / "promoted.json").write_text(json.dumps(promoted), encoding="utf-8")
    assert promoted_alloy_keys(data_v2) == {"K1", "K2", "K3"}
