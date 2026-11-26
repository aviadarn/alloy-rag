"""Tests for the collision helpers: which alloys a paper studies and which distractors a new paper would remove."""

import json

from alloy_rag.data.aliases import gold_alloy_mentions
from alloy_rag.data.compositions import composition_key, find_composition_keys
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


HCP_KEY = "C0.333H0.333P0.333"  # the scanner reads "HCP" as H, C and P
DSC_KEY = "C0.333H0.333S0.333"  # and "DSC" as D (deuterium, so H), S and C


def test_an_all_capitals_abbreviation_is_not_an_alloy():
    # The raw scanner, which the old pipeline uses, reads both abbreviations as formulas.
    assert find_composition_keys("HCP") == {HCP_KEY} and find_composition_keys("DSC") == {DSC_KEY}
    text = "HCP " * 6 + "DSC " * 6 + "(HCP) " * 3 + "HCP-phase " * 3
    assert likely_alloys(text) == set()
    assert studies_any(text, {HCP_KEY, DSC_KEY}) is None
    assert removed_distractors({HCP_KEY, DSC_KEY}, {"PMC1": text}) == {}
    # The old pipeline's count is unchanged: build-data still counts these tokens.
    assert gold_alloy_mentions("HCP " * 6, {HCP_KEY}) == {HCP_KEY: 6}


def test_a_formula_with_a_lower_case_letter_or_a_digit_still_counts():
    plain, family = composition_key("CoCrFeNi"), composition_key("Al0.5CoCrFeNi")
    text = "CoCrFeNi " * 5 + "Al0.5CoCrFeNi " * 5
    assert likely_alloys(text) == {plain, family}
    assert studies_any(text, {plain}) == (plain, 5)
    assert removed_distractors({family}, {"PMC1": text}) == {"PMC1": 5}
    # One token can hold an alloy and an abbreviation; only the alloy counts.
    assert likely_alloys("Al0.5CoCrFeNi/HCP " * 5) == {family}
    # A named alloy of ALIAS_PATTERNS still counts by its name, as in the old pipeline.
    inconel = "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012"
    assert studies_any("Inconel 718 " * 5, {inconel}) == (inconel, 5)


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
