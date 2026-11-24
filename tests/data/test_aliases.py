from alloy_rag.data.aliases import ALIAS_PATTERNS, HAND_ALIASES
from alloy_rag.data.ground_truth import build_ground_truth

Q235 = "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004"
IN718 = "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012"


def test_every_alias_pattern_belongs_to_a_hand_aliased_gold_alloy():
    gold_keys = {row.composition_key for row in build_ground_truth()}
    hand_aliased = {key: name for (_, key), name in HAND_ALIASES.items()}
    assert set(ALIAS_PATTERNS) == {Q235, IN718}
    for key, pattern in ALIAS_PATTERNS.items():
        assert key in gold_keys
        assert pattern.search(hand_aliased[key]), key  # the pattern finds the name the gold paper uses


def test_alias_patterns_match_the_common_spellings_only():
    assert len(ALIAS_PATTERNS[Q235].findall("Q235 steel, a Q235 substrate, Q235B plate")) == 3
    assert not ALIAS_PATTERNS[Q235].search("Q2350 or SQ235 or Q235E")
    spellings = "Inconel 718, INCONEL 718, Inconel718, IN718, IN 718, alloy 718 and Alloy 718"
    assert len(ALIAS_PATTERNS[IN718].findall(spellings)) == 7
    assert not ALIAS_PATTERNS[IN718].search("Inconel 625, IN7180, PIN 718")
