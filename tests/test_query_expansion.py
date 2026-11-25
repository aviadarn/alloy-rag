import pytest

from alloy_rag.data.aliases import ALIAS_PATTERNS
from alloy_rag.query_expansion import ABBREVIATIONS, ALIAS_SPELLINGS, expand_query, expansion_terms
from alloy_rag.tokenize import tokenize


def test_an_abbreviation_in_the_question_appends_its_full_phrase():
    assert expand_query("What is the UTS of CoCrFeNi?") == "What is the UTS of CoCrFeNi? ultimate tensile strength"


def test_a_full_phrase_in_the_question_appends_its_abbreviation():
    assert expansion_terms("What is the Vickers hardness of CoCrFeNi?") == ["HV"]


def test_a_full_phrase_matches_whatever_its_case():
    assert expansion_terms("What is the Yield Strength of CoCrFeNi?") == ["YS", "σy"]


def test_a_question_with_nothing_to_add_is_returned_unchanged():
    question = "What is the grain size of CoCrFeNi after rolling?"
    assert expansion_terms(question) == []
    assert expand_query(question) == question


def test_an_abbreviation_matches_only_as_a_whole_token():
    # "TS" sits inside "UTS", and "HV" inside "HV0.2", so neither counts.
    assert expansion_terms("What is the UTS of CoCrFeNi?") == ["ultimate tensile strength"]
    assert expansion_terms("What is the HV0.2 hardness?") == []
    # "El" is not the start of "Elongation".
    assert expansion_terms("Elongation tests were run") == ["El"]


def test_a_phrase_matches_only_as_whole_tokens():
    # "elongations" is a longer word, so "elongation" does not match inside it.
    assert expansion_terms("the elongations were measured") == []


def test_a_phrase_inside_a_longer_phrase_also_matches():
    # "tensile strength" is a whole-token part of "ultimate tensile strength", so both abbreviations are added.
    assert expansion_terms("What is the ultimate tensile strength?") == ["UTS", "TS"]


def test_upper_case_abbreviations_match_only_in_upper_case():
    assert expansion_terms("the uts and rt values") == []
    assert expansion_terms("the UTS at RT") == ["ultimate tensile strength", "room temperature"]


def test_mixed_case_abbreviations_match_in_any_case():
    # Only the all-upper-case abbreviations are case-sensitive. "Ecorr" and "Ms" are not all upper case.
    assert expansion_terms("the ecorr value") == ["corrosion potential"]
    assert expansion_terms("the MS of the steel") == ["martensite start temperature"]


def test_a_space_and_a_hyphen_count_as_the_same_inside_a_phrase():
    assert expansion_terms("a high entropy alloy") == ["HEA"]
    assert expansion_terms("a high-entropy alloy") == ["HEA"]


def test_greek_abbreviations_are_found_in_the_question():
    assert expansion_terms("What is the εf of the alloy?") == ["elongation to failure"]
    assert expansion_terms("What is the σy of the alloy?") == ["yield strength"]


def test_each_added_term_appears_once():
    # "yield strength" twice in the question still adds YS and σy once each.
    assert expansion_terms("yield strength, and again yield strength") == ["YS", "σy"]


def test_an_alias_of_a_gold_alloy_appends_its_other_spellings():
    assert expansion_terms("What is the hardness of the Q235B steel substrate?") == ["Q235"]
    assert expansion_terms("What is the yield strength of IN718 after aging?") == [
        "YS",
        "σy",
        "Inconel 718 IN718 alloy 718",
    ]


def test_every_alias_pattern_has_its_spellings():
    assert ALIAS_SPELLINGS.keys() == ALIAS_PATTERNS.keys()


def test_the_list_is_the_fixed_one_from_the_brief():
    assert len(ABBREVIATIONS) == 28
    assert ABBREVIATIONS[0] == ("UTS", "ultimate tensile strength")
    assert ABBREVIATIONS[-1] == ("Tm", "melting temperature")


@pytest.mark.parametrize("term", [term for pair in ABBREVIATIONS for term in pair] + list(ALIAS_SPELLINGS.values()))
def test_every_term_survives_tokenize_except_the_two_greek_abbreviations(term):
    # tokenize keeps only [a-z] words of two letters or more, so "εf" and "σy" give no BM25 token at all. Appending
    # them adds nothing to a BM25 query, and the corpus loses them the same way. Their full phrases still work.
    if term in ("εf", "σy"):
        assert tokenize(term) == []
    else:
        assert tokenize(term) != []
