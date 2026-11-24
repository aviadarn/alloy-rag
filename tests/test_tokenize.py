from alloy_rag.tokenize import STOP_WORDS, tokenize


def test_a_formula_gives_a_whole_token_plus_one_token_per_element_and_units_join_their_number():
    tokens = tokenize("CoCrFeNiMo0.2 annealed at 700 °C for 72 h")
    for expected in ["cocrfenimo0.2", "co", "cr", "fe", "ni", "mo", "annealed", "700°c", "72h"]:
        assert expected in tokens
    # The bare numbers are kept as well.
    assert "700" in tokens and "72" in tokens


def test_a_formula_with_a_leading_fraction_is_kept_whole_and_not_cut_into_pieces():
    tokens = tokenize("Al0.5CoCrFeNi")
    assert tokens == ["al0.5cocrfeni", "al", "co", "cr", "fe", "ni"]
    # No stray pieces such as "cocrfeni" or "0.5" from inside the formula.
    assert "cocrfeni" not in tokens and "0.5" not in tokens


def test_a_hyphenated_formula_keeps_its_surface_form():
    tokens = tokenize("the Co-Cr-Fe-Ni-Mo0.2 alloy")
    assert tokens == ["co-cr-fe-ni-mo0.2", "co", "cr", "fe", "ni", "mo", "alloy"]


def test_stop_words_are_removed():
    tokens = tokenize("What is the hardness of the alloy after annealing, then quenching in water?")
    assert tokens == ["hardness", "alloy", "annealing", "quenching", "water"]
    assert {"what", "is", "the", "of", "after", "then", "in"} <= STOP_WORDS
    assert 25 <= len(STOP_WORDS) <= 35


def test_one_letter_words_are_dropped_but_element_symbols_of_a_formula_are_kept():
    assert tokenize("a V b") == []
    assert "v" in tokenize("AlCoCrFeNiV")
    # "In" is an element, so it survives inside a formula although "in" is a stop word.
    assert "in" in tokenize("AlCoInNi")


def test_every_listed_unit_joins_its_number():
    text = "0.5 μm, 20 nm, 3 mm, 77 K, 30 min, 5 s, 400 MPa, 200 GPa, 350 HV, 25 %, 10 wt.%, 5 at.%"
    tokens = tokenize(text)
    joined = ["0.5μm", "20nm", "3mm", "77k", "30min", "5s", "400mpa", "200gpa", "350hv", "25%", "10wt.%", "5at.%"]
    for expected in joined:
        assert expected in tokens
    # A unit is never a word of its own once it is joined.
    assert "mpa" not in tokens and "min" not in tokens


def test_a_unit_needs_a_number_and_a_word_boundary():
    tokens = tokenize("5 samples were tested for 2 hours at 700°C")
    assert "5s" not in tokens and "2h" not in tokens
    assert "5" in tokens and "2" in tokens and "samples" in tokens and "hours" in tokens
    # No space between the number and the unit gives the same token.
    assert "700°c" in tokens


def test_a_number_without_a_unit_is_kept_as_a_bare_number():
    assert tokenize("| 900 | 312 ± 6 |") == ["900", "312", "6"]


def test_queries_and_chunks_with_the_same_facts_get_the_same_tokens():
    question = "What is the hardness of Al0.5CoCrFeNi after annealing at 700 °C for 72 h?"
    chunk = "[Paper: Al0.5CoCrFeNi | Section: Results] Hardness of Al0.5CoCrFeNi, annealing 700°C/72h"
    shared = {"al0.5cocrfeni", "hardness", "annealing", "700°c", "700", "72h", "72"}
    assert shared <= set(tokenize(question))
    assert shared <= set(tokenize(chunk))


def test_variant_characters_are_unified():
    # The corpus writes the micro sign and the Greek mu, subscript digits, and the one-character degree Celsius.
    assert "5μm" in tokenize("5 µm")
    assert "al0.5nbtimov" in tokenize("Al₀.₅NbTiMoV")
    assert "700°c" in tokenize("700 ℃")
