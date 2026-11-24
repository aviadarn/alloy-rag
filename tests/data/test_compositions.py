from pymatgen.core import Composition

from alloy_rag.data.compositions import composition_key, display_formula, find_composition_keys


def test_key_is_order_and_style_invariant():
    k = composition_key("CoCrFeNiMo0.2")
    assert k == "Co0.238Cr0.238Fe0.238Mo0.048Ni0.238"
    assert composition_key("FeCoCrNiMo0.2") == k
    assert composition_key("Co-Cr-Fe-Ni-Mo0.2") == k
    assert composition_key(Composition("CoCrFeNiMo0.2")) == k


def test_display_formula():
    assert display_formula(Composition("CoCrFeNiMo0.2")) == "CoCrFeNiMo0.2"


def test_find_in_text():
    keys = find_composition_keys("The CoCrFeNiMo0.2 HEA and Al0.5CoCrFeNi; XRD and SEM; CoO.")
    assert composition_key("CoCrFeNiMo0.2") in keys
    assert composition_key("Al0.5CoCrFeNi") in keys
    assert len(keys) == 2  # XRD, SEM: not formulas; CoO: fewer than 3 elements


def test_find_hyphenated_in_text():
    keys = find_composition_keys("alloy Co-Cr-Fe-Ni-Mo0.2 was cast")
    assert keys == {composition_key("CoCrFeNiMo0.2")}


def test_find_skips_unparseable():
    assert find_composition_keys("??? (( )) $$") == set()
    assert isinstance(find_composition_keys("(CoCrFeNi)94Ti2Al4"), set)


def test_find_unicode_subscripts():
    keys = find_composition_keys("the CoCrFeNiMo\u2080.\u2082 alloy")
    assert keys == {composition_key("CoCrFeNiMo0.2")}


def test_mo_content_changes_key():
    assert composition_key("CoCrFeNi") != composition_key("CoCrFeNiMo0.2")
