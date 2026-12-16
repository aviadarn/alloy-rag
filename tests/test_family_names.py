"""Names with an x: what the tokenizers read, and that the default search does not change. No text from a paper."""

import pytest

from alloy_rag.chunking import Chunk
from alloy_rag.family_names import chunk_tokens, family_tokens, question_tokens
from alloy_rag.retrieval import BM25Retriever
from alloy_rag.tokenize import tokenize


def matches(question_formula: str, name: str) -> bool:
    """Whether a question about the formula shares a family token with a chunk that holds the name."""
    marked = {token for token in question_tokens(f"the hardness of {question_formula}") if "|" in token}
    return bool(marked & set(chunk_tokens(f"a study of {name} alloys")))


@pytest.mark.parametrize(
    ("formula", "name"),
    [
        ("Al0.3CoCrFeNi", "AlxCoCrFeNi"),
        ("Al0.3CoCrFeNi", "AlXCoCrFeNi"),
        ("Al0.30CoCrFeNi", "CoCrFeNiAlx"),
        ("Ti10Cr20Fe40Co25Ni5", "Ti10Cr20Fe40CoxNi30−x"),
        ("Ti10Cr20Fe40Co25Ni5", "Cr20Fe40Ti10CoxNi(30-x)"),
        ("Ti10Cr20Fe40Co25Ni5", "Cr20Fe40Ti10Ni30 – xCox"),
        ("Ti10Cr20Fe40Co30", "Ti10Cr20Fe40CoxNi30−x"),  # the two ends of a family with a sum
        ("Ti10Cr20Fe40Ni30", "Ti10Cr20Fe40CoxNi30−x"),
        ("CrFeNiMo0.2", "CoxCrFeNiMo0.2"),  # the end without the changing element
        ("Al0.3CoCrFeNiTi0.1", "AlxCoCrFeNiTiy"),
    ],
)
def test_a_formula_matches_its_family(formula, name):
    assert matches(formula, name)


@pytest.mark.parametrize(
    ("formula", "name"),
    [
        ("Al0.3CoCrFeNi", "AlxCoCrCuFeNi"),
        ("Al0.3CoCrFeNi2", "AlxCoCrFeNi"),
        ("Ti10Cr20Fe40Co25Ni6", "Ti10Cr20Fe40CoxNi30−x"),  # 25 + 6 is not 30
        ("Al0.3CoCrFeNi", "CoCrFeNi"),  # a full formula is not a family
        ("Al0.3CoCrFeNi", "(AlxCoCrFeNi)98C2"),
        ("Al0.3CoCrFeNi", "AlxCoCr(FeNi)2"),
    ],
)
def test_a_formula_does_not_match_another_family(formula, name):
    assert not matches(formula, name)


def test_a_name_gives_its_elements_and_no_broken_pieces():
    tokens = chunk_tokens("CoxCrFeNiMo0.2 alloys")
    assert tokens.count("co") == 1 and "mo" in tokens and "alloys" in tokens
    assert not any("crfe" in token for token in tokens) and "0.2" not in tokens


def test_words_are_not_read_as_names():
    for text in ("Figure 2x shows", "the CoCrFeNi alloy at 30-x", "matrix of NbTix", "Max and Max"):
        assert family_tokens(text)[0] == []


def test_text_without_a_family_keeps_its_tokens():
    text = "Yield strength of 350 MPa at 700 °C for Co-Cr-Fe-Ni-Mo0.2 and CoCrFeNi (Table 2)."
    assert chunk_tokens(text) == tokenize(text)
    assert question_tokens("What is the yield strength?") == tokenize("What is the yield strength?")


def test_the_search_changes_only_when_the_switch_is_on():
    def chunk(name: str, body: str) -> Chunk:
        return Chunk(f"{name}::0000", name, "Results", "text", f"[Paper: {name}]", body)

    chunks = [
        chunk("family", "Tensile data of CoxCrFeNiMo0.2 alloys. 25Co gives 500 MPa."),
        chunk("other", "Tensile data of AlCrFeNiTi alloys with cr fe ni grains."),
        chunk("third", "Corrosion of steel."),
    ]
    question = "What is the strength of Co0.25CrFeNiMo0.2?"
    plain = BM25Retriever(chunks)
    switched = BM25Retriever(chunks, chunk_tokens=chunk_tokens, query_tokens=question_tokens)
    assert plain.search(question, 1)[0][0].paper_id == "other"
    assert switched.search(question, 1)[0][0].paper_id == "family"
