from litxbench.core.utils import doi_to_name
from litxbench.litxalloy import papers

from alloy_rag.data.gold import EXCLUDED_DOIS, GOLD_DOIS, gold_paper_ids, normalize_doi


def test_gold_dois_match_litxbench():
    assert len(GOLD_DOIS) == 19
    assert set(GOLD_DOIS) == set(papers)
    assert all(doi_to_name(doi) == pid for pid, doi in GOLD_DOIS.items())
    assert "10.3390/e18080289" in EXCLUDED_DOIS


def test_normalize_doi():
    assert normalize_doi("https://doi.org/10.3390/E21050448") == "10.3390/e21050448"
    assert normalize_doi(" doi:10.1038/NCOMMS10602 ") == "10.1038/ncomms10602"


def test_gold_paper_ids_sorted():
    ids = gold_paper_ids()
    assert ids == sorted(ids) and len(ids) == 19
