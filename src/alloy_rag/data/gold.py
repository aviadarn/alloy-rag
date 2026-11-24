from litxbench.core.utils import doi_to_name

_GOLD_DOI_LIST = [
    "10.1016/j.proeng.2012.03.043",
    "10.1038/ncomms10602",
    "10.1038/s41467-019-08460-2",
    "10.1038/s41467-019-10533-1",
    "10.1038/s41598-017-16509-9",
    "10.1038/s41598-019-43329-w",
    "10.1155/2019/2157592",
    "10.3390/coatings9010016",
    "10.3390/e16020870",
    "10.3390/e18050189",
    "10.3390/e21010015",
    "10.3390/e21020114",
    "10.3390/e21020122",
    "10.3390/e21020169",
    "10.3390/e21030288",
    "10.3390/e21050448",
    "10.3390/ma12071136",
    "10.3390/met10111466",
    "10.3390/met9030351",
]

# Maps each LitXBench paper id to its DOI.
GOLD_DOIS: dict[str, str] = {doi_to_name(doi): doi for doi in _GOLD_DOI_LIST}

# DOIs that must never be used as distractor papers.
EXCLUDED_DOIS: set[str] = {"10.3390/e18080289"}

_DOI_PREFIXES = ("https://doi.org/", "http://dx.doi.org/", "doi:")


def normalize_doi(doi: str) -> str:
    """Lowercase a DOI, trim whitespace and drop any URL or doi: prefix."""
    doi = doi.strip().lower()
    for prefix in _DOI_PREFIXES:
        doi = doi.removeprefix(prefix)
    return doi.strip()


def gold_paper_ids() -> list[str]:
    return sorted(GOLD_DOIS)
