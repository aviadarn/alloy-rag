from pathlib import Path

from litxbench.core.utils import doi_to_name, load_transcribed_paper_text_only

from alloy_rag.data.text_format import normalize_markdown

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


def export_gold_papers(out_dir: Path) -> list[Path]:
    """Write every gold paper as normalized markdown to <out_dir>/<paper_id>.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for paper_id in gold_paper_ids():
        path = out_dir / f"{paper_id}.md"
        path.write_text(normalize_markdown(load_transcribed_paper_text_only(paper_id)), encoding="utf-8")
        paths.append(path)
    return paths
