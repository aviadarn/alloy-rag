import re
from pathlib import Path

from litxbench.core.utils import doi_to_name
from litxbench.litxalloy import papers

from alloy_rag.data.gold import (
    EXCLUDED_DOIS,
    GOLD_DOIS,
    export_gold_papers,
    gold_paper_ids,
    normalize_doi,
)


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


def test_export_gold_papers_clean(tmp_path):
    paths = export_gold_papers(tmp_path)
    assert len(paths) == 19
    for p in paths:
        text = p.read_text()
        assert len(text.split()) > 1000
        assert re.search(r"\\[A-Za-z]+", text) is None, p.name
        for residue in ("$", "\\mathrm", "_{", "^{", "!["):
            assert residue not in text, (p.name, residue)
        # A single-character LaTeX subscript such as "Cr_8" must not survive outside math.
        assert re.search(r"[A-Za-z\)]_\d", text) is None, p.name
        assert "\\" not in text, p.name  # no backslash at all, not even from \{111\} or \,
        assert re.search(r"&[a-z]+;", text) is None, p.name  # HTML entities are unescaped
        # Front matter that distractors never have: date lines and email addresses.
        assert re.search(r"^\W*Received\b", text, re.MULTILINE | re.IGNORECASE) is None, p.name
        assert re.search(r"[\w.+-]+@[\w-]+\.\w", text) is None, p.name
    e = (tmp_path / "doi_10_3390__e21050448.md").read_text()
    assert "average grain size of approximately 20 μm" in e
    assert "CoCrFeNiMo0.2" in e


def test_export_writes_utf8_whatever_the_locale(tmp_path, monkeypatch):
    encodings = []
    write_text = Path.write_text

    def spy(self, data, encoding=None, **kwargs):
        encodings.append(encoding)
        return write_text(self, data, encoding=encoding, **kwargs)

    monkeypatch.setattr(Path, "write_text", spy)
    export_gold_papers(tmp_path)
    assert set(encodings) == {"utf-8"}
