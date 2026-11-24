from pathlib import Path

import httpx
import pytest

from alloy_rag.data import distractors
from alloy_rag.data.compositions import composition_key
from alloy_rag.data.distractors import (
    Candidate,
    fetch_fulltext_xml,
    jats_to_markdown,
    make_client,
    search_candidates,
    select_distractors,
)

XML = (Path(__file__).parent.parent / "fixtures" / "jats_small.xml").read_text()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(distractors, "REQUEST_DELAY_S", 0)
    monkeypatch.setattr(distractors, "RETRY_BACKOFF_S", (0, 0, 0))


def test_jats_to_markdown_shared_format():
    md = jats_to_markdown(XML)
    assert "## " in md and "CoCrFeNi0.5" in md
    assert "Table 1." in md and "| " in md
    assert "Table 2." in md  # image-only table keeps its caption
    assert "Figure 2." in md
    assert "<" not in md
    assert "ref-list" not in md  # references dropped
    assert "Some paper" not in md
    assert "See Figure 2." in md  # other xrefs keep their text
    assert "ε0" in md and "\\" not in md  # MathML flattened


def test_citation_numbers_are_kept_like_in_gold_papers():
    md = jats_to_markdown(XML)
    # Brackets outside the xref (most Europe PMC papers) and inside it both give "[n]".
    assert "annealed [1,2] at 700" in md
    assert "Earlier work [3] agrees." in md
    assert "[]" not in md and "[,]" not in md


def test_main_abstract_comes_after_the_title():
    md = jats_to_markdown(XML)
    assert md.index("Tensile behavior") < md.index("The main abstract says the alloy is strong.")
    assert md.index("The main abstract") < md.index("## 1. Introduction")
    assert "graphical abstract" not in md  # only the main abstract, not the graphical or teaser ones


def test_table_inside_a_paragraph_becomes_its_own_block_after_the_paragraph():
    md = jats_to_markdown(XML)
    assert "\nYield strengths are listed in Table 3. The values are high.\n" in md
    after = md[md.index("The values are high.") :]
    assert "\nTable 3. Yield strength of the samples.\n" in after
    assert "\n| A1 | 500 |\n" in after


def test_floats_group_tables_and_figures_are_kept_after_the_body():
    md = jats_to_markdown(XML)
    after_body = md[md.index("The values are high.") :]
    assert "\nTable 4. Phases of the samples.\n" in after_body
    assert "| Sample | Phase |" in after_body and "| A1 | FCC |" in after_body
    assert "\nFigure 5. Fracture surface.\n" in after_body


@pytest.mark.parametrize("title", ["Footnotes", "FOOTNOTES", " footnotes "])
def test_footnotes_sections_are_dropped(title):
    xml = (
        f"<article><body><sec><title>Results</title><p>Kept text.</p></sec>"
        f"<sec><title>{title}</title><p>Disclaimer of the publisher.</p></sec></body></article>"
    )
    md = jats_to_markdown(xml)
    assert "Kept text." in md
    assert "footnotes" not in md.lower() and "Disclaimer" not in md
    assert "Disclaimer" not in jats_to_markdown(XML)


def cand(i, doi=None, title="HEA paper"):
    doi = f"10.1/x{i}" if doi is None else doi
    return Candidate(pmcid=f"PMC{i}", doi=doi, title=title, year=2020, journal="J", license="cc by")


def _article_mentioning(n):
    body = " ".join(f"<p>We study CoCrFeNiMo<sub>0.2</sub> here {i}.</p>" for i in range(n))
    return f"<article><body>{body}</body></article>"


def make_cands():
    return [
        cand(0, doi="https://doi.org/10.3390/E21050448"),  # gold DOI, other form
        cand(1),  # collision
        cand(2),  # no full text
        cand(3),
        cand(4, title="Correction: Effects of ..."),
        cand(5),
        cand(6),
    ]


def test_select_filters_and_stops():
    gold_key = composition_key("CoCrFeNiMo0.2")
    texts = {"PMC1": _article_mentioning(5), "PMC3": XML, "PMC5": XML}

    def fetch(pmcid):
        if pmcid == "PMC6":
            raise RuntimeError("503")
        return texts.get(pmcid)

    recs = {r.pmcid: r for r in select_distractors(make_cands(), fetch, {gold_key}, target_n=2, min_words=0)}
    status = {k: r.status for k, r in recs.items()}
    assert status["PMC0"] == "dropped_gold_doi"
    assert status["PMC1"] == "dropped_collision"
    assert status["PMC2"] == "dropped_no_fulltext"
    assert status["PMC4"] == "dropped_correction"
    assert status["PMC3"] == "kept" and status["PMC5"] == "kept"
    assert status["PMC6"] == "not_needed"  # target reached before it
    assert recs["PMC3"].n_words > 20


def test_fetch_error_is_recorded_and_loop_continues():
    texts = {"PMC3": XML}

    def fetch(pmcid):
        if pmcid in ("PMC1", "PMC2"):
            raise RuntimeError("503")
        if pmcid == "PMC0":
            return "<article><unclosed></article>"  # parse error
        return texts.get(pmcid)

    cands = [cand(0), cand(1), cand(2), cand(3)]
    recs = {r.pmcid: r.status for r in select_distractors(cands, fetch, set(), target_n=1, min_words=0)}
    assert recs == {
        "PMC0": "dropped_fetch_error",
        "PMC1": "dropped_fetch_error",
        "PMC2": "dropped_fetch_error",
        "PMC3": "kept",
    }


def test_make_client_sets_user_agent():
    with make_client() as client:
        assert client.headers["User-Agent"] == "alloy-rag/0.1 (research script)"


def _result(i):
    return {
        "pmcid": f"PMC{i}",
        "doi": f"10.1/{i}",
        "title": f"T{i}",
        "pubYear": "2021",
        "license": "cc by",
        "journalInfo": {"journal": {"title": "J"}},
    }


def test_search_candidates_pages_with_cursor():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        cursor = request.url.params["cursorMark"]
        if cursor == "*":
            body = {"resultList": {"result": [_result(1), {"doi": "no-pmcid"}]}, "nextCursorMark": "c2"}
        else:
            body = {"resultList": {"result": [_result(2), _result(3)]}, "nextCursorMark": "c2"}
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    got = search_candidates(client, max_results=3)
    assert [c.pmcid for c in got] == ["PMC1", "PMC2", "PMC3"]
    assert got[0] == Candidate("PMC1", "10.1/1", "T1", 2021, "J", "cc by")
    assert len(seen) == 2  # second page returns the same cursor, so the loop stops
    p = seen[0]
    assert p["format"] == "json" and p["resultType"] == "core" and p["pageSize"] == "25"
    assert "OPEN_ACCESS:y" in p["query"] and "HAS_FT:y" in p["query"]


def test_fetch_fulltext_xml_statuses():
    def handler(request):
        if "PMC404" in request.url.path:
            return httpx.Response(404)
        if "PMC500" in request.url.path:
            return httpx.Response(500)
        assert request.url.path.endswith("/PMC1/fullTextXML")
        return httpx.Response(200, text="<article/>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_fulltext_xml(client, "PMC1") == "<article/>"
    assert fetch_fulltext_xml(client, "PMC404") is None
    with pytest.raises(httpx.HTTPStatusError):
        fetch_fulltext_xml(client, "PMC500")


def test_alternatives_use_mathml_only():
    xml = (
        "<article xmlns:mml='http://www.w3.org/1998/Math/MathML'><body><p>Strain "
        "<inline-formula><alternatives><tex-math>\\documentclass{minimal}\\varepsilon</tex-math>"
        "<mml:math><mml:mi>ε</mml:mi></mml:math></alternatives></inline-formula> ok</p>"
        "<p>Bare <tex-math>\\alpha</tex-math>x</p></body></article>"
    )
    md = jats_to_markdown(xml)
    assert "Strain ε ok" in md
    assert "documentclass" not in md and "varepsilon" not in md and "\\" not in md


def test_caption_label_period_and_label_only():
    xml = (
        "<article><body><table-wrap><label>Table 1.</label><caption><p>Cap.</p></caption></table-wrap>"
        "<fig><label>Figure 3</label></fig></body></article>"
    )
    md = jats_to_markdown(xml)
    assert "Table 1. Cap." in md and ".." not in md
    assert "Figure 3." in md


def test_duplicates_are_dropped_without_fetching():
    fetched = []

    def fetch(pmcid):
        fetched.append(pmcid)
        return XML

    cands = [
        cand(1, doi="10.1/a"),
        cand(1, doi="10.1/b"),  # same pmcid
        cand(2, doi="https://doi.org/10.1/A"),  # same DOI, other form
        cand(3, doi=""),
        cand(4, doi=""),  # empty DOIs never collide
    ]
    recs = {
        (i, r.pmcid): r.status for i, r in enumerate(select_distractors(cands, fetch, set(), target_n=10, min_words=0))
    }
    assert [s for s in recs.values()] == ["kept", "dropped_duplicate", "dropped_duplicate", "kept", "kept"]
    assert sorted(fetched) == ["PMC1", "PMC3", "PMC4"]


@pytest.mark.parametrize("title", ["Publisher Correction: x", "AUTHOR CORRECTION: x", "Retraction: x"])
def test_more_correction_prefixes(title):
    recs = select_distractors([cand(1, title=title)], lambda p: XML, set(), target_n=5)
    assert recs[0].status == "dropped_correction"


def test_search_stops_on_empty_page():
    calls = []

    def handler(request):
        calls.append(request.url.params["cursorMark"])
        if request.url.params["cursorMark"] == "*":
            return httpx.Response(200, json={"resultList": {"result": [_result(1)]}, "nextCursorMark": "c2"})
        return httpx.Response(200, json={"resultList": {"result": []}, "nextCursorMark": "c3"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert [c.pmcid for c in search_candidates(client, 50)] == ["PMC1"]
    assert calls == ["*", "c2"]


def test_collision_needs_enough_mentions():
    gold_key = composition_key("CoCrFeNiMo0.2")
    texts = {"PMC1": _article_mentioning(1), "PMC2": _article_mentioning(4), "PMC3": _article_mentioning(5)}
    recs = {
        r.pmcid: r
        for r in select_distractors([cand(1), cand(2), cand(3)], texts.get, {gold_key}, target_n=9, min_words=0)
    }
    assert recs["PMC1"].status == "kept" and recs["PMC1"].gold_mentions_max == 1
    assert recs["PMC2"].status == "kept" and recs["PMC2"].gold_mentions_max == 4
    assert recs["PMC3"].status == "dropped_collision" and recs["PMC3"].gold_mentions_max == 5
    recs = {
        r.pmcid: r.status
        for r in select_distractors([cand(1)], texts.get, {gold_key}, 9, collision_min_mentions=1, min_words=0)
    }
    assert recs["PMC1"] == "dropped_collision"


def test_parallel_prefetch_keeps_candidate_order_and_target():
    fetched = []

    def fetch(pmcid):
        fetched.append(pmcid)
        return XML

    cands = [cand(i) for i in range(1, 31)]
    recs = select_distractors(cands, fetch, set(), target_n=3, min_words=0)
    assert [r.status for r in recs[:3]] == ["kept"] * 3
    assert all(r.status == "not_needed" for r in recs[3:])
    assert len(fetched) < 30  # stops fetching after the batch that reaches the target


def test_fetch_cache(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if "PMC404" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, text="<article/>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_fulltext_xml(client, "PMC1", cache_dir=tmp_path) == "<article/>"
    assert fetch_fulltext_xml(client, "PMC1", cache_dir=tmp_path) == "<article/>"
    assert fetch_fulltext_xml(client, "PMC404", cache_dir=tmp_path) is None
    assert fetch_fulltext_xml(client, "PMC404", cache_dir=tmp_path) is None
    assert len(calls) == 2
    assert (tmp_path / "PMC1.xml").exists() and (tmp_path / "PMC404.none").exists()


def _counting_client(statuses):
    calls = []

    def handler(request):
        calls.append(1)
        code = statuses[min(len(calls), len(statuses)) - 1]
        return httpx.Response(code, text="<article/>")

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_retry_502_then_success():
    client, calls = _counting_client([502, 200])
    assert fetch_fulltext_xml(client, "PMC1") == "<article/>"
    assert len(calls) == 2


def test_retry_gives_up_after_four_attempts():
    client, calls = _counting_client([502])
    with pytest.raises(httpx.HTTPStatusError):
        fetch_fulltext_xml(client, "PMC1")
    assert len(calls) == 4


def test_retry_does_not_repeat_a_400():
    client, calls = _counting_client([400])
    with pytest.raises(httpx.HTTPStatusError):
        fetch_fulltext_xml(client, "PMC1")
    assert len(calls) == 1


def test_retry_on_timeout_then_success():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, text="<article/>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_fulltext_xml(client, "PMC1") == "<article/>"


def test_atomic_write_replaces_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "sub" / "a.xml"
    distractors._atomic_write_text(target, "one")
    distractors._atomic_write_text(target, "two")
    assert target.read_text() == "two"
    assert [p.name for p in target.parent.iterdir()] == ["a.xml"]


def test_failed_write_keeps_old_file_and_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "a.xml"
    distractors._atomic_write_text(target, "good")

    def boom(src, dst):
        raise OSError("disk")

    monkeypatch.setattr(distractors.os, "replace", boom)
    with pytest.raises(OSError):
        distractors._atomic_write_text(target, "new")
    assert target.read_text() == "good"
    assert [p.name for p in tmp_path.iterdir()] == ["a.xml"]


def test_deep_sections_are_not_headings():
    xml = (
        "<article><body><sec><title>One</title><sec><title>Two</title>"
        "<sec><title>Three</title><p>Text.</p></sec></sec></sec></body></article>"
    )
    md = jats_to_markdown(xml)
    assert "## One" in md and "## Two" in md
    assert "## Three" not in md and "\nThree.\n" in md


def test_fetch_error_records_reason():
    def fetch(pmcid):
        if pmcid == "PMC1":
            raise RuntimeError("503 " + "x" * 300)
        return "<article><unclosed></article>"

    recs = {r.pmcid: r for r in select_distractors([cand(1), cand(2)], fetch, set(), target_n=5)}
    assert recs["PMC1"].status == "dropped_fetch_error"
    assert recs["PMC1"].error.startswith("RuntimeError: 503") and len(recs["PMC1"].error) <= 120
    assert recs["PMC2"].status == "dropped_fetch_error" and recs["PMC2"].error.startswith("ParseError")


def test_search_titles_are_unescaped():
    def handler(request):
        r = _result(1)
        r["title"] = "Fe&lt;sub&gt;2&lt;/sub&gt; &amp; Co"
        return httpx.Response(200, json={"resultList": {"result": [r]}, "nextCursorMark": "*"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert search_candidates(client, 5)[0].title == "Fe2 & Co"


def _long_article(n_words):
    return "<article><body><p>" + "word " * n_words + "</p></body></article>"


def test_a_paper_under_the_minimum_length_is_dropped_as_too_short():
    texts = {"PMC1": _long_article(197), "PMC2": _long_article(1600)}
    recs = {r.pmcid: r for r in select_distractors([cand(1), cand(2)], texts.get, set(), target_n=5)}
    assert recs["PMC1"].status == "dropped_too_short" and recs["PMC1"].n_words == 197
    assert recs["PMC1"].markdown == ""
    assert recs["PMC2"].status == "kept"
    assert distractors.MIN_WORDS == 1500


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("AlCoCrFeNi<sub>2.1</sub> Eutectic Alloy", "AlCoCrFeNi2.1 Eutectic Alloy"),
        ("Fe&lt;sub&gt;2&lt;/sub&gt; &amp; Co", "Fe2 & Co"),
        ("<i>In situ</i> study of grains &lt;10 μm", "In situ study of grains <10 μm"),
    ],
)
def test_clean_title_removes_markup_and_entities(raw, clean):
    assert distractors.clean_title(raw) == clean


def test_word_named_gold_alloys_count_as_mentions():
    q235 = "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004"
    in718 = "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012"
    text = "The Q235 steel was coated. " * 5 + "Inconel 718 (IN718) is a superalloy."
    assert distractors.max_gold_mentions(text, {q235}) == 5
    assert distractors.max_gold_mentions(text, {in718}) == 2
    assert distractors.max_gold_mentions(text, set()) == 0  # a name counts only for an alloy in the ground truth


def test_a_paper_about_a_word_named_gold_alloy_is_a_collision():
    q235 = "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004"
    texts = {
        "PMC1": "<article><body><p>" + "Hardness of Q235 steel. " * 5 + "</p></body></article>",
        "PMC2": "<article><body><p>" + "Hardness of Q235 steel. " * 4 + "</p></body></article>",
    }
    recs = {r.pmcid: r for r in select_distractors([cand(1), cand(2)], texts.get, {q235}, target_n=5, min_words=0)}
    assert recs["PMC1"].status == "dropped_collision" and recs["PMC1"].gold_mentions_max == 5
    assert recs["PMC2"].status == "kept" and recs["PMC2"].gold_mentions_max == 4


def _article(body: str, floats: str = "", abstract: str = "") -> str:
    front = f"<front><article-meta>{abstract}</article-meta></front>" if abstract else ""
    group = f"<floats-group>{floats}</floats-group>" if floats else ""
    return f"<article>{front}<body>{body}</body>{group}</article>"


_FLOAT_T1 = '<table-wrap id="T1"><label>Table 1</label><caption><p>Cited table.</p></caption></table-wrap>'
_FLOAT_T9 = '<table-wrap id="T9"><label>Table 9</label><caption><p>Uncited table.</p></caption></table-wrap>'
_FLOAT_F2 = '<fig id="F2"><label>Figure 2</label><caption><p>Cited twice.</p></caption></fig>'


def test_floats_group_float_lands_after_the_paragraph_that_first_cites_it():
    body = (
        "<sec><title>1. Introduction</title><p>Plain intro.</p></sec>"
        '<sec><title>2. Results</title><p>See <xref ref-type="table" rid="T1">Table 1</xref> for data.</p>'
        "<p>Later text.</p></sec>"
        "<sec><title>3. Conclusions</title><p>The end.</p></sec>"
    )
    md = jats_to_markdown(_article(body, _FLOAT_T1 + _FLOAT_T9))
    assert md.index("## 2. Results") < md.index("Table 1. Cited table.") < md.index("Later text.")
    assert md.index("for data.") < md.index("Table 1. Cited table.")
    assert md.count("Table 1. Cited table.") == 1


def test_uncited_floats_group_float_goes_at_the_end():
    body = '<sec><title>1. A</title><p>Cites <xref rid="T1">T</xref>.</p></sec><sec><title>2. Conclusions</title><p>Done.</p></sec>'
    md = jats_to_markdown(_article(body, _FLOAT_T1 + _FLOAT_T9))
    assert md.index("Table 1. Cited table.") < md.index("Done.") < md.index("Table 9. Uncited table.")
    assert md.rstrip().endswith("Table 9. Uncited table.")


def test_float_cited_in_two_places_is_placed_once_at_the_first():
    body = (
        '<sec><title>1. A</title><p>One <xref rid="F2">Figure 2</xref>.</p></sec>'
        '<sec><title>2. B</title><p>Two <xref rid="F2">Figure 2</xref>.</p></sec>'
    )
    md = jats_to_markdown(_article(body, _FLOAT_F2))
    assert md.count("Cited twice.") == 1
    assert md.index("One Figure 2.") < md.index("Cited twice.") < md.index("## 2. B")


def test_xref_with_several_ids_places_each_float():
    body = '<sec><title>1. A</title><p>Both <xref rid="T1 F2">Table 1, Figure 2</xref>.</p><p>Next.</p></sec>'
    md = jats_to_markdown(_article(body, _FLOAT_T1 + _FLOAT_F2))
    assert md.index("Both") < md.index("Table 1. Cited table.") < md.index("Cited twice.") < md.index("Next.")


def test_abstract_is_one_paragraph_with_an_inline_label_and_no_heading():
    abstract = (
        "<abstract><title>Abstract</title><sec><title>Background</title><p>First.</p></sec><p>Second.</p></abstract>"
    )
    md = jats_to_markdown(_article("<sec><title>1. Intro</title><p>Text.</p></sec>", abstract=abstract))
    assert md.startswith("Abstract: First. Second.\n\n## 1. Intro")
    assert "## Abstract" not in md and "## Background" not in md


def test_abstract_label_on_plain_abstract():
    md = jats_to_markdown(XML)
    assert "Abstract: The main abstract says the alloy is strong." in md
    assert "## Abstract" not in md


@pytest.mark.parametrize(
    "title",
    [
        "Conflicts of Interest",
        "Conflict of interest",
        "AUTHOR CONTRIBUTIONS",
        "Data Availability Statement",
        "Funding",
        "Funding Statement",
        "Informed Consent Statement",
        "Institutional Review Board Statement",
        "Contributor Information",
        "Acknowledgments",
        "Acknowledgements",
        "Declaration of Competing Interest",
        "Supplementary Materials",
        "7. Funding",
    ],
)
def test_back_matter_sections_are_dropped(title):
    xml = _article(
        f"<sec><title>Results</title><p>Kept text.</p></sec><sec><title>{title}</title><p>Back matter.</p></sec>"
    )
    md = jats_to_markdown(xml)
    assert "Kept text." in md
    assert "Back matter." not in md and title.lstrip("7. ") not in md


def test_sections_that_only_resemble_back_matter_are_kept():
    xml = _article("<sec><title>Fundamentals of Creep</title><p>Kept text.</p></sec>")
    assert "Kept text." in jats_to_markdown(xml)
