import csv
import json

import httpx
import numpy as np
import pytest
from test_retrieval import FakeEncoder

from alloy_rag import corpus_scale
from alloy_rag.chunking import load_corpus
from alloy_rag.corpus_scale import SubsetDense, build, format_curve, merge_pools, nested_corpora, run_curve
from alloy_rag.data.distractors import Candidate, jats_to_markdown
from alloy_rag.retrieval import QUERY_PREFIX, DenseRetriever, _normalize


def candidate(pmcid: str) -> Candidate:
    return Candidate(pmcid, f"10.1/{pmcid}", f"Title {pmcid}", 2024, "J", "cc by")


def jats(title: str, text: str = "", words: int = 1600) -> str:
    body = f"{text} " + "filler " * words
    return (
        f"<article><front><article-meta><title-group><article-title>{title}</article-title></title-group>"
        f"</article-meta></front><body><sec><title>Results</title><p>{body}</p></sec></body></article>"
    )


def test_merge_pools_keeps_the_first_pool_of_each_paper_and_the_order():
    merged = merge_pools([candidate("A")], [candidate("B"), candidate("A")], [candidate("C"), candidate("B")])
    assert [(pool, c.pmcid) for pool, c in merged] == [("strict", "A"), ("strict", "B"), ("broad", "C")]


def test_nested_corpora_all_hold_base_and_grow_inside_a_seed():
    base, strict, broad = {"g1", "d1"}, {f"s{i}" for i in range(6)}, {f"b{i}" for i in range(4)}
    corpora = nested_corpora(base, strict, broad, sizes=(5, 8, 12), seeds=(0, 1))
    # 12 is all the papers, so it is left out: the "all" corpus is that point.
    assert [(c.name, c.seed, len(c.papers)) for c in corpora] == [
        ("base", None, 2),
        ("5", 0, 5),
        ("5", 1, 5),
        ("8", 0, 8),
        ("8", 1, 8),
        ("strict", None, 8),
        ("all", None, 12),
    ]
    assert all(base <= c.papers for c in corpora)
    by_key = {(c.name, c.seed): c.papers for c in corpora}
    assert by_key["5", 0] < by_key["8", 0]
    assert by_key["8", 0] != by_key["8", 1]
    assert corpora == nested_corpora(base, strict, broad, sizes=(5, 8, 12), seeds=(0, 1))


def write_big(folder, papers: dict[str, str], gold: dict[str, str], records: list[dict]) -> None:
    for name, texts in (("gold", gold), ("distractors", papers)):
        (folder / "papers" / name).mkdir(parents=True)
        for paper_id, text in texts.items():
            (folder / "papers" / name / f"{paper_id}.md").write_text(text, encoding="utf-8")
    with (folder / "distractors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pool", "published", "pmcid", "status"])
        writer.writeheader()
        writer.writerows(records)


@pytest.fixture
def big(tmp_path):
    folder = tmp_path / "big"
    gold = {"gold1": "# Paper one\n\n## Results\n\nThe hardness of alloy X9 was 512 HV after annealing.\n"}
    papers = {
        "PMC1": "# Two\n\n## Results\n\nSteel hardness was 300 HV.\n",
        "PMC2": "# Three\n\n## Results\n\nThe hardness of alloy X8 after annealing was 100 HV.\n",
        "PMC3": "# Four\n\n## Results\n\nCatalysis of water on a surface.\n",
    }
    records = [
        {"pool": "strict", "published": True, "pmcid": "PMC1", "status": "kept"},
        {"pool": "strict", "published": False, "pmcid": "PMC2", "status": "kept"},
        {"pool": "broad", "published": False, "pmcid": "PMC3", "status": "kept"},
        {"pool": "broad", "published": False, "pmcid": "PMC4", "status": "dropped_too_short"},
    ]
    write_big(folder, papers, gold, records)
    question = {
        "qid": "q1",
        "paper_id": "gold1",
        "split": "dev",
        "question": "What was the hardness of alloy X9 after annealing?",
        "answerable": True,
        "figure_only": False,
        "gold_value": 512.0,
        "unit": "HV",
        "qualifier": "EXACT",
        "source": "The hardness of alloy X9 was 512 HV after annealing.",
        "source_type": "quote",
        "property": "hardness",
        "siblings": [],
    }
    lines = [question, question | {"qid": "q2", "split": "test"}]
    (folder / "questions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return folder


def test_subset_dense_ranks_like_a_dense_retriever_built_on_the_subset(big):
    chunks = load_corpus(big, "section")
    encoder = FakeEncoder()
    full = DenseRetriever(chunks, encoder=encoder)
    picked = [i for i, chunk in enumerate(chunks) if chunk.paper_id != "PMC2"]
    subset = [chunks[i] for i in picked]
    query = "hardness of alloy X9"
    sliced = SubsetDense(subset, full._vectors[picked], lambda q: _normalize(encoder.encode([QUERY_PREFIX + q]))[0])
    want = DenseRetriever(subset, encoder=encoder).search(query, 5)
    got = sliced.search(query, 5)
    assert [chunk.chunk_id for chunk, _ in got] == [chunk.chunk_id for chunk, _ in want]
    assert np.allclose([score for _, score in got], [score for _, score in want])


def test_run_curve_scores_dev_only_and_embeds_the_chunks_once(big, tmp_path):
    encoder = FakeEncoder()
    encoders = {"BAAI/bge-small-en-v1.5": encoder}
    out = tmp_path / "out"
    result = run_curve(big, out, ["bm25", "hybrid"], "cpu", encoders)
    points = [(p["row"], p["corpus"], p["papers"]) for p in result["points"]]
    assert points == [
        ("bm25", "base", 2),
        ("bm25", "strict", 3),
        ("bm25", "all", 4),
        ("hybrid", "base", 2),
        ("hybrid", "strict", 3),
        ("hybrid", "all", 4),
    ]
    assert {q["qid"] for p in result["points"] for q in p["questions"]} == {"q1"}
    assert all(p["metrics"]["hit@10"] == 1.0 for p in result["points"])
    assert [len(call) for call in encoder.calls] == [8, 1]  # the 8 chunks once, then the one question
    assert "vs_base" not in result["points"][0]
    assert result["points"][1]["vs_base"]["paired"]["hit@10"]["diff"] == 0.0
    # A later call adds its row and keeps the others.
    again = run_curve(big, out, ["dense"], "cpu", encoders)
    assert {p["row"] for p in again["points"]} == {"bm25", "hybrid", "dense"}
    assert "| dense | all | 4 |" in format_curve(again)


def published_data(tmp_path, distractor_xml: str):
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir()
    (data / "raw" / "europepmc").mkdir(parents=True)
    (data / "papers" / "gold" / "gold1.md").write_text("# Gold\n", encoding="utf-8")
    (data / "papers" / "distractors" / "PMC1.md").write_text(jats_to_markdown(distractor_xml), encoding="utf-8")
    (data / "raw" / "europepmc" / "PMC1.xml").write_text(distractor_xml, encoding="utf-8")
    (data / "questions.jsonl").write_text("", encoding="utf-8")
    (data / "ground_truth.csv").write_text("composition_key\n", encoding="utf-8")
    header = "pmcid,doi,title,year,journal,license,status,n_words,gold_mentions_max,error\n"
    (data / "distractors.csv").write_text(header + "PMC1,10.1/PMC1,T,2024,J,cc by,kept,1600,0,\n", encoding="utf-8")
    return data


def europe_pmc(requests: list[str], mirror: tuple[str, ...] = ("PMC2",)) -> httpx.Client:
    """Europe PMC with three papers, and the bulk mirror with the papers in `mirror`."""

    def handler(request):
        requests.append(str(request.url))
        if request.url.host.startswith("pmc-oa-opendata"):
            pmcid = request.url.path.split("/")[1].split(".")[0]
            return httpx.Response(200, text=jats(f"{pmcid} mirror")) if pmcid in mirror else httpx.Response(404)
        if request.url.path.endswith("/search"):
            ids = ["PMC1", "PMC2"] if "hardness" in request.url.params["query"] else ["PMC2", "PMC3"]
            found = [{"pmcid": i, "doi": f"10.1/{i}", "title": i, "pubYear": "2024"} for i in ids]
            return httpx.Response(200, json={"resultList": {"result": found}})
        pmcid = request.url.path.split("/")[-2]
        return httpx.Response(200, text=jats(pmcid, words=10 if pmcid == "PMC3" else 1600))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_build_adds_both_pools_and_leaves_the_published_data_alone(tmp_path, monkeypatch):
    monkeypatch.setattr("alloy_rag.data.distractors.REQUEST_DELAY_S", 0)
    data = published_data(tmp_path, jats("One"))
    before = {path: path.read_bytes() for path in data.rglob("*") if path.is_file()}
    requests: list[str] = []
    big = tmp_path / "big"
    counts = build(data, big, europe_pmc(requests), lambda line: None)
    assert counts == {("strict", "kept"): 2, ("broad", "dropped_too_short"): 1}
    assert sorted(path.stem for path in (big / "papers" / "distractors").glob("*.md")) == ["PMC1", "PMC2"]
    with (big / "distractors.csv").open(newline="", encoding="utf-8") as f:
        assert [(r["pmcid"], r["published"]) for r in csv.DictReader(f)] == [
            ("PMC1", "True"),
            ("PMC2", "False"),
            ("PMC3", "False"),
        ]
    assert {path: path.read_bytes() for path in data.rglob("*") if path.is_file()} == before
    assert not any("PMC1" in url for url in requests)  # its XML came from the published cache
    # PMC2 is in the mirror. PMC3 is not, so Europe PMC gives it.
    assert (big / "papers" / "distractors" / "PMC2.md").read_text(encoding="utf-8").startswith("## PMC2 mirror")
    assert [url for url in requests if "fullTextXML" in url] == [url for url in requests if "PMC3/fullTextXML" in url]
    # A rerun reads the saved candidates and the cache, so it asks the network for nothing.
    requests.clear()
    assert build(data, big, europe_pmc(requests), lambda line: None) == counts
    assert requests == []


def test_build_stops_when_a_published_distractor_changed(tmp_path, monkeypatch):
    monkeypatch.setattr("alloy_rag.data.distractors.REQUEST_DELAY_S", 0)
    data = published_data(tmp_path, jats("One"))
    (data / "papers" / "distractors" / "PMC1.md").write_text("other text", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing or changed: PMC1"):
        build(data, tmp_path / "big", europe_pmc([]), lambda line: None)


def test_build_refuses_the_published_folder(tmp_path):
    with pytest.raises(SystemExit, match="published data folder"):
        build(tmp_path, tmp_path, europe_pmc([]))


def test_the_published_check_stops_on_other_numbers(capsys):
    corpus_scale._check_published({"hit@10": 0.7676, "value@10": 0.7568})
    assert "check passed" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not the published"):
        corpus_scale._check_published({"hit@10": 0.75, "value@10": 0.7568})
