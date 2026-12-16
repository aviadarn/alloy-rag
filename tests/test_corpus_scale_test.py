import subprocess

import pytest

from alloy_rag import corpus_scale_test
from alloy_rag.corpus_scale_test import blocked, check_published, compare_rows


def rows(values: dict[str, bool | None]) -> list[dict]:
    return [{"qid": qid, "value_ctx": value, "figure_only": False} for qid, value in values.items()]


def test_clear_needs_the_interval_and_every_paper_left_out():
    paper_of = {f"q{paper}{n}": f"p{paper}" for paper in range(6) for n in range(4)}
    nothing = rows(dict.fromkeys(paper_of, False))
    everywhere = rows({qid: qid.endswith(("0", "1")) for qid in paper_of})
    result = compare_rows(nothing, everywhere, "value_ctx", paper_of)
    assert (result["diff"], result["won"], result["lost"], result["clear"]) == (0.5, 12, 0, True)
    one_paper = rows({qid: qid.startswith("q0") for qid in paper_of})
    result = compare_rows(nothing, one_paper, "value_ctx", paper_of)
    assert result["without_one_paper"][0] == 0.0 and not result["clear"]
    worse = compare_rows(everywhere, nothing, "value_ctx", paper_of)
    assert worse["diff"] == -0.5 and worse["clear"]


def test_questions_without_the_metric_are_left_out():
    paper_of = {"a": "p", "b": "r", "c": "r"}
    result = compare_rows(
        rows({"a": False, "b": False, "c": None}), rows({"a": True, "b": True, "c": None}), "value_ctx", paper_of
    )
    assert (result["n"], result["papers"]) == (2, 2)


def test_check_published_allows_one_question(monkeypatch):
    metrics = {"hit@10": 0.753, "value@10": 0.777, "n_hit": 81, "n_value": 175}
    monkeypatch.setattr(corpus_scale_test, "row_metrics", lambda scores: metrics)
    check_published("test", "hybrid@169", [])
    metrics["value@10"] = 0.777 - 1 / 175
    check_published("test", "hybrid@169", [])
    metrics["value@10"] = 0.777 - 2 / 175
    with pytest.raises(SystemExit, match="not the published 77.7"):
        check_published("test", "hybrid@169", [])


def test_blocked_until_the_plan_and_the_code_are_committed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], check=True)

    git("init", "-q")
    (tmp_path / "src" / "alloy_rag").mkdir(parents=True)
    code, plan, out = tmp_path / "src" / "alloy_rag" / "a.py", tmp_path / "plan.md", tmp_path / "out"
    code.write_text("x = 1\n")
    plan.write_text("plan\n")
    assert "does not track" in blocked(plan, out)
    git("add", ".")
    git("commit", "-qm", "plan")
    assert blocked(plan, out) is None
    code.write_text("x = 2\n")
    assert "uncommitted" in blocked(plan, out)
    git("checkout", "-q", ".")
    out.mkdir()
    (out / "test.json").write_text("{}")
    assert "one run" in blocked(plan, out)
