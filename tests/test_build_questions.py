import json
from types import SimpleNamespace

import pytest

from alloy_rag import build_questions

OUTPUT_FILES = ["questions.jsonl", "questions_dropped.csv", "questions_review.csv", "questions_meta.json"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_template_run_writes_every_output(tmp_path, capsys):
    build_questions.main(["--seed", "0", "--out", str(tmp_path)])
    assert all((tmp_path / name).exists() for name in OUTPUT_FILES)
    assert not (tmp_path / "questions_cost.json").exists()

    records = read_jsonl(tmp_path / "questions.jsonl")
    meta = json.loads((tmp_path / "questions_meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and meta["seed_used"] >= 0
    assert len(meta["dev_paper_ids"]) == 6
    assert {r["paper_id"] for r in records if r["split"] == "dev"} == set(meta["dev_paper_ids"])
    assert {r["split"] for r in records} == {"dev", "test"}
    assert meta["counts"]["dev"]["answerable"] >= 80
    assert meta["counts"]["wording"] == {"template": len(records)}
    assert sum(meta["counts"]["alloy_name_source"].values()) == len(records)
    assert meta["cost"] is None
    assert "dev" in capsys.readouterr().out
    # No distractor papers in the output folder, so the mentions are unknown.
    assert {r["distractor_alloy_mentions"] for r in records} == {None}
    assert meta["counts"]["distractor_alloy_mentions"] is None


def test_distractor_alloy_mentions_are_counted_from_the_distractor_papers(tmp_path):
    papers = tmp_path / "papers" / "distractors"
    papers.mkdir(parents=True)
    (papers / "PMC1.md").write_text("The CoCrFeNiMo0.2 alloy and Inconel 718.", encoding="utf-8")
    build_questions.main(["--seed", "0", "--out", str(tmp_path)])

    records = read_jsonl(tmp_path / "questions.jsonl")
    mentions = {r["composition"]: r["distractor_alloy_mentions"] for r in records}
    assert mentions["CoCrFeNiMo0.2"] == 1
    assert mentions["Inconel 718 (IN718)"] == 1
    assert set(mentions.values()) == {0, 1}
    meta = json.loads((tmp_path / "questions_meta.json").read_text(encoding="utf-8"))
    counts = meta["counts"]["distractor_alloy_mentions"]
    assert sum(counts.values()) == len(records) and set(counts) == {"0", "1"}


class RefusingClient:
    """A stand-in for anthropic.Anthropic() whose model refuses every call, so no network is used."""

    def __init__(self):
        self.messages = self
        self.calls = 0

    def parse(self, **kwargs):
        self.calls += 1
        usage = SimpleNamespace(input_tokens=10, output_tokens=1)
        return SimpleNamespace(stop_reason="refusal", parsed_output=None, usage=usage)


def test_llm_run_words_every_question_and_writes_the_cost(tmp_path, monkeypatch):
    client = RefusingClient()
    monkeypatch.setattr(build_questions.anthropic, "Anthropic", lambda: client)
    build_questions.main(["--llm", "--seed", "0", "--out", str(tmp_path)])

    records = read_jsonl(tmp_path / "questions.jsonl")
    assert client.calls == len(records)
    assert {r["wording"] for r in records} == {"template_fallback"}
    cost = json.loads((tmp_path / "questions_cost.json").read_text(encoding="utf-8"))
    assert cost["calls"] == len(records)
    assert cost["input_tokens"] == 10 * len(records)
    meta = json.loads((tmp_path / "questions_meta.json").read_text(encoding="utf-8"))
    assert meta["cost"] == cost


class CrashingClient(RefusingClient):
    """Refuses like RefusingClient, but crashes on the 5th call."""

    def parse(self, **kwargs):
        if self.calls == 4:
            raise RuntimeError("power cut")
        return super().parse(**kwargs)


def test_llm_run_that_crashes_resumes_from_its_progress_file(tmp_path, monkeypatch):
    monkeypatch.setattr(build_questions.anthropic, "Anthropic", lambda: CrashingClient())
    try:
        build_questions.main(["--llm", "--seed", "0", "--out", str(tmp_path)])
    except RuntimeError:
        pass
    progress = tmp_path / "questions_wording_progress.jsonl"
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 4

    client = RefusingClient()
    monkeypatch.setattr(build_questions.anthropic, "Anthropic", lambda: client)
    build_questions.main(["--llm", "--seed", "0", "--out", str(tmp_path)])
    records = read_jsonl(tmp_path / "questions.jsonl")
    assert client.calls == len(records) - 4
    assert {r["wording_note"] for r in records} == {"the model refused"}


def test_limit_words_only_the_first_questions(tmp_path, monkeypatch):
    client = RefusingClient()
    monkeypatch.setattr(build_questions.anthropic, "Anthropic", lambda: client)
    build_questions.main(["--llm", "--limit", "3", "--seed", "0", "--out", str(tmp_path)])

    records = read_jsonl(tmp_path / "questions.jsonl")
    assert client.calls == 3
    assert [r["wording"] for r in records[:3]] == ["template_fallback"] * 3
    assert {r["wording"] for r in records[3:]} == {"template"}
    cost = json.loads((tmp_path / "questions_cost.json").read_text(encoding="utf-8"))
    assert cost["calls"] == 3


def test_limit_needs_llm(tmp_path):
    with pytest.raises(SystemExit):
        build_questions.main(["--limit", "3", "--out", str(tmp_path)])


def _saved(record, **extra):
    return {
        "qid": record["qid"],
        "template": record["question"],
        "question": "Reworded: " + record["question"],
        "wording": "llm",
        "wording_note": "",
        "usage": {"calls": 1, "failed_calls": 0, "input_tokens": 10, "output_tokens": 5},
        **extra,
    }


def _no_client(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a client was created without --llm")

    monkeypatch.setattr(build_questions.anthropic, "Anthropic", refuse)


def test_offline_rebuild_reuses_saved_wordings_and_skips_changed_templates(tmp_path, monkeypatch, capsys):
    _no_client(monkeypatch)
    build_questions.main(["--seed", "0", "--out", str(tmp_path)])
    records = read_jsonl(tmp_path / "questions.jsonl")
    saved = [_saved(r) for r in records[:3]]
    saved[2]["template"] = "A different template."  # the builder changed this question
    progress = tmp_path / build_questions.PROGRESS_FILE
    progress.write_text("".join(json.dumps(s) + "\n" for s in saved), encoding="utf-8")

    build_questions.main(["--seed", "0", "--out", str(tmp_path)])
    out = read_jsonl(tmp_path / "questions.jsonl")
    assert out[0]["wording"] == out[1]["wording"] == "llm"
    assert out[0]["question"] == "Reworded: " + records[0]["question"]
    assert out[2]["wording"] == "template" and out[2]["question"] == records[2]["question"]
    meta = json.loads((tmp_path / "questions_meta.json").read_text(encoding="utf-8"))
    assert meta["counts"]["wording"] == {"llm": 2, "template": len(records) - 2}
    assert f"saved wordings: 2 reused, {len(records) - 2} left as template" in capsys.readouterr().out
    assert not (tmp_path / "questions_cost.json").exists()
