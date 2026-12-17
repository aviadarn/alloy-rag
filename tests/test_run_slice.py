import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import alloy_rag.agent
import alloy_rag.retrieval
import alloy_rag.run_slice
from alloy_rag.answer import Answer
from alloy_rag.chunking import chunk_paper, chunk_paper_fixed, corpus_hash, load_corpus
from alloy_rag.contextualize import body_sha
from alloy_rag.run_slice import cost_summary, format_summary, main, parse_args, run
from alloy_rag.splits import SILVER_NOTE

GOLD_A = """## Hardness of CoCrFeNiMo0.2 after annealing

CoCrFeNiMo0.2 was annealed at 700 °C for 72 h and then tested.

Table 1. Vickers hardness of the annealed alloy.

| Alloy | Hardness (HV) |
| --- | --- |
| CoCrFeNiMo0.2 | 350 |
"""
GOLD_B = """## Corrosion of Al0.5CoCrFeNi

Al0.5CoCrFeNi was cast and then cold rolled.

| State | Corrosion rate (mm per year) |
| --- | --- |
| rolled | 0.12 |
"""
# How many of the 4 chunks of the test papers have an index_text of more than 20 words, so ShortEncoder cuts them.
TRUNCATED_BY_SHORT_ENCODER = 3
# A gold value that appears in no paper, so any trace of it in a prompt can only come from the question record.
SECRET_GOLD = 987.654


def question(
    qid: str, paper_id: str, text: str, split: str = "dev", gold_value: float = 350.0, source: str = ""
) -> dict:
    """A question record. The source pointer is only read by the oracle row: "Table 1", or "" for no source."""
    source_type = "table" if source else ""
    record = {"qid": qid, "paper_id": paper_id, "question": text, "split": split, "gold_value": gold_value}
    return record | {"source": source, "source_type": source_type}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir(parents=True)
    (data / "papers" / "gold" / "gold_a.md").write_text(GOLD_A, encoding="utf-8")
    (data / "papers" / "gold" / "gold_b.md").write_text(GOLD_B, encoding="utf-8")
    records = [
        question(
            "q1",
            "gold_a",
            "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?",
            source="Table 1",
        ),
        question(
            "q2",
            "gold_b",
            "What is the corrosion rate of Al0.5CoCrFeNi after casting, then cold rolling?",
            gold_value=SECRET_GOLD,
        ),
        question("q3", "gold_b", "What is the hardness of Al0.5CoCrFeNi after casting?", split="test"),
    ]
    (data / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return data


def args_for(data_dir: Path, *extra: str) -> list[str]:
    return ["--data", str(data_dir), "--runs-dir", str(data_dir.parent / "runs"), "--k", "2", *extra]


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class FakeMessages:
    """Answers every question with the same value, and records every call."""

    def __init__(self):
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        answer = Answer(value=350.0, unit="HV", cited_chunk_ids=["gold_a::0001"], not_found=False)
        usage = SimpleNamespace(
            input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        return SimpleNamespace(model="claude-opus-5-5", stop_reason="end_turn", parsed_output=answer, usage=usage)


class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()


# --- retrieval only ---


def test_a_dry_run_writes_the_config_and_the_retrieved_ids_of_each_dev_question(data_dir):
    summary = run(parse_args(args_for(data_dir, "--run-id", "dry")))
    run_dir = data_dir.parent / "runs" / "dry"

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["args"]["split"] == "dev" and config["args"]["k"] == 2 and config["args"]["llm"] is False
    assert config["corpus"] == {
        "papers": 2,
        "chunks": 4,
        "oversize_chunks": 0,
        "sha256": corpus_hash(load_corpus(data_dir)),
    }
    assert config["model"] is None
    assert config["git_commit"]
    assert config["args"]["retriever"] == "bm25"  # the default
    assert len(config["code_sha256"]) == 16

    lines = read_lines(run_dir / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q1", "q2"]
    assert lines[0]["retrieved_chunk_ids"][0].startswith("gold_a::")
    assert lines[1]["retrieved_chunk_ids"][0].startswith("gold_b::")
    assert all(len(line["retrieved_chunk_ids"]) == len(line["retrieved_scores"]) == 2 for line in lines)
    assert "value" not in lines[0]
    assert all("retrieval_seconds" not in line for line in lines)  # timing lives in timing.jsonl, not here
    timing = read_lines(run_dir / "timing.jsonl")
    assert [row["qid"] for row in timing] == ["q1", "q2"]
    assert all(set(row) == {"qid", "seconds"} and row["seconds"] >= 0 for row in timing)

    assert json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))["est_usd"] == 0
    assert summary["questions"] == 2
    assert summary["gold_paper_in_top_k"] == 1.0


def test_two_identical_runs_write_byte_identical_answers(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "one")))
    run(parse_args(args_for(data_dir, "--run-id", "two")))
    runs = data_dir.parent / "runs"
    assert (runs / "one" / "answers.jsonl").read_bytes() == (runs / "two" / "answers.jsonl").read_bytes()


def test_the_summary_reads_seconds_per_query_from_timing_jsonl(data_dir, capsys):
    run_dir = data_dir.parent / "runs" / "timed"
    run(parse_args(args_for(data_dir, "--run-id", "timed", "--limit", "1")))
    run(parse_args(args_for(data_dir, "--run-id", "timed")))  # a resume adds q2 to timing.jsonl
    assert [row["qid"] for row in read_lines(run_dir / "timing.jsonl")] == ["q1", "q2"]

    (run_dir / "timing.jsonl").write_text(
        '{"qid": "q1", "seconds": 1.0}\n{"qid": "q2", "seconds": 3.0}\n', encoding="utf-8"
    )
    summary = run(parse_args(args_for(data_dir, "--run-id", "timed")))  # nothing left to answer
    assert summary["seconds_per_query"] == 2.0
    main(args_for(data_dir, "--run-id", "timed"))
    assert "2.000 s per query" in capsys.readouterr().out


def test_main_prints_a_short_summary(data_dir, capsys):
    main(args_for(data_dir, "--run-id", "printed"))
    out = capsys.readouterr().out
    assert "2 dev questions" in out
    assert "mean chunks from the gold paper in the top 2" in out
    assert "cost: $0.0000" in out
    assert "retriever bm25, chunking section: built in" in out and "s per query" in out


# --- resume ---


def test_a_rerun_with_the_same_run_id_skips_finished_questions(data_dir):
    first = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "resume", "--llm", "--limit", "1")), client=first)
    assert len(first.messages.calls) == 1

    second = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "resume", "--llm")), client=second)
    assert len(second.messages.calls) == 1  # only q2 was left

    lines = read_lines(data_dir.parent / "runs" / "resume" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q1", "q2"]


def test_a_rerun_with_other_settings_is_refused(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "fixed")))
    with pytest.raises(SystemExit, match="k"):
        run(parse_args(args_for(data_dir, "--run-id", "fixed") + ["--k", "3"]))


def test_the_settings_guard_stops_a_rerun_before_the_retriever_is_built(data_dir, monkeypatch):
    # Building a dense retriever can embed the whole corpus for minutes, so a refused rerun must stop before that.
    run(parse_args(args_for(data_dir, "--run-id", "early")))

    def must_not_be_called(*args, **options):
        raise AssertionError("make_retriever was called before the settings guard")

    monkeypatch.setattr(alloy_rag.run_slice, "make_retriever", must_not_be_called)
    with pytest.raises(SystemExit, match="k"):
        run(parse_args(args_for(data_dir, "--run-id", "early") + ["--k", "3"]))


def test_a_rerun_over_changed_data_is_refused(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "same-args")))
    config = json.loads((data_dir.parent / "runs" / "same-args" / "config.json").read_text(encoding="utf-8"))
    assert len(config["data_sha256"]) == 16

    # The same qids with a reworded question: resuming would keep answers to the old wording.
    questions = data_dir / "questions.jsonl"
    questions.write_text(questions.read_text(encoding="utf-8").replace("Vickers hardness", "hardness"), "utf-8")
    with pytest.raises(SystemExit, match="data"):
        run(parse_args(args_for(data_dir, "--run-id", "same-args")))


def test_a_rerun_with_another_retriever_is_refused(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "switch")))
    with pytest.raises(SystemExit, match="retriever"):
        run(parse_args(args_for(data_dir, "--run-id", "switch", "--retriever", "none")))


@pytest.mark.parametrize(
    "setting, first, second",
    [
        ("chunking", ["--chunking", "section"], ["--chunking", "fixed"]),
        (
            "dense_weight",
            ["--retriever", "hybrid", "--dense-weight", "1"],
            ["--retriever", "hybrid", "--dense-weight", "2"],
        ),
        ("retriever", ["--retriever", "bm25"], ["--retriever", "oracle"]),
        ("retriever", ["--retriever", "oracle"], ["--retriever", "whole_paper"]),
    ],
)
def test_a_rerun_with_another_chunking_dense_weight_or_retriever_is_refused(
    data_dir, fake_encoder, setting, first, second
):
    run(parse_args(args_for(data_dir, "--run-id", "guarded", *first)))
    with pytest.raises(SystemExit, match=setting):
        run(parse_args(args_for(data_dir, "--run-id", "guarded", *second)))


def test_the_oracle_code_is_one_of_the_modules_that_change_answers():
    assert "gold_chunks.py" in alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS


def test_a_rerun_after_a_code_change_is_refused(data_dir, monkeypatch):
    run(parse_args(args_for(data_dir, "--run-id", "edited")))
    # Any edit under src/alloy_rag changes the fingerprint. A fixed fake value stands in for one.
    monkeypatch.setattr(alloy_rag.run_slice, "_code_fingerprint", lambda: "0123456789abcdef")
    with pytest.raises(SystemExit, match="code"):
        run(parse_args(args_for(data_dir, "--run-id", "edited")))


@pytest.fixture
def package_copy(tmp_path) -> Path:
    """A copy of src/alloy_rag, so a test can edit modules without touching the real ones."""
    copy = tmp_path / "alloy_rag_copy"
    shutil.copytree(Path(alloy_rag.run_slice.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    return copy


@pytest.mark.parametrize("module", alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS)
def test_editing_a_module_that_changes_the_answers_changes_the_code_fingerprint(package_copy, module):
    before = alloy_rag.run_slice._code_fingerprint(package_copy)
    with (package_copy / module).open("a", encoding="utf-8") as f:
        f.write("\n# an edit\n")
    assert alloy_rag.run_slice._code_fingerprint(package_copy) != before


@pytest.mark.parametrize("module", ["scoring.py", "score.py", "units.py", "wording.py"])
def test_editing_a_scoring_module_keeps_the_code_fingerprint(package_copy, module):
    before = alloy_rag.run_slice._code_fingerprint(package_copy)
    with (package_copy / module).open("a", encoding="utf-8") as f:
        f.write("\n# an edit\n")
    assert alloy_rag.run_slice._code_fingerprint(package_copy) == before


def test_every_listed_module_exists():
    package = Path(alloy_rag.run_slice.__file__).parent
    assert all((package / name).is_file() for name in alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS)


def test_a_resume_keeps_the_config_of_the_run_it_continues(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "kept", "--limit", "1")))
    config_path = data_dir.parent / "runs" / "kept" / "config.json"
    before = config_path.read_bytes()

    run(parse_args(args_for(data_dir, "--run-id", "kept")))  # resumes and adds q2; --limit is not guarded

    assert config_path.read_bytes() == before
    assert [line["qid"] for line in read_lines(config_path.parent / "answers.jsonl")] == ["q1", "q2"]


def test_a_run_made_before_the_retriever_and_code_fields_is_refused_cleanly(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "old")))
    config_path = data_dir.parent / "runs" / "old" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["args"]["retriever"], config["code_sha256"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SystemExit, match="retriever, code"):  # a clear refusal, not a KeyError
        run(parse_args(args_for(data_dir, "--run-id", "old")))


# --- choosing the retriever ---


class OnesEncoder:
    """A stand-in for the embedding model: every text gets the same vector, and one token per word."""

    max_seq_length = 512

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4), dtype=np.float32)

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


@pytest.fixture
def fake_encoder(monkeypatch):
    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", lambda model_name, device: OnesEncoder())


class ShortEncoder(OnesEncoder):
    """Like OnesEncoder, but it reads only 20 tokens, so the longer chunks of the test papers are cut short."""

    max_seq_length = 20


@pytest.mark.parametrize("retriever", ["dense", "hybrid", "hybrid_rerank"])
def test_config_records_the_share_of_chunks_the_embedding_model_cut_short(data_dir, monkeypatch, retriever):
    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", lambda model_name, device: ShortEncoder())
    monkeypatch.setattr(
        alloy_rag.retrieval, "_load_cross_encoder", lambda model_name, device: lambda pairs: [0] * len(pairs)
    )
    run(parse_args(args_for(data_dir, "--run-id", "cut", "--retriever", retriever, "--device", "cpu")))

    config = json.loads((data_dir.parent / "runs" / "cut" / "config.json").read_text(encoding="utf-8"))
    assert config["embedding_truncated"] == {
        "chunks": TRUNCATED_BY_SHORT_ENCODER,
        "share": TRUNCATED_BY_SHORT_ENCODER / 4,
    }
    assert config["device"] == "cpu"


def test_config_has_no_truncation_for_retrievers_without_an_embedding_model(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "plain", "--device", "cuda:0")))  # bm25
    config = json.loads((data_dir.parent / "runs" / "plain" / "config.json").read_text(encoding="utf-8"))
    assert config["embedding_truncated"] is None
    assert config["device"] == "cuda:0"


def test_a_rerun_on_another_device_is_refused(data_dir, fake_encoder):
    base = args_for(data_dir, "--run-id", "device", "--retriever", "dense")
    run(parse_args(base + ["--device", "cpu"]))
    with pytest.raises(SystemExit, match="device"):
        run(parse_args(base + ["--device", "mps"]))


def test_a_closed_book_dry_run_retrieves_nothing(data_dir):
    summary = run(parse_args(args_for(data_dir, "--run-id", "closed", "--retriever", "none")))
    run_dir = data_dir.parent / "runs" / "closed"

    lines = read_lines(run_dir / "answers.jsonl")
    assert [line["retrieved_chunk_ids"] for line in lines] == [[], []]
    assert [line["gold_paper_chunks"] for line in lines] == [0, 0]
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["args"]["retriever"] == "none"
    assert summary["gold_paper_in_top_k"] == 0.0


def test_a_closed_book_llm_run_gives_the_answer_step_no_chunks(data_dir, monkeypatch):
    seen = []

    def spy(client, question, chunks, effort, cache_excerpts):
        seen.append(chunks)
        return {"value": None}

    monkeypatch.setattr(alloy_rag.run_slice, "answer_question", spy)
    run(parse_args(args_for(data_dir, "--run-id", "closed-llm", "--retriever", "none", "--llm")), client=FakeClient())
    assert seen == [[], []]


def test_a_dense_run_caches_the_chunk_vectors_in_the_cache_dir(data_dir, fake_encoder):
    cache_dir = data_dir.parent / "embeddings"
    args = args_for(data_dir, "--run-id", "dense", "--retriever", "dense", "--cache-dir", str(cache_dir))
    summary = run(parse_args(args))

    assert len(list(cache_dir.glob("*.npy"))) == 1
    assert summary["questions"] == 2
    lines = read_lines(data_dir.parent / "runs" / "dense" / "answers.jsonl")
    assert all(len(line["retrieved_chunk_ids"]) == 2 for line in lines)


def test_the_default_cache_dir_is_inside_the_data_folder(data_dir, fake_encoder):
    run(parse_args(args_for(data_dir, "--run-id", "dense-default", "--retriever", "dense")))
    assert len(list((data_dir / "cache" / "embeddings").glob("*.npy"))) == 1


# --- the comparison rows: fixed chunks, weighted hybrid, oracle and whole paper ---


def test_a_fixed_chunking_run_retrieves_fixed_windows(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "windows", "--chunking", "fixed")))
    run_dir = data_dir.parent / "runs" / "windows"

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["args"]["chunking"] == "fixed"
    # Each test paper is shorter than one window, so it is one fixed window, against two section chunks.
    assert config["corpus"]["chunks"] == 2
    assert len(chunk_paper_fixed("gold_a", GOLD_A)) == 1 and len(chunk_paper("gold_a", GOLD_A)) == 2
    lines = read_lines(run_dir / "answers.jsonl")
    assert lines[0]["retrieved_chunk_ids"][0] == "gold_a::0000"
    assert {cid for line in lines for cid in line["retrieved_chunk_ids"]} <= {"gold_a::0000", "gold_b::0000"}


def test_section_chunking_and_a_dense_weight_of_1_are_the_defaults(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "defaults")))
    config = json.loads((data_dir.parent / "runs" / "defaults" / "config.json").read_text(encoding="utf-8"))
    assert (config["args"]["chunking"], config["args"]["dense_weight"]) == ("section", 1.0)


def test_the_dense_weight_is_passed_to_make_retriever(data_dir, monkeypatch):
    seen = {}
    real = alloy_rag.run_slice.make_retriever

    def spy(name, chunks, **options):
        seen.update(options)
        return real("bm25", chunks, cache_dir=None)

    monkeypatch.setattr(alloy_rag.run_slice, "make_retriever", spy)
    run(parse_args(args_for(data_dir, "--run-id", "spied", "--retriever", "hybrid", "--dense-weight", "3")))
    assert seen["dense_weight"] == 3.0


def test_the_oracle_gives_each_question_exactly_its_gold_chunk(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "oracle", "--retriever", "oracle")))
    lines = read_lines(data_dir.parent / "runs" / "oracle" / "answers.jsonl")
    # q1's source is "Table 1", which locates the table chunk of gold_a. q2 has no source, so it is skipped.
    assert [(line["qid"], line["retrieved_chunk_ids"]) for line in lines] == [("q1", ["gold_a::0001"])]


def test_the_oracle_skips_a_question_with_no_gold_chunk_and_never_calls_the_model(data_dir, capsys):
    client = FakeClient()
    summary = run(parse_args(args_for(data_dir, "--run-id", "oracle-llm", "--retriever", "oracle", "--llm")), client)

    assert len(client.messages.calls) == 1  # q1 only: q2 has no located gold chunk
    assert "gold_a::0001" in client.messages.calls[0]["messages"][0]["content"]
    assert [line["qid"] for line in read_lines(data_dir.parent / "runs" / "oracle-llm" / "answers.jsonl")] == ["q1"]
    assert summary["skipped"] == 1 and summary["questions"] == 1

    main(args_for(data_dir, "--run-id", "oracle-llm", "--retriever", "oracle", "--llm"))  # a resume: nothing to do
    assert "skipped, with no located gold chunk: 1" in capsys.readouterr().out


def test_other_rows_skip_nothing(data_dir):
    assert run(parse_args(args_for(data_dir, "--run-id", "no-skip", "--retriever", "none")))["skipped"] == 0
    run_dir = data_dir.parent / "runs" / "no-skip"
    assert not (run_dir / "skipped.jsonl").exists()
    assert "oracle_skipped" not in json.loads((run_dir / "config.json").read_text(encoding="utf-8"))


def test_the_oracle_lists_its_skipped_questions_and_counts_them_in_the_config(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "oracle-list", "--retriever", "oracle")))
    run_dir = data_dir.parent / "runs" / "oracle-list"
    assert read_lines(run_dir / "skipped.jsonl") == [{"qid": "q2", "reason": "no located gold chunk"}]
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["oracle_skipped"] == 1

    # A resume tries q2 again, skips it again, and does not list it twice.
    summary = run(parse_args(args_for(data_dir, "--run-id", "oracle-list", "--retriever", "oracle")))
    assert [line["qid"] for line in read_lines(run_dir / "skipped.jsonl")] == ["q2"]
    assert summary["skipped"] == 1


# --- flag combinations that would measure nothing or mislead ---


@pytest.mark.parametrize(
    "retriever, reason",
    [
        ("oracle", "fixed windows locate almost no table chunks"),
        ("whole_paper", "the windows hold the same text, with their overlaps repeated"),
    ],
)
def test_a_reference_row_with_fixed_chunks_is_refused(data_dir, capsys, retriever, reason):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", retriever, "--chunking", "fixed"))
    assert f"--retriever {retriever} needs --chunking section: {reason}" in capsys.readouterr().err


@pytest.mark.parametrize("retriever", ["bm25", "dense", "none", "oracle", "whole_paper"])
def test_a_dense_weight_without_a_hybrid_retriever_is_refused(data_dir, capsys, retriever):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", retriever, "--dense-weight", "2"))
    assert "--dense-weight goes with --retriever hybrid or hybrid_rerank" in capsys.readouterr().err


@pytest.mark.parametrize("retriever", ["hybrid", "hybrid_rerank"])
def test_a_dense_weight_with_a_hybrid_retriever_is_accepted(data_dir, retriever):
    assert parse_args(args_for(data_dir, "--retriever", retriever, "--dense-weight", "2")).dense_weight == 2.0


def family_paper(data_dir: Path) -> None:
    """Two papers that a question about Al0.3CoCrFeNi can only tell apart by the name with an x."""
    table = "## Results\n\nThe Vickers hardness after casting was 200 HV.\n"
    for name, alloy in (("gold_a", "CoCrFeMnNi"), ("gold_b", "AlxCoCrFeNi")):
        (data_dir / "papers" / "gold" / f"{name}.md").write_text(f"# Hardness of {alloy} alloys\n\n{table}", "utf-8")
    question = json.loads((data_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    question |= {"question": "What is the Vickers hardness of Al0.3CoCrFeNi after casting?", "paper_id": "gold_b"}
    (data_dir / "questions.jsonl").write_text(json.dumps(question) + "\n", encoding="utf-8")


def test_family_names_is_off_by_default_and_changes_the_search_when_on(data_dir, fake_encoder):
    family_paper(data_dir)
    first = {}
    for name, flags in (("off", []), ("on", ["--family-names"])):
        run(parse_args(args_for(data_dir, "--run-id", name, "--retriever", "bm25", *flags)))
        run_dir = data_dir.parent / "runs" / name
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        assert config["args"]["family_names"] is (name == "on")
        first[name] = read_lines(run_dir / "answers.jsonl")[0]["retrieved_scores"]
    assert first["on"][0] > first["off"][0]  # the family token is rare, so the right paper scores higher


def test_a_rerun_with_family_names_switched_is_refused(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "family")))
    with pytest.raises(SystemExit, match="family_names"):
        run(parse_args(args_for(data_dir, "--run-id", "family", "--family-names")))
    assert "family_names.py" in alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS


@pytest.mark.parametrize("retriever", ["dense", "none", "oracle", "whole_paper", "agent", "v2"])
def test_family_names_without_a_bm25_list_is_refused(data_dir, capsys, retriever):
    flags = ["--llm"] if retriever == "agent" else ["--v2", "context_in=none"] if retriever == "v2" else []
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", retriever, "--family-names", *flags))
    assert "--family-names goes with" in capsys.readouterr().err


def test_a_dense_weight_of_1_is_accepted_with_any_retriever(data_dir):
    assert parse_args(args_for(data_dir, "--retriever", "bm25", "--dense-weight", "1")).dense_weight == 1.0


class UnsureClient:
    """Says "not found" to a prompt with fewer than `enough` excerpts, and gives 350 HV otherwise."""

    def __init__(self, enough: int):
        self.enough, self.excerpts = enough, []
        self.messages = SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        n = kwargs["messages"][0]["content"].count("<excerpt id=")
        self.excerpts.append(n)
        found = n >= self.enough
        answer = Answer(value=350.0 if found else None, unit="HV", cited_chunk_ids=[], not_found=not found)
        usage = SimpleNamespace(
            input_tokens=100 * n, output_tokens=7, cache_creation_input_tokens=None, cache_read_input_tokens=None
        )
        return SimpleNamespace(model="m", stop_reason="end_turn", parsed_output=answer, usage=usage)


def retry_run(data_dir: Path, client, *extra: str) -> list[dict]:
    flags = ["--k", "1", "--retry-k", "3", "--llm", "--run-id", "retry", *extra]
    run(parse_args(args_for(data_dir) + flags), client)
    return read_lines(data_dir.parent / "runs" / "retry" / "answers.jsonl")


def test_a_question_is_asked_again_with_more_chunks_only_after_not_found(data_dir):
    client = UnsureClient(enough=2)
    lines = retry_run(data_dir, client)
    assert client.excerpts == [1, 3, 1, 3]
    assert [(line["tries"], line["value"], len(line["retrieved_chunk_ids"])) for line in lines] == [(2, 350.0, 3)] * 2
    assert all(line["input_tokens"] == 400 and line["output_tokens"] == 14 for line in lines)  # both calls are paid
    cost = json.loads((data_dir.parent / "runs" / "retry" / "cost.json").read_text(encoding="utf-8"))
    assert cost["input_tokens"] == 800
    assert len(read_lines(data_dir.parent / "runs" / "retry" / "timing.jsonl")) == 2


def test_a_value_is_not_asked_again(data_dir):
    client = UnsureClient(enough=1)
    lines = retry_run(data_dir, client)
    assert client.excerpts == [1, 1] and [line["tries"] for line in lines] == [1, 1]


def test_the_second_not_found_stands_and_the_summary_counts_it(data_dir, capsys):
    args = parse_args(args_for(data_dir) + ["--k", "1", "--retry-k", "3", "--llm", "--run-id", "unsure"])
    summary = run(args, UnsureClient(enough=9))
    assert summary["asked_again"] == 2
    assert "asked again with 3 chunks after not found: 2" in format_summary(summary, args)
    lines = read_lines(data_dir.parent / "runs" / "unsure" / "answers.jsonl")
    assert all(line["not_found"] is True and line["tries"] == 2 for line in lines)


def test_a_failed_answer_is_not_a_not_found(data_dir):
    class Broken(UnsureClient):
        def parse(self, **kwargs):
            response = super().parse(**kwargs)
            response.parsed_output = None  # the reply held no answer
            return response

    client = Broken(enough=1)
    lines = retry_run(data_dir, client)
    assert set(client.excerpts) == {1} and all(line["error"] and line["tries"] == 1 for line in lines)


def test_a_failed_second_call_is_an_error_and_both_calls_are_paid(data_dir):
    class BreaksLater(UnsureClient):
        def parse(self, **kwargs):
            response = super().parse(**kwargs)
            if self.excerpts[-1] == 3:
                response.parsed_output = None
            return response

    client = BreaksLater(enough=9)
    line = retry_run(data_dir, client)[0]
    assert line["tries"] == 2 and line["error"] and line["not_found"] is None and line["value"] is None
    assert line["input_tokens"] == 100 + 2 * 300  # answer_question itself tries a broken reply twice
    calls = len(client.excerpts)
    retry_run(data_dir, client)  # a resume keeps the failed line, as without --retry-k
    assert len(client.excerpts) == calls


def test_without_retry_k_a_line_has_no_tries(data_dir):
    run(parse_args(args_for(data_dir, "--llm", "--run-id", "once")), UnsureClient(enough=9))
    lines = read_lines(data_dir.parent / "runs" / "once" / "answers.jsonl")
    assert all("tries" not in line and line["not_found"] for line in lines)
    with pytest.raises(SystemExit, match="retry_k"):
        run(parse_args(args_for(data_dir, "--llm", "--run-id", "once", "--retry-k", "3")), UnsureClient(enough=9))


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--retry-k", "20"], "needs --llm"),
        (["--retry-k", "2", "--llm"], "more than --k"),
        (["--retry-k", "20", "--llm", "--k", "0"], "more than --k"),
        (["--retry-k", "20", "--llm", "--retriever", "agent"], "goes with --retriever"),
        (["--retry-k", "20", "--llm", "--retriever", "whole_paper"], "goes with --retriever"),
        (["--retry-k", "20", "--llm", "--retriever", "oracle"], "goes with --retriever"),
        (["--retry-k", "20", "--llm", "--retriever", "none"], "goes with --retriever"),
        (["--retry-k", "20", "--llm", "--retriever", "v2", "--v2", "context_in=none"], "goes with --retriever"),
    ],
)
def test_retry_k_is_refused_where_it_means_nothing(data_dir, capsys, flags, message):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir) + flags)
    assert message in capsys.readouterr().err


def interleaved_questions(data_dir: Path) -> None:
    """Three dev questions whose papers alternate: b, a, b."""
    records = [
        question("q1", "gold_b", "What is the corrosion rate of Al0.5CoCrFeNi after casting, then cold rolling?"),
        question("q2", "gold_a", "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C?"),
        question("q3", "gold_b", "What is the hardness of Al0.5CoCrFeNi after casting, then cold rolling?"),
    ]
    (data_dir / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_the_whole_paper_row_gives_every_chunk_of_the_gold_paper_in_order(data_dir):
    interleaved_questions(data_dir)
    run(parse_args(args_for(data_dir, "--run-id", "whole", "--retriever", "whole_paper")))
    lines = read_lines(data_dir.parent / "runs" / "whole" / "answers.jsonl")
    retrieved = {line["qid"]: line["retrieved_chunk_ids"] for line in lines}
    assert retrieved == {
        "q1": ["gold_b::0000", "gold_b::0001"],
        "q2": ["gold_a::0000", "gold_a::0001"],
        "q3": ["gold_b::0000", "gold_b::0001"],
    }


def test_the_whole_paper_row_answers_the_questions_of_one_paper_in_a_row_from_a_cached_paper(data_dir):
    interleaved_questions(data_dir)
    client = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "whole-llm", "--retriever", "whole_paper", "--llm")), client)

    # Sorted by paper, so the paper stays in the cache: gold_a's q2 first, then gold_b's q1 and q3.
    lines = read_lines(data_dir.parent / "runs" / "whole-llm" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q2", "q1", "q3"]
    blocks = [call["messages"][0]["content"] for call in client.messages.calls]
    assert all(block[0]["cache_control"] == {"type": "ephemeral"} for block in blocks)
    assert blocks[1][0] == blocks[2][0]  # q1 and q3 send the same cached paper
    assert "Question: What is the corrosion rate" in blocks[1][1]["text"]


def test_only_the_whole_paper_row_uses_the_cache(data_dir):
    client = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "plain-llm", "--retriever", "bm25", "--llm")), client)
    assert all(isinstance(call["messages"][0]["content"], str) for call in client.messages.calls)


# --- contextual retrieval: --contexts ---

ALL_CHUNK_IDS = ["gold_a::0000", "gold_a::0001", "gold_b::0000", "gold_b::0001"]


def write_contexts(
    data_dir: Path, contexts: dict[str, str], name: str = "contexts.jsonl", with_body_sha: bool = True
) -> Path:
    """A contexts file as contextualize.py writes it: one JSON line per chunk, with the hash of the chunk's body."""
    path = data_dir.parent / name
    body_of = {chunk.chunk_id: chunk.body for chunk in load_corpus(data_dir)}
    rows = [{"chunk_id": chunk_id, "context": context} for chunk_id, context in contexts.items()]
    if with_body_sha:
        rows = [row | {"body_sha": body_sha(body_of[row["chunk_id"]])} for row in rows]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def full_contexts(data_dir: Path, word: str = "ZEBRA") -> Path:
    """A context for every chunk of the test papers. Each one holds `word`, so a test can find it in a prompt."""
    return write_contexts(data_dir, {chunk_id: f"{word} context of {chunk_id}." for chunk_id in ALL_CHUNK_IDS})


def test_contexts_reach_the_answer_model_through_the_chunks(data_dir):
    contexts = full_contexts(data_dir)
    client = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "ctx", "--llm", "--contexts", str(contexts))), client)
    prompt = client.messages.calls[0]["messages"][0]["content"]
    assert "ZEBRA context of gold_a::0001." in prompt


def test_contexts_are_in_the_chunks_before_the_retriever_is_built(data_dir, monkeypatch):
    seen = []
    real = alloy_rag.run_slice.make_retriever

    def spy(name, chunks, **options):
        seen.extend(chunks)
        return real(name, chunks, **options)

    monkeypatch.setattr(alloy_rag.run_slice, "make_retriever", spy)
    run(parse_args(args_for(data_dir, "--run-id", "ctx-built", "--contexts", str(full_contexts(data_dir)))))
    assert [chunk.context for chunk in seen] == [f"ZEBRA context of {chunk_id}." for chunk_id in ALL_CHUNK_IDS]


def test_config_records_the_contexts_file_its_hash_and_how_many_chunks_have_one(data_dir, capsys):
    contexts = full_contexts(data_dir)
    run(parse_args(args_for(data_dir, "--run-id", "ctx-config", "--contexts", str(contexts))))
    config = json.loads((data_dir.parent / "runs" / "ctx-config" / "config.json").read_text(encoding="utf-8"))
    assert config["contexts"]["path"] == str(contexts)
    assert config["contexts"]["n_with_context"] == 4
    assert len(config["contexts"]["sha256"]) == 16
    assert "contexts: 4 of 4 chunks have one" in capsys.readouterr().out


def test_a_run_without_contexts_records_none(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "no-ctx")))
    config = json.loads((data_dir.parent / "runs" / "no-ctx" / "config.json").read_text(encoding="utf-8"))
    assert config["contexts"] is None


def test_contexts_with_fixed_chunking_are_refused(data_dir, capsys):
    # The contexts are keyed by section chunk id, and fixed windows reuse that id format.
    contexts = full_contexts(data_dir)
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--contexts", str(contexts), "--chunking", "fixed"))
    assert "--contexts needs --chunking section" in capsys.readouterr().err


def test_a_contexts_file_that_covers_under_99_percent_of_the_chunks_stops_the_run(data_dir):
    # 3 of 4 chunks have a context, and an empty context counts as none.
    partial = write_contexts(data_dir, {"gold_a::0000": "A.", "gold_a::0001": "B.", "gold_b::0000": "C."})
    with pytest.raises(SystemExit, match="3 of 4 chunks"):
        run(parse_args(args_for(data_dir, "--run-id", "partial", "--contexts", str(partial))))
    empty = write_contexts(data_dir, dict.fromkeys(ALL_CHUNK_IDS, "A.") | {"gold_b::0001": ""}, "empty.jsonl")
    with pytest.raises(SystemExit, match="3 of 4 chunks"):
        run(parse_args(args_for(data_dir, "--run-id", "partial", "--contexts", str(empty))))
    assert not (data_dir.parent / "runs" / "partial").exists()


def test_a_contexts_file_written_for_other_chunk_text_is_refused_by_the_coverage_stop(data_dir):
    contexts = full_contexts(data_dir)
    # The paper is edited after the contexts were written. gold_a::0000 keeps its id, but its body changed.
    paper = data_dir / "papers" / "gold" / "gold_a.md"
    paper.write_text(GOLD_A.replace("and then tested", "and then measured"), encoding="utf-8")
    with pytest.raises(SystemExit, match="3 of 4 chunks"):
        run(parse_args(args_for(data_dir, "--run-id", "stale", "--contexts", str(contexts))))


def test_rows_without_a_body_hash_count_as_no_context(data_dir):
    old = write_contexts(data_dir, dict.fromkeys(ALL_CHUNK_IDS, "A."), with_body_sha=False)
    with pytest.raises(SystemExit, match="0 of 4 chunks"):
        run(parse_args(args_for(data_dir, "--run-id", "old-rows", "--contexts", str(old))))


def test_a_missing_contexts_file_stops_the_run(data_dir):
    with pytest.raises(SystemExit, match="no contexts file"):
        run(parse_args(args_for(data_dir, "--run-id", "gone", "--contexts", str(data_dir / "missing.jsonl"))))


def test_a_rerun_with_another_contexts_file_is_refused(data_dir):
    contexts = full_contexts(data_dir)
    run(parse_args(args_for(data_dir, "--run-id", "ctx-guard", "--contexts", str(contexts))))
    full_contexts(data_dir, word="OTHER")  # the same path, with other contexts in it
    with pytest.raises(SystemExit, match="exists with other contexts;"):
        run(parse_args(args_for(data_dir, "--run-id", "ctx-guard", "--contexts", str(contexts))))


def test_adding_or_dropping_contexts_on_a_rerun_is_refused(data_dir):
    contexts = full_contexts(data_dir)
    run(parse_args(args_for(data_dir, "--run-id", "plain-first")))
    with pytest.raises(SystemExit, match="exists with other contexts;"):
        run(parse_args(args_for(data_dir, "--run-id", "plain-first", "--contexts", str(contexts))))
    run(parse_args(args_for(data_dir, "--run-id", "ctx-first", "--contexts", str(contexts))))
    with pytest.raises(SystemExit, match="exists with other contexts;"):
        run(parse_args(args_for(data_dir, "--run-id", "ctx-first")))


def test_the_context_code_is_one_of_the_modules_that_change_answers():
    assert "contextualize.py" in alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS


def test_contextual_embeddings_get_their_own_cache_file(data_dir, fake_encoder):
    cache_dir = data_dir.parent / "embeddings"
    base = args_for(data_dir, "--retriever", "dense", "--cache-dir", str(cache_dir))
    run(parse_args(base + ["--run-id", "dense-plain"]))
    assert len(list(cache_dir.glob("*.npy"))) == 1
    run(parse_args(base + ["--run-id", "dense-ctx", "--contexts", str(full_contexts(data_dir))]))
    # The cache key hashes each chunk's index_text, which holds the context, so the plain vectors are not reused.
    assert len(list(cache_dir.glob("*.npy"))) == 2


# --- with the answer model ---


def test_an_llm_run_adds_the_answer_and_prices_the_tokens(data_dir):
    summary = run(parse_args(args_for(data_dir, "--run-id", "llm", "--llm", "--effort", "medium")), client=FakeClient())
    run_dir = data_dir.parent / "runs" / "llm"

    line = read_lines(run_dir / "answers.jsonl")[0]
    assert (line["value"], line["unit"], line["stop_reason"], line["error"]) == (350.0, "HV", "end_turn", None)
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["model"] == "claude-opus-5-5"

    cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
    assert (cost["input_tokens"], cost["output_tokens"]) == (2000, 200)
    # 2000 input tokens at $4 per million plus 200 output tokens at $20 per million.
    assert cost["est_usd"] == pytest.approx(0.008 + 0.004)
    assert summary["refusals"] == 0 and summary["errors"] == 0


def test_the_cost_prices_cache_writes_at_5_and_cache_reads_at_20_cents_per_million_tokens():
    lines = [
        {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_creation_input_tokens": 50_000,
            "cache_read_input_tokens": 0,
        },
        {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 50_000,
        },
        {"input_tokens": 500, "output_tokens": 50},  # a line from before cache tokens were recorded
        {"qid": "q9"},  # a retrieval-only line has no tokens at all
    ]
    cost = cost_summary(lines)
    assert cost["input_tokens"] == 2500 and cost["output_tokens"] == 250
    assert cost["cache_creation_input_tokens"] == 50_000 and cost["cache_read_input_tokens"] == 50_000
    # Input 2500 * $4 + output 250 * $20 + cache write 50,000 * $5 + cache read 50,000 * $0.20, per million tokens.
    assert cost["est_usd"] == pytest.approx(0.010 + 0.005 + 0.250 + 0.010)


def test_the_gold_value_never_reaches_the_prompt_on_the_run_path(data_dir):
    client = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "leak", "--llm")), client=client)

    prompts = {call["messages"][0]["content"] for call in client.messages.calls}
    assert len(prompts) == 2
    q2_prompt = next(p for p in prompts if "corrosion rate" in p)
    assert "gold_b::0000" in q2_prompt
    assert str(SECRET_GOLD) not in q2_prompt and "987.65" not in q2_prompt and "987" not in q2_prompt


# --- the agent row (exploratory) ---


class AgentMessages:
    """Plays the agent: one search with the question's own words, then 350 HV citing gold_a::0001."""

    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            input_tokens=1000, output_tokens=100, cache_creation_input_tokens=500, cache_read_input_tokens=200
        )
        if len(kwargs["messages"]) == 1:
            query = kwargs["messages"][0]["content"]
            call = SimpleNamespace(type="tool_use", id="t1", name="search", input={"query": query})
        else:
            answer = {"value": 350.0, "unit": "HV", "cited_chunk_ids": ["gold_a::0001"], "not_found": False}
            call = SimpleNamespace(type="tool_use", id="t2", name="submit_answer", input=answer)
        return SimpleNamespace(model="claude-opus-5-5", stop_reason="tool_use", content=[call], usage=usage)


class AgentClient:
    def __init__(self):
        self.messages = AgentMessages()


def test_the_agent_row_without_llm_is_refused(data_dir, capsys):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", "agent"))
    assert "--retriever agent needs --llm" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra, reason",
    [
        (["--chunking", "fixed"], "--retriever agent needs --chunking section"),
        (["--contexts", "contexts.jsonl"], "--retriever agent does not take --contexts"),
    ],
)
def test_the_agent_row_with_fixed_chunks_or_contexts_is_refused(data_dir, capsys, extra, reason):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", "agent", "--llm", *extra))
    assert reason in capsys.readouterr().err


def test_an_agent_run_writes_the_agent_fields_and_records_its_settings(data_dir, fake_encoder):
    client = AgentClient()
    summary = run(parse_args(args_for(data_dir, "--run-id", "agent", "--retriever", "agent", "--llm")), client)
    run_dir = data_dir.parent / "runs" / "agent"

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["agent"] == {"max_searches": 5, "search_k": 5, "max_turns": 8}
    assert config["args"]["retriever"] == "agent" and config["model"] == "claude-opus-5-5"

    q1, q2 = read_lines(run_dir / "answers.jsonl")
    assert q1["qid"] == "q1" and q1["paper_id"] == "gold_a"
    # The search asked for 5 chunks, and the test corpus has 4, so the union holds all of them.
    assert sorted(q1["retrieved_chunk_ids"]) == ALL_CHUNK_IDS
    assert q1["search_queries"] == ["What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?"]
    assert (q1["n_searches"], q1["n_turns"]) == (1, 2)
    assert (q1["value"], q1["unit"], q1["cited_chunk_ids"], q1["error"]) == (350.0, "HV", ["gold_a::0001"], None)
    assert "retrieved_scores" not in q1  # the scores of different searches cannot be compared
    # gold_paper_chunks counts the first k (2) of the union, the same chunks the scorer's hit@k reads.
    top_2 = q1["retrieved_chunk_ids"][:2]
    assert q1["gold_paper_chunks"] == sum(chunk_id.startswith("gold_a::") for chunk_id in top_2)
    assert q2["qid"] == "q2" and q2["n_searches"] == 1

    cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
    # 2 questions, 2 turns each.
    assert (cost["input_tokens"], cost["output_tokens"]) == (4000, 400)
    assert (cost["cache_creation_input_tokens"], cost["cache_read_input_tokens"]) == (2000, 800)
    assert len(client.messages.calls) == 4
    assert [row["qid"] for row in read_lines(run_dir / "timing.jsonl")] == ["q1", "q2"]
    assert summary["mean_searches"] == 1.0


def test_the_agent_searches_with_the_plain_hybrid_retriever(data_dir, monkeypatch):
    seen = []
    real = alloy_rag.run_slice.make_retriever

    def spy(name, chunks, **options):
        seen.append((name, options["dense_weight"]))
        return real("bm25", chunks, cache_dir=None)

    monkeypatch.setattr(alloy_rag.run_slice, "make_retriever", spy)
    run(parse_args(args_for(data_dir, "--run-id", "agent-spied", "--retriever", "agent", "--llm")), AgentClient())
    assert seen == [("hybrid", 1.0)]


def test_a_rerun_with_other_agent_settings_is_refused(data_dir, fake_encoder, monkeypatch):
    base = args_for(data_dir, "--run-id", "agent-guard", "--retriever", "agent", "--llm")
    run(parse_args(base + ["--limit", "1"]), AgentClient())
    monkeypatch.setattr(alloy_rag.agent, "MAX_SEARCHES", 3)
    with pytest.raises(SystemExit, match="agent settings"):
        run(parse_args(base), AgentClient())


def test_other_rows_record_no_agent_settings(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "no-agent")))
    config = json.loads((data_dir.parent / "runs" / "no-agent" / "config.json").read_text(encoding="utf-8"))
    assert config["agent"] is None


def test_the_agent_code_is_one_of_the_modules_that_change_answers():
    assert "agent.py" in alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS


def test_the_summary_of_an_agent_run_gives_the_searches_per_question(data_dir, fake_encoder):
    args = parse_args(args_for(data_dir, "--run-id", "agent-printed", "--retriever", "agent", "--llm"))
    summary = run(args, AgentClient())
    assert "searches per question: 1.00 on average" in format_summary(summary, args)
    plain = parse_args(args_for(data_dir, "--run-id", "plain-printed"))
    assert "searches per question" not in format_summary(run(plain), plain)


# --- the exploratory v2 retriever (retrieval_v2.py) ---

DEV_ONLY = "v2 is exploratory and dev-only; see analysis/EXPLORATORY-retrieval-v2.md"


def v2_args(data_dir: Path, *extra: str) -> list[str]:
    return args_for(data_dir, "--retriever", "v2", *extra)


def read_config(data_dir: Path, run_id: str) -> dict:
    return json.loads((data_dir.parent / "runs" / run_id / "config.json").read_text(encoding="utf-8"))


def test_v2_on_the_test_split_is_refused(data_dir, capsys):
    with pytest.raises(SystemExit):
        parse_args(v2_args(data_dir, "--v2", "context_in=none", "--split", "test"))
    assert DEV_ONLY in capsys.readouterr().err


def test_v2_on_the_test_split_is_refused_even_past_the_argument_checks(data_dir, fake_encoder):
    args = parse_args(v2_args(data_dir, "--run-id", "sneaky", "--v2", "context_in=none"))
    args.split = "test"
    with pytest.raises(SystemExit, match="dev-only"):
        run(args)
    assert not (data_dir.parent / "runs" / "sneaky").exists()


@pytest.mark.parametrize(
    "extra, reason",
    [
        (["--chunking", "fixed"], "--retriever v2 needs --chunking section"),
        (["--dense-weight", "2"], "--retriever v2 does not take --dense-weight"),
        ([], "--retriever v2 with context_in=both needs --contexts"),
        (["--v2", "context_in=bm25"], "--retriever v2 with context_in=bm25 needs --contexts"),
        (["--v2", "embedder=huge"], "--v2: unknown value 'huge' for v2 switch embedder"),
        (["--v2", "depth=5"], "--v2: unknown v2 switch 'depth'"),
    ],
)
def test_v2_refuses_settings_that_make_no_sense(data_dir, capsys, extra, reason):
    with pytest.raises(SystemExit):
        parse_args(v2_args(data_dir, *extra))
    assert reason in capsys.readouterr().err


def test_v2_with_context_in_none_refuses_a_contexts_file(data_dir, capsys):
    contexts = full_contexts(data_dir)
    with pytest.raises(SystemExit):
        parse_args(v2_args(data_dir, "--v2", "context_in=none", "--contexts", str(contexts)))
    assert "--retriever v2 with context_in=none does not take --contexts" in capsys.readouterr().err


def test_v2_settings_without_the_v2_retriever_are_refused(data_dir, capsys):
    with pytest.raises(SystemExit):
        parse_args(args_for(data_dir, "--retriever", "hybrid", "--v2", "embedder=large"))
    assert "--v2 goes with --retriever v2" in capsys.readouterr().err


def test_a_v2_run_records_its_settings_and_writes_one_spelling_of_them(data_dir, fake_encoder):
    run(parse_args(v2_args(data_dir, "--run-id", "v2", "--v2", "neighbours=1, context_in=none")))
    config = read_config(data_dir, "v2")
    assert config["v2"] == {
        "embedder": "small",
        "context_in": "none",
        "neighbours": 1,
        "fusion": "rrf",
        "table_rows": 0,
        "query_expansion": 0,
    }
    assert (
        config["args"]["v2"] == "embedder=small,context_in=none,neighbours=1,fusion=rrf,table_rows=0,query_expansion=0"
    )
    assert config["embedding_truncated"] == {"chunks": 0, "share": 0.0, "rows": 0}


def test_a_v2_run_returns_k_chunks_and_then_their_neighbours(data_dir, fake_encoder):
    run(parse_args(v2_args(data_dir, "--run-id", "v2-near", "--v2", "context_in=none,neighbours=1", "--k", "1")))
    lines = read_lines(data_dir.parent / "runs" / "v2-near" / "answers.jsonl")
    # Each test paper has two chunks, so the top chunk gets its one neighbour from the same paper.
    for line in lines:
        assert len(line["retrieved_chunk_ids"]) == 2
        assert len({cid.split("::")[0] for cid in line["retrieved_chunk_ids"]}) == 1
        assert line["retrieved_scores"][1] == 0.0
        assert line["gold_paper_chunks"] <= 1  # it counts the first k, as the scorer reads them


def test_a_v2_run_with_contexts_indexes_them_and_records_the_file(data_dir, fake_encoder):
    contexts = full_contexts(data_dir)
    run(parse_args(v2_args(data_dir, "--run-id", "v2-ctx", "--contexts", str(contexts), "--llm")), FakeClient())
    config = read_config(data_dir, "v2-ctx")
    assert config["contexts"]["n_with_context"] == 4
    assert config["v2"]["context_in"] == "both"


def test_other_rows_record_no_v2_settings(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "no-v2")))
    config = read_config(data_dir, "no-v2")
    assert config["v2"] is None and config["args"]["v2"] is None


def test_a_rerun_with_other_v2_settings_is_refused(data_dir, fake_encoder):
    run(parse_args(v2_args(data_dir, "--run-id", "v2-guard", "--v2", "context_in=none", "--limit", "1")))
    with pytest.raises(SystemExit, match="v2"):
        run(parse_args(v2_args(data_dir, "--run-id", "v2-guard", "--v2", "context_in=none,neighbours=1")))


def test_the_same_v2_settings_in_another_order_resume_the_run(data_dir, fake_encoder):
    run(parse_args(v2_args(data_dir, "--run-id", "v2-order", "--v2", "context_in=none,neighbours=1", "--limit", "1")))
    run(parse_args(v2_args(data_dir, "--run-id", "v2-order", "--v2", "neighbours=1,context_in=none")))
    lines = read_lines(data_dir.parent / "runs" / "v2-order" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q1", "q2"]


def test_v2_is_a_setting_and_its_modules_change_answers():
    assert "v2" in alloy_rag.run_slice.SETTINGS_THAT_CHANGE_ANSWERS
    modules = set(alloy_rag.run_slice.CODE_FILES_THAT_CHANGE_ANSWERS)
    assert {"retrieval_v2.py", "query_expansion.py", "data/aliases.py"} <= modules


def test_a_v2_run_built_without_parse_args_reads_no_settings_as_the_defaults(data_dir, fake_encoder):
    # parse_args always writes the fixed spelling. An args object built another way may hold None, which means defaults.
    args = parse_args(v2_args(data_dir, "--run-id", "v2-none", "--v2", "context_in=none"))
    args.v2 = None
    args.contexts = full_contexts(data_dir)
    run(args)
    assert read_config(data_dir, "v2-none")["v2"]["context_in"] == "both"


# --- the guarded test gate: a v2 test run needs a committed pre-registration (--prereg) ---

PREREG_SETTINGS = "embedder=small,context_in=none,neighbours=0,fusion=rrf,table_rows=0,query_expansion=0"
PREREG_TEXT = f'# Pre-registration\n\nrun_slice --retriever v2 --v2 "{PREREG_SETTINGS}"\nk = 10\n'


def git(repo: Path, *command: str) -> str:
    """Run git in a test repository, with no user hooks or signing."""
    full = ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *command]
    return subprocess.run(full, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def committed_prereg(tmp_path: Path, text: str = PREREG_TEXT) -> Path:
    """A pre-registration file committed in a fresh git repository."""
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    path = repo / "PREREG.md"
    path.write_text(text, encoding="utf-8")
    git(repo, "add", "PREREG.md")
    git(repo, "commit", "-q", "-m", "prereg")
    return path


def gated_args(data_dir: Path, prereg: Path | None, *extra: str) -> list[str]:
    args = v2_args(data_dir, "--split", "test", "--k", "10", "--v2", "context_in=none", *extra)
    return args + (["--prereg", str(prereg)] if prereg else [])


def refusal(capsys, argv: list[str]) -> str:
    with pytest.raises(SystemExit):
        parse_args(argv)
    return capsys.readouterr().err


def test_a_v2_test_run_without_a_prereg_is_refused(data_dir, capsys):
    err = refusal(capsys, gated_args(data_dir, None))
    assert DEV_ONLY in err and "--prereg" in err


def test_a_committed_prereg_with_the_exact_settings_opens_the_test_split(data_dir, tmp_path, fake_encoder):
    prereg = committed_prereg(tmp_path)
    args = parse_args(gated_args(data_dir, prereg, "--run-id", "v2-test"))
    assert args.v2 == PREREG_SETTINGS
    run(args)
    config = read_config(data_dir, "v2-test")
    assert config["prereg"] == {
        "path": str(prereg),
        "sha256": hashlib.sha256(PREREG_TEXT.encode("utf-8")).hexdigest()[:16],
        "commit": git(prereg.parent, "rev-parse", "HEAD"),
    }
    lines = read_lines(data_dir.parent / "runs" / "v2-test" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q3"]  # the one test question


def test_a_prereg_that_git_does_not_track_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)
    untracked = prereg.parent / "OTHER.md"
    untracked.write_text(PREREG_TEXT, encoding="utf-8")
    assert "is not tracked by git" in refusal(capsys, gated_args(data_dir, untracked))


def test_a_prereg_outside_any_git_repository_is_refused(data_dir, tmp_path, capsys):
    loose = tmp_path / "loose" / "PREREG.md"
    loose.parent.mkdir()
    loose.write_text(PREREG_TEXT, encoding="utf-8")
    assert "is not tracked by git" in refusal(capsys, gated_args(data_dir, loose))


def test_a_prereg_with_uncommitted_changes_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)
    prereg.write_text(PREREG_TEXT + "\nAn edit after the commit.\n", encoding="utf-8")
    assert "has uncommitted changes" in refusal(capsys, gated_args(data_dir, prereg))


def test_a_prereg_with_a_staged_but_uncommitted_change_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)
    prereg.write_text(PREREG_TEXT + "\nA staged edit.\n", encoding="utf-8")
    git(prereg.parent, "add", "PREREG.md")
    assert "has uncommitted changes" in refusal(capsys, gated_args(data_dir, prereg))


def test_a_missing_prereg_file_is_refused(data_dir, tmp_path, capsys):
    assert "is not a file" in refusal(capsys, gated_args(data_dir, tmp_path / "nowhere.md"))


def test_a_prereg_of_other_settings_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path, PREREG_TEXT.replace("neighbours=0", "neighbours=1"))
    assert "does not hold this run's settings" in refusal(capsys, gated_args(data_dir, prereg))


def test_a_prereg_that_spells_the_settings_another_way_is_refused(data_dir, tmp_path, capsys):
    # The file must hold the fixed spelling that run_slice stores, not a shorter one with the same meaning.
    prereg = committed_prereg(tmp_path, PREREG_TEXT.replace(PREREG_SETTINGS, "context_in=none"))
    assert "in that exact spelling" in refusal(capsys, gated_args(data_dir, prereg))


def test_a_prereg_without_the_line_k_10_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path, PREREG_TEXT.replace("k = 10\n", "k is ten\n"))
    assert 'has no line "k = 10"' in refusal(capsys, gated_args(data_dir, prereg))


def test_a_test_run_with_another_k_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)
    assert "--k 5" in refusal(capsys, gated_args(data_dir, prereg, "--k", "5"))


def test_a_prereg_on_a_dev_run_is_refused(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)
    argv = v2_args(data_dir, "--k", "10", "--v2", "context_in=none", "--prereg", str(prereg))
    assert "--prereg goes with --split test" in refusal(capsys, argv)


@pytest.mark.parametrize("retriever", ["hybrid", "bm25", "agent"])
def test_a_prereg_with_another_retriever_is_refused(data_dir, tmp_path, capsys, retriever):
    prereg = committed_prereg(tmp_path)
    argv = args_for(data_dir, "--retriever", retriever, "--llm", "--split", "test", "--prereg", str(prereg))
    assert "--prereg goes with --retriever v2" in refusal(capsys, argv)


def test_the_gate_is_checked_again_when_the_run_starts(data_dir, tmp_path, fake_encoder):
    prereg = committed_prereg(tmp_path)
    args = parse_args(gated_args(data_dir, prereg, "--run-id", "v2-late"))
    prereg.write_text(PREREG_TEXT + "\nChanged after the arguments were checked.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        run(args)
    assert not (data_dir.parent / "runs" / "v2-late").exists()


def test_a_resume_with_a_changed_prereg_is_refused(data_dir, tmp_path, fake_encoder):
    prereg = committed_prereg(tmp_path)
    run(parse_args(gated_args(data_dir, prereg, "--run-id", "v2-resume")))
    prereg.write_text(PREREG_TEXT + "\nA later, committed change.\n", encoding="utf-8")
    git(prereg.parent, "commit", "-q", "-am", "change the prereg")
    with pytest.raises(SystemExit, match="pre-registration"):
        run(parse_args(gated_args(data_dir, prereg, "--run-id", "v2-resume")))


def test_other_runs_record_no_prereg(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "no-prereg")))
    assert read_config(data_dir, "no-prereg")["prereg"] is None


# --- the test2 split (silver labels): guarded exactly like test ---

TEST2_PREREG_TEXT = PREREG_TEXT + "split = test2\n"


def add_test2_question(data_dir: Path) -> None:
    """Add one question of the test2 split, q4, to the fixture's questions.jsonl."""
    path = data_dir / "questions.jsonl"
    extra = question("q4", "gold_b", "What is the hardness of Al0.5CoCrFeNi after casting?", split="test2")
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(extra) + "\n", encoding="utf-8")


def test_a_dry_run_on_test2_reads_only_the_test2_questions(data_dir):
    add_test2_question(data_dir)
    run(parse_args(args_for(data_dir, "--split", "test2", "--run-id", "dry-test2")))
    lines = read_lines(data_dir.parent / "runs" / "dry-test2" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q4"]


def test_the_test_preregistration_does_not_open_test2(data_dir, tmp_path, capsys):
    prereg = committed_prereg(tmp_path)  # holds the settings and "k = 10", but no "split = test2"
    argv = [a if a != "test" else "test2" for a in gated_args(data_dir, prereg)]
    assert 'has no line "split = test2"' in refusal(capsys, argv)


def test_a_test2_preregistration_with_its_split_line_opens_test2(data_dir, tmp_path, fake_encoder):
    add_test2_question(data_dir)
    prereg = committed_prereg(tmp_path, TEST2_PREREG_TEXT)
    argv = [a if a != "test" else "test2" for a in gated_args(data_dir, prereg, "--run-id", "v2-test2")]
    run(parse_args(argv))
    config = read_config(data_dir, "v2-test2")
    assert config["prereg"]["path"] == str(prereg)
    lines = read_lines(data_dir.parent / "runs" / "v2-test2" / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q4"]


def test_a_test2_preregistration_also_opens_test(data_dir, tmp_path):
    # The extra line only adds a condition for test2; the test split keeps its old checks.
    prereg = committed_prereg(tmp_path, TEST2_PREREG_TEXT)
    assert parse_args(gated_args(data_dir, prereg)).split == "test"


def test_v2_on_test2_without_a_prereg_is_refused(data_dir, capsys):
    argv = [a if a != "test" else "test2" for a in gated_args(data_dir, None)]
    err = refusal(capsys, argv)
    assert DEV_ONLY in err and "--prereg" in err


def test_the_gate_on_test2_is_checked_again_when_the_run_starts(data_dir, tmp_path):
    args = parse_args(args_for(data_dir, "--split", "test2"))  # a non-v2 row needs no gate
    args.retriever, args.prereg = "v2", None
    with pytest.raises(SystemExit, match="dev-only"):
        run(args)


def test_a_test2_summary_ends_with_the_silver_note(data_dir):
    add_test2_question(data_dir)
    args = parse_args(args_for(data_dir, "--split", "test2", "--run-id", "note-test2"))
    text = format_summary(run(args), args)
    assert text.splitlines()[-1] == SILVER_NOTE


def test_a_dev_summary_has_no_silver_note(data_dir):
    args = parse_args(args_for(data_dir, "--run-id", "note-dev"))
    assert SILVER_NOTE not in format_summary(run(args), args)
