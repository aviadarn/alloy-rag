import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest

import alloy_rag.retrieval
import alloy_rag.sweep
import alloy_rag.sweep_metrics
from alloy_rag.bootstrap import paired_bootstrap
from alloy_rag.chunking import load_corpus
from alloy_rag.contextualize import body_sha
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.run_slice import data_fingerprint
from alloy_rag.score import score_run
from alloy_rag.scoring import score_answer, summary_metrics
from alloy_rag.sweep import GRIDS, main, parse_args, run_sweep
from alloy_rag.sweep_metrics import compare, question_scores, row_metrics
from alloy_rag.tokenize import tokenize

GOLD_A = """## Annealing of CoCrFeNiMo0.2

CoCrFeNiMo0.2 was cast in argon and then annealed at 700 °C for 72 h.

After annealing, the yield strength was 512 MPa and the grains grew.

Table 1. Vickers hardness of the alloy.

| State | Hardness (HV) |
| --- | --- |
| as cast | 300 |
| annealed | 350 |

## Corrosion

The corrosion rate was 0.12 mm per year in seawater.
"""
GOLD_B = """## Wear of Al0.5CoCrFeNi

Al0.5CoCrFeNi was cold rolled to 80 % and its wear rate was 2.5 mm3 per N m.

Table 2. Grain size after rolling.

| State | Grain size (μm) |
| --- | --- |
| rolled | 12 |
"""
DISTRACTOR = """## Steel coatings

A laser-clad coating on Q235 steel reached 160 HV after cladding.
"""


def question(qid: str, paper_id: str, text: str, value, unit: str, source: str, source_type: str, **extra) -> dict:
    record = {
        "qid": qid,
        "paper_id": paper_id,
        "question": text,
        "gold_value": value,
        "gold_unit": unit,
        "qualifier": "EXACT",
        "sibling_values": [],
        "source": source,
        "source_type": source_type,
        "answerable": True,
        "figure_only": False,
        "split": "dev",
    }
    return record | extra


QUESTIONS = [
    question(
        "q1",
        "gold_a",
        "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing?",
        350.0,
        "HV",
        "Table 1",
        "table",
    ),
    question(
        "q2",
        "gold_a",
        "What is the yield strength of CoCrFeNiMo0.2 after annealing?",
        512.0,
        "MPa",
        "After annealing, the yield strength was 512 MPa",
        "quote",
    ),
    question(
        "q3",
        "gold_a",
        "What is the corrosion rate of CoCrFeNiMo0.2 in seawater?",
        0.12,
        "mm/yr",
        "Corrosion",
        "section",
    ),
    question("q4", "gold_b", "What is the grain size of Al0.5CoCrFeNi after rolling?", 12.0, "μm", "Table 2", "table"),
    question(
        "q5", "gold_b", "What is the elongation of Al0.5CoCrFeNi after rolling?", None, "%", "", "", answerable=False
    ),
    question(
        "q6",
        "gold_b",
        "What is the hardness of Al0.5CoCrFeNi from the plot?",
        410.0,
        "HV",
        "Figure 3",
        "figure",
        figure_only=True,
    ),
    question(
        "q7", "gold_b", "What is the wear rate of Al0.5CoCrFeNi?", 2.5, "mm3/Nm", "Table 9", "table", split="test"
    ),
]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    for folder, name, text in [
        ("gold", "gold_a", GOLD_A),
        ("gold", "gold_b", GOLD_B),
        ("distractors", "dist_x", DISTRACTOR),
    ]:
        (data / "papers" / folder).mkdir(parents=True, exist_ok=True)
        (data / "papers" / folder / f"{name}.md").write_text(text, encoding="utf-8")
    (data / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8")
    return data


@pytest.fixture
def contexts(data_dir: Path) -> Path:
    """A context for every chunk, as contextualize.py writes them."""
    path = data_dir.parent / "contexts.jsonl"
    rows = [
        {
            "chunk_id": chunk.chunk_id,
            "context": f"Context of {chunk.paper_id}: {chunk.section}.",
            "body_sha": body_sha(chunk.body),
        }
        for chunk in load_corpus(data_dir)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class FakeEncoder:
    """A hashed bag of words with no model, as in test_retrieval.py."""

    max_seq_length = 16

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.encode()) % 64] += 1
        return vectors

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}


def stub_scorer(pairs):
    """Scores a pair by how many query words the text holds."""
    return [float(sum(word in text.lower() for word in query.lower().split())) for query, text in pairs]


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the model loaders with fakes, and record every model that was loaded."""
    loaded = []

    def load_encoder(model_name, device):
        loaded.append(model_name)
        return FakeEncoder()

    def load_scorer(model_name, device):
        loaded.append(model_name)
        return stub_scorer

    monkeypatch.setattr(alloy_rag.retrieval, "_load_encoder", load_encoder)
    monkeypatch.setattr(alloy_rag.retrieval, "_load_cross_encoder", load_scorer)
    return loaded


def sweep_args(data_dir: Path, contexts: Path | None, out: Path, *extra: str) -> list[str]:
    args = ["--data", str(data_dir), "--out", str(out), "--cache-dir", str(data_dir.parent / "cache"), *extra]
    return args + (["--contexts", str(contexts)] if contexts else [])


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def without_seconds(sweep: dict) -> dict:
    """sweep.json without the timings, which differ from run to run."""
    copy = json.loads(json.dumps(sweep))
    for row in copy["rows"].values():
        del row["seconds"]
    return copy


# --- the grid ---


def test_the_default_grid_is_the_one_in_the_plan():
    grid = {row.name: (row.settings.label(), row.k) for row in GRIDS["default"]}
    all_large = "embedder=large,context_in=bm25,neighbours=1,fusion=rerank_union,table_rows=1,query_expansion=1"
    assert grid == {
        "R0": ("context_in=none", 10),
        "R1": ("defaults", 10),
        "S1a": ("embedder=base", 10),
        "S1b": ("embedder=large", 10),
        "S2": ("context_in=bm25", 10),
        "S3": ("neighbours=1", 10),
        "S3-ctrl": ("defaults", 20),
        "S4a": ("fusion=slots", 10),
        "S4b": ("fusion=rerank_union", 10),
        "S4c": ("fusion=rerank_rrf", 10),
        "S5": ("table_rows=1", 10),
        "S6": ("query_expansion=1", 10),
        "ALL-large": (all_large, 10),
        "ALL-base": (all_large.replace("large", "base"), 10),
        "ALL-free": (all_large.replace("context_in=bm25", "context_in=none"), 10),
    }


# --- refusals ---


def test_the_test_split_is_refused(data_dir, contexts, tmp_path, capsys):
    with pytest.raises(SystemExit):
        parse_args(sweep_args(data_dir, contexts, tmp_path / "out", "--split", "test"))
    assert "v2 is exploratory and dev-only; see analysis/EXPLORATORY-retrieval-v2.md" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="dev-only"):
        run_sweep(data_dir, contexts, None, "cpu", tmp_path / "out", split="test")


def test_the_test2_split_is_refused(data_dir, contexts, tmp_path, capsys):
    with pytest.raises(SystemExit):
        parse_args(sweep_args(data_dir, contexts, tmp_path / "out", "--split", "test2"))
    assert "v2 is exploratory and dev-only; see analysis/EXPLORATORY-retrieval-v2.md" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="dev-only"):
        run_sweep(data_dir, contexts, None, "cpu", tmp_path / "out", split="test2")


def test_an_unknown_row_is_refused(data_dir, contexts, tmp_path, capsys):
    with pytest.raises(SystemExit):
        parse_args(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,S9"))
    assert "unknown row S9" in capsys.readouterr().err


def test_rows_that_index_contexts_need_the_contexts_file(data_dir, tmp_path, fake_models):
    with pytest.raises(SystemExit, match="R1 index the chunk contexts"):
        main(sweep_args(data_dir, None, tmp_path / "out", "--rows", "R0,R1"))


def test_rows_without_contexts_run_without_the_contexts_file(data_dir, tmp_path, fake_models):
    main(sweep_args(data_dir, None, tmp_path / "out", "--rows", "R0"))
    assert (tmp_path / "out" / "retrieved" / "R0.jsonl").exists()


# --- a whole sweep ---


@pytest.fixture
def full_sweep(data_dir, contexts, tmp_path, fake_models) -> dict:
    main(sweep_args(data_dir, contexts, tmp_path / "out"))
    return json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))


def test_a_sweep_searches_every_dev_question_with_every_row(full_sweep, tmp_path):
    assert list(full_sweep["rows"]) == [row.name for row in GRIDS["default"]]
    for name in full_sweep["rows"]:
        lines = read_lines(tmp_path / "out" / "retrieved" / f"{name}.jsonl")
        assert [line["qid"] for line in lines] == ["q1", "q2", "q3", "q4", "q5", "q6"]  # q7 is a test question
        assert all(len(line["retrieved_chunk_ids"]) == len(line["retrieved_scores"]) for line in lines)
        assert not any("#" in chunk_id for line in lines for chunk_id in line["retrieved_chunk_ids"])


def test_each_model_is_loaded_once_per_sweep(full_sweep, fake_models):
    assert sorted(fake_models) == [
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-reranker-base",
        "BAAI/bge-small-en-v1.5",
    ]


def test_each_row_records_its_settings_models_truncation_and_seconds(full_sweep):
    row = full_sweep["rows"]["ALL-free"]
    assert row["settings"]["context_in"] == "none" and row["k"] == 10
    assert row["models"] == {"embedder": "BAAI/bge-large-en-v1.5", "reranker": "BAAI/bge-reranker-base"}
    assert row["truncated"]["row_entries"] == 3  # the two rows of Table 1 and the one row of Table 2
    assert set(row["seconds"]) == {"build", "search"}
    assert full_sweep["rows"]["R1"]["models"]["reranker"] is None
    assert (
        full_sweep["rows"]["R1"]["contexts_sha256"] is not None and full_sweep["rows"]["R0"]["contexts_sha256"] is None
    )


def test_every_row_is_compared_with_r1_and_all_free_also_with_r0(full_sweep):
    pairs = [(item["row"], item["baseline"]) for item in full_sweep["comparisons"]]
    rows = [row.name for row in GRIDS["default"] if row.name != "R1"]
    assert pairs == [(name, "R1") for name in rows[:-1]] + [("ALL-free", "R1"), ("ALL-free", "R0")]
    assert set(full_sweep["comparisons"][0]["paired"]) == {"hit@ctx", "hit@10", "value@ctx"}


def test_sweep_md_keeps_the_grid_order(full_sweep, tmp_path):
    text = (tmp_path / "out" / "sweep.md").read_text(encoding="utf-8")
    table_rows = [line.split(" | ")[0].removeprefix("| ") for line in text.splitlines() if line.startswith("| ")]
    assert table_rows[2:] == [row.name for row in GRIDS["default"]]
    assert "2 dev papers: intervals are wide" in text


def test_sweep_md_names_the_device_and_how_the_means_are_taken(full_sweep, tmp_path):
    text = (tmp_path / "out" / "sweep.md").read_text(encoding="utf-8")
    assert "Device: cpu. R0 and R1 are recomputed on this device; the paid rows ran on CPU." in text
    assert "chunks and tokens: means per headline question" in text


def test_the_best_grid_is_r1_and_best(data_dir, contexts, tmp_path, fake_models):
    rows = {row.name: row.settings.as_dict() | {"k": row.k} for row in GRIDS["best"]}
    assert rows == {
        "R1": {
            "embedder": "small",
            "context_in": "both",
            "neighbours": 0,
            "fusion": "rrf",
            "table_rows": 0,
            "query_expansion": 0,
            "k": 10,
        },
        "BEST": {
            "embedder": "large",
            "context_in": "both",
            "neighbours": 1,
            "fusion": "rrf",
            "table_rows": 0,
            "query_expansion": 1,
            "k": 10,
        },
    }
    main(sweep_args(data_dir, contexts, tmp_path / "best", "--grid", "best"))
    sweep = json.loads((tmp_path / "best" / "sweep.json").read_text(encoding="utf-8"))
    assert sweep["grid"] == "best" and list(sweep["rows"]) == ["R1", "BEST"]
    assert [(item["row"], item["baseline"]) for item in sweep["comparisons"]] == [("BEST", "R1")]
    text = (tmp_path / "best" / "sweep.md").read_text(encoding="utf-8")
    assert (
        "BEST was picked from the dev sweep (runs/sweep-dev), so its dev numbers are tuned on dev, optimistic." in text
    )


def test_the_sweep_prints_the_papers_note(data_dir, tmp_path, fake_models, capsys):
    main(sweep_args(data_dir, None, tmp_path / "out", "--rows", "R0"))
    assert capsys.readouterr().out.rstrip().splitlines()[-2:] == [
        "2 dev papers: intervals are wide",
        f"written to {tmp_path / 'out'}",
    ]


def test_the_sweep_is_deterministic(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "first", "--rows", "R0,R1,S3,S4b,S5,S6,ALL-free"))
    main(sweep_args(data_dir, contexts, tmp_path / "second", "--rows", "R0,R1,S3,S4b,S5,S6,ALL-free"))
    first = json.loads((tmp_path / "first" / "sweep.json").read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "second" / "sweep.json").read_text(encoding="utf-8"))
    assert without_seconds(first) == without_seconds(second)
    for name in first["rows"]:
        path = Path("retrieved") / f"{name}.jsonl"
        assert (tmp_path / "first" / path).read_bytes() == (tmp_path / "second" / path).read_bytes()


# --- crash safety: finished rows are skipped ---


def test_a_rerun_skips_the_rows_already_done(data_dir, contexts, tmp_path, fake_models, monkeypatch):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,R1"))
    before = json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))

    def must_not_run(*args, **options):
        raise AssertionError("a finished row was run again")

    monkeypatch.setattr(alloy_rag.sweep_metrics, "V2Retriever", must_not_run)
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,R1"))
    after = json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))
    assert after["rows"] == before["rows"]


def test_a_rerun_keeps_earlier_rows_and_adds_new_ones_in_grid_order(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R1,S6"))
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0"))
    sweep = json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))
    assert list(sweep["rows"]) == ["R0", "R1", "S6"]


@pytest.mark.parametrize("change", ["code", "data", "device", "contexts"])
def test_a_row_is_run_again_when_its_code_data_device_or_contexts_changed(
    data_dir, contexts, tmp_path, fake_models, monkeypatch, change
):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R1"))
    extra = []
    if change == "code":
        monkeypatch.setattr(alloy_rag.sweep, "code_fingerprint", lambda: "0123456789abcdef")
    elif change == "data":
        # A new test question changes the data hash, and leaves the dev questions and the chunks as they were.
        with (data_dir / "questions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(QUESTIONS[-1] | {"qid": "q8"}) + "\n")
    elif change == "device":
        extra = ["--device", "mps"]
    else:
        text = contexts.read_text(encoding="utf-8").replace("Context of", "Context for")
        contexts.write_text(text, encoding="utf-8")

    def ran_again(*args, **options):
        raise RuntimeError("ran again")

    monkeypatch.setattr(alloy_rag.sweep_metrics, "V2Retriever", ran_again)
    with pytest.raises(RuntimeError, match="ran again"):
        main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R1", *extra))


def test_rows_from_older_code_are_dropped_even_when_not_run_again(
    data_dir, contexts, tmp_path, fake_models, monkeypatch
):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,R1"))
    monkeypatch.setattr(alloy_rag.sweep, "code_fingerprint", lambda: "0123456789abcdef")
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0"))
    sweep = json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))
    assert list(sweep["rows"]) == ["R0"]  # R1 came from other code, so it no longer belongs in this table
    # Its retrieved file goes with it, so the folder holds no list that sweep.json does not describe.
    assert sorted(path.name for path in (tmp_path / "out" / "retrieved").iterdir()) == ["R0.jsonl"]


def test_a_row_whose_settings_left_the_grid_is_dropped_with_its_file(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,S6"))
    path = tmp_path / "out" / "sweep.json"
    sweep = json.loads(path.read_text(encoding="utf-8"))
    sweep["rows"]["S6"]["settings"]["query_expansion"] = 0  # as if the grid had defined S6 another way
    path.write_text(json.dumps(sweep), encoding="utf-8")
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0"))
    assert list(json.loads(path.read_text(encoding="utf-8"))["rows"]) == ["R0"]
    assert not (tmp_path / "out" / "retrieved" / "S6.jsonl").exists()


def test_a_folder_with_another_grid_is_refused_and_left_as_it_was(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,R1"))
    before = {path.name: path.read_bytes() for path in (tmp_path / "out").rglob("*") if path.is_file()}
    with pytest.raises(SystemExit, match="holds the default grid"):
        main(sweep_args(data_dir, contexts, tmp_path / "out", "--grid", "best"))
    after = {path.name: path.read_bytes() for path in (tmp_path / "out").rglob("*") if path.is_file()}
    assert after == before


def test_rows_from_another_device_are_dropped_so_one_table_has_one_device(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0,R1"))
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0", "--device", "mps"))
    sweep = json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8"))
    assert sweep["device"] == "mps"
    assert {name: row["device"] for name, row in sweep["rows"].items()} == {"R0": "mps"}


def test_a_row_with_a_missing_retrieved_file_is_run_again(data_dir, contexts, tmp_path, fake_models):
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0"))
    (tmp_path / "out" / "retrieved" / "R0.jsonl").unlink()
    main(sweep_args(data_dir, contexts, tmp_path / "out", "--rows", "R0"))
    assert (tmp_path / "out" / "retrieved" / "R0.jsonl").exists()


def test_the_code_fingerprint_covers_the_retrieval_and_metric_modules():
    must = {
        "retrieval_v2.py",
        "query_expansion.py",
        "retrieval.py",
        "scoring.py",
        "gold_chunks.py",
        "tokenize.py",
        "data/aliases.py",
        "sweep_metrics.py",
    }
    assert must <= set(alloy_rag.sweep.CODE_FILES)
    assert "sweep.py" not in alloy_rag.sweep.CODE_FILES  # the report formatting
    package = Path(alloy_rag.sweep.__file__).parent
    assert all((package / name).is_file() for name in alloy_rag.sweep.CODE_FILES)


@pytest.fixture
def package_copy(tmp_path) -> Path:
    """A copy of src/alloy_rag, so a test can edit modules without touching the real ones."""
    copy = tmp_path / "alloy_rag_copy"
    shutil.copytree(Path(alloy_rag.sweep.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    return copy


@pytest.mark.parametrize(
    "module, changes", [("sweep_metrics.py", True), ("retrieval_v2.py", True), ("sweep.py", False)]
)
def test_only_the_code_behind_the_results_changes_the_fingerprint(package_copy, module, changes):
    before = alloy_rag.sweep.code_fingerprint(package_copy)
    with (package_copy / module).open("a", encoding="utf-8") as f:
        f.write("\n# an edit\n")
    assert (alloy_rag.sweep.code_fingerprint(package_copy) != before) == changes


# --- the metrics agree with the scorer ---


def test_the_sweep_metrics_agree_with_the_scorer(full_sweep, data_dir, tmp_path):
    """Score each row's retrieved ids with score.py itself, as if it were a run, and compare the headline numbers."""
    for name in ["R0", "R1", "S3", "S3-ctrl", "S5"]:
        row = full_sweep["rows"][name]
        run_dir = tmp_path / "runs" / name
        run_dir.mkdir(parents=True)
        config = {"args": {"split": "dev", "k": row["k"], "retriever": "v2"}, "data_sha256": data_fingerprint(data_dir)}
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (run_dir / "answers.jsonl").write_bytes((tmp_path / "out" / "retrieved" / f"{name}.jsonl").read_bytes())
        scored = score_run(run_dir, data_dir)["by_split"]["dev"]
        for metric in ["hit@1", "hit@5", "hit@10", "value@1", "value@5", "value@10"]:
            assert row["metrics"][metric] == scored[metric], (name, metric)


def test_question_scores_extend_the_scorers_own_row(data_dir):
    chunks = load_corpus(data_dir)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    q1 = QUESTIONS[0]
    gold = locate_gold_chunks(q1, chunks_by_paper(chunks))
    assert gold == ["gold_a::0001"]
    # 12 chunks: the gold table first appears at rank 11, after k = 10. (The other chunks are listed twice: the
    # corpus has only 6.)
    others = [chunk.chunk_id for chunk in chunks if chunk.chunk_id != "gold_a::0001"]
    retrieved = (others * 2)[:10] + ["gold_a::0001", "dist_x::0000"]
    scores = question_scores(q1, retrieved, by_id, gold, k=10)
    assert {key: scores[key] for key in score_answer(q1, {"retrieved_chunk_ids": retrieved}, by_id, gold, 10)} == (
        score_answer(q1, {"retrieved_chunk_ids": retrieved}, by_id, gold, 10)
    )
    assert (scores["hit10"], scores["hit_ctx"], scores["first_gold_rank"], scores["rr"]) == (False, True, 11, 0.0)
    assert (scores["value10"], scores["value_ctx"]) == (False, True)
    assert scores["n_chunks"] == 12
    assert scores["n_index_tokens"] == sum(len(tokenize(by_id[chunk_id].index_text)) for chunk_id in retrieved)


def test_mrr_is_one_over_the_rank_of_the_first_gold_chunk(data_dir):
    chunks = load_corpus(data_dir)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    q1 = QUESTIONS[0]
    retrieved = ["gold_a::0000", "gold_a::0002", "dist_x::0000", "gold_a::0001"]
    assert question_scores(q1, retrieved, by_id, ["gold_a::0001"], k=10)["rr"] == 0.25


def test_unanswerable_and_unlocated_questions_get_no_hit_or_value(data_dir):
    chunks = load_corpus(data_dir)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    scores = question_scores(QUESTIONS[4], ["gold_b::0000"], by_id, [], k=10)
    assert (scores["hit_ctx"], scores["rr"], scores["value_ctx"], scores["first_gold_rank"]) == (None, None, None, None)


def test_row_metrics_leave_figure_only_questions_out_and_use_summary_metrics(full_sweep):
    scores = full_sweep["rows"]["R1"]["questions"]
    metrics = row_metrics(scores)
    headline = [score for score in scores if not score["figure_only"]]
    summary = summary_metrics(headline)
    assert metrics["n_questions"] == 6 and metrics["n_headline"] == 5
    assert metrics["n_hit"] == 4 and metrics["n_value"] == 4  # q5 is unanswerable, q6 figure-only
    assert all(metrics[name] == summary[name] for name in ["hit@1", "hit@5", "hit@10", "value@10"])
    assert metrics["hit@ctx"] == sum(score["hit_ctx"] for score in headline if score["hit_ctx"] is not None) / 4


# --- comparisons ---


def scored(qid: str, paper: str, hit_ctx, figure_only: bool = False) -> dict:
    return {
        "qid": qid,
        "paper_id": paper,
        "hit_ctx": hit_ctx,
        "hit10": hit_ctx,
        "value_ctx": None,
        "figure_only": figure_only,
    }


def test_compare_lists_the_won_and_lost_questions_and_the_paired_bootstrap():
    baseline = {
        "questions": [
            scored("a", "p1", False),
            scored("b", "p1", True),
            scored("c", "p2", True),
            scored("d", "p2", None),
        ]
    }
    row = {
        "questions": [
            scored("a", "p1", True),
            scored("b", "p1", False),
            scored("c", "p2", True),
            scored("d", "p2", None),
        ]
    }
    paper_of = {"a": "p1", "b": "p1", "c": "p2", "d": "p2"}
    result = compare(baseline, row, paper_of)
    assert (result["wins"], result["losses"]) == (["a"], ["b"])
    expected = paired_bootstrap(
        baseline["questions"],
        row["questions"],
        lambda rows: alloy_rag.sweep_metrics.rate(rows, "hit_ctx"),
        lambda score: paper_of[score["qid"]],
        2000,
        0,
    )
    assert result["paired"]["hit@ctx"] == expected
    assert result["paired"]["value@ctx"]["diff"] is None


def test_compare_leaves_figure_only_questions_out():
    baseline = {"questions": [scored("a", "p1", False, figure_only=True), scored("b", "p1", False)]}
    row = {"questions": [scored("a", "p1", True, figure_only=True), scored("b", "p1", False)]}
    result = compare(baseline, row, {"a": "p1", "b": "p1"})
    assert result["wins"] == []
    assert result["paired"]["hit@ctx"]["n_rows"] == 1


def test_the_sentences_grid_has_its_four_pre_written_rows():
    from alloy_rag.sweep import GRIDS

    rows = {row.name: row.settings.label() for row in GRIDS["sentences"]}
    assert rows == {
        "R1": "defaults",
        "S7": "sentences=1",
        "BEST": "embedder=large,neighbours=1,query_expansion=1",
        "BEST-S7": "embedder=large,neighbours=1,query_expansion=1,sentences=1",
        "S7b": "sentences=bm25",
        "BEST-S7b": "embedder=large,neighbours=1,query_expansion=1,sentences=bm25",
    }
