import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alloy_rag.answer import Answer
from alloy_rag.run_slice import main, parse_args, run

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
# A gold value that appears in no paper, so any trace of it in a prompt can only come from the question record.
SECRET_GOLD = 987.654


def question(qid: str, paper_id: str, text: str, split: str = "dev", gold_value: float = 350.0) -> dict:
    return {"qid": qid, "paper_id": paper_id, "question": text, "split": split, "gold_value": gold_value}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "papers" / "gold").mkdir(parents=True)
    (data / "papers" / "distractors").mkdir(parents=True)
    (data / "papers" / "gold" / "gold_a.md").write_text(GOLD_A, encoding="utf-8")
    (data / "papers" / "gold" / "gold_b.md").write_text(GOLD_B, encoding="utf-8")
    records = [
        question("q1", "gold_a", "What is the Vickers hardness of CoCrFeNiMo0.2 after annealing at 700 °C for 72 h?"),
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
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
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
    assert config["corpus"] == {"papers": 2, "chunks": 4, "oversize_chunks": 0}
    assert config["model"] is None
    assert config["git_commit"]

    lines = read_lines(run_dir / "answers.jsonl")
    assert [line["qid"] for line in lines] == ["q1", "q2"]
    assert lines[0]["retrieved_chunk_ids"][0].startswith("gold_a::")
    assert lines[1]["retrieved_chunk_ids"][0].startswith("gold_b::")
    assert all(len(line["retrieved_chunk_ids"]) == len(line["retrieved_scores"]) == 2 for line in lines)
    assert "value" not in lines[0]

    assert json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))["est_usd"] == 0
    assert summary["questions"] == 2
    assert summary["gold_paper_in_top_k"] == 1.0


def test_main_prints_a_short_summary(data_dir, capsys):
    main(args_for(data_dir, "--run-id", "printed"))
    out = capsys.readouterr().out
    assert "2 dev questions" in out
    assert "mean chunks from the gold paper in the top 2" in out
    assert "cost: $0.0000" in out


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


def test_a_rerun_over_changed_data_is_refused(data_dir):
    run(parse_args(args_for(data_dir, "--run-id", "same-args")))
    config = json.loads((data_dir.parent / "runs" / "same-args" / "config.json").read_text(encoding="utf-8"))
    assert len(config["data_sha256"]) == 16

    # The same qids with a reworded question: resuming would keep answers to the old wording.
    questions = data_dir / "questions.jsonl"
    questions.write_text(questions.read_text(encoding="utf-8").replace("Vickers hardness", "hardness"), "utf-8")
    with pytest.raises(SystemExit, match="data"):
        run(parse_args(args_for(data_dir, "--run-id", "same-args")))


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


def test_the_gold_value_never_reaches_the_prompt_on_the_run_path(data_dir):
    client = FakeClient()
    run(parse_args(args_for(data_dir, "--run-id", "leak", "--llm")), client=client)

    prompts = {call["messages"][0]["content"] for call in client.messages.calls}
    assert len(prompts) == 2
    q2_prompt = next(p for p in prompts if "corrosion rate" in p)
    assert "gold_b::0000" in q2_prompt
    assert str(SECRET_GOLD) not in q2_prompt and "987.65" not in q2_prompt and "987" not in q2_prompt
