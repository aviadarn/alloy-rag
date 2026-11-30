"""An offline run of the whole silver pipeline, with fakes only (final review, item C6).

The chain is: pool (a fake fetch) -> score (a fake Haiku client) -> gold extraction (the real agent loop with a fake
streaming Opus client) -> calibrate -> candidate extraction (the same loop and client, through extract.main) ->
questions (template wording, no model) -> check (a fake Codex runner, through check.main) -> promote, and then
promote a second time.

Everything lives in tmp_path. Nothing is read from the local data folders: the 19 gold texts come from the litxbench
package (export_gold_papers), and three LitXBench papers stand in for candidates. A stand-in's text is its gold
text, and the fake Opus client answers every paper with the experts' own annotation of it. Two changes make the
stand-ins look like new papers: the LitXBench gold alloys are switched off (gold_alloy_keys returns no key), and
the base folder that promote reads does not hold the three stand-in texts among its gold papers. Without them,
promote would find that "a gold paper studies its alloy" and drop every stand-in.
"""

import copy
import csv
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest
from litxbench.litxalloy import papers as litxbench_papers

from alloy_rag.data.gold import export_gold_papers, gold_paper_ids
from alloy_rag.silver import calibrate, check, collision, extract, gate, judge, pool, promote, questions, score
from alloy_rag.silver.ledger import read_jsonl, silver_path
from alloy_rag.silver.schema import MATERIAL_PROPERTIES, annotation_from_experiments, validate_annotation

# The pool candidates and the LitXBench paper that each one stands in for.
STAND_INS = {
    "PMC900": "doi_10_3390__e21030288",
    "PMC901": "doi_10_3390__e21050448",
    "PMC902": "doi_10_3390__ma12071136",
}
DISTRACTOR_COLUMNS = ["pmcid", "doi", "title", "year", "journal", "license", "status", "n_words", "gold_mentions_max",
                      "error"]  # fmt: skip
# Three lines of the old questions file. The last one is q0321, so the first silver qid is q0322.
BASE_QUESTIONS = [
    {"qid": "q0001", "paper_id": "doi_10_3390__e21020114", "split": "dev"},
    {"qid": "q0002", "paper_id": "doi_10_3390__e21020122", "split": "test"},
    {"qid": "q0321", "paper_id": "doi_10_3390__e21020169", "split": "test"},
]


def expert_annotation(paper_id: str) -> dict:
    """The experts' annotation of a LitXBench paper, as the extractor would submit it.

    The experts left some sources empty, which the validator refuses (ruling R9), so those get "Table 1". The
    calibration does not compare sources, so this changes no match. The extractor may only use the names of
    MATERIAL_PROPERTIES, so the values with another name, such as a "transverse_strength", are left out, as the
    prompt tells the model to do. That lowers recall, but every value that is left still matches an expert row.
    """
    annotation = annotation_from_experiments(litxbench_papers[paper_id])
    for material in annotation["materials"]:
        material["measurements"] = [m for m in material["measurements"] if m["property"] in MATERIAL_PROPERTIES]
        for measurement in material["measurements"]:
            measurement["source"] = measurement["source"] or "Table 1"
    assert validate_annotation(annotation, allowed_properties=MATERIAL_PROPERTIES) == [], paper_id
    return annotation


class FakeStream:
    """Stands in for the SDK's stream manager: a context manager whose final message is the scripted reply."""

    def __init__(self, reply):
        self.reply = reply

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def get_final_message(self):
        return self.reply


class FakeOpus:
    """A streaming Opus client that submits the experts' annotation of whichever paper the request holds."""

    def __init__(self, annotations_by_text: dict[str, dict]):
        self.annotations_by_text = annotations_by_text
        self.messages = self
        self.n_calls = 0

    def stream(self, **request):
        self.n_calls += 1
        paper = request["messages"][0]["content"][0]["text"].removeprefix("<paper>\n").removesuffix("\n</paper>")
        call = SimpleNamespace(
            type="tool_use", id=f"toolu_{self.n_calls}", name="submit",
            input=copy.deepcopy(self.annotations_by_text[paper]),
        )  # fmt: skip
        usage = SimpleNamespace(
            input_tokens=20000, output_tokens=5000, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        return FakeStream(SimpleNamespace(model="claude-opus-5-5", stop_reason="tool_use", content=[call], usage=usage))


class FakeHaiku:
    """A rubric client that gives every paper full marks, so the threshold is 10 and every candidate passes."""

    def __init__(self):
        self.messages = self

    def parse(self, **request):
        rubric = score.Rubric(makes_and_tests=2, hea_domain=2, numeric_values=2, processing_detail=2, values_in_text=2)
        usage = SimpleNamespace(
            input_tokens=10000, output_tokens=50, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        return SimpleNamespace(parsed_output=rubric, usage=usage, stop_reason="end_turn", model="claude-haiku-5-5")


def fake_codex(data_dir: Path, wrong: set[str]):
    """A Codex runner that reads the paper and the question from the prompt, as GPT would, and answers.

    It looks the question up by its paper and its text, and gives the gold value, or "not found" for an unanswerable
    question. For a qid in wrong it answers twice the gold value, so that question fails its check.
    """

    def runner(prompt: str, schema: dict, reasoning=None) -> dict:
        paper = prompt.split("PAPER\n=====\n", 1)[1].split("\n\nQUESTION\n========\n", 1)[0]
        question = prompt.split("QUESTION\n========\n", 1)[1]
        (record,) = [
            q
            for q in read_jsonl(silver_path(data_dir, questions.QUESTIONS_FILE))
            if q["question"] == question and pool.candidate_text(data_dir, q["paper_id"]) == paper
        ]
        if not record["answerable"]:
            return {"value": None, "unit": None, "not_found": True, "where": "nowhere in the paper"}
        value = record["gold_value"] * (2 if record["qid"] in wrong else 1)
        return {"value": value, "unit": record["gold_unit"], "not_found": False, "where": "Table 1"}

    return runner


def make_base(root: Path) -> Path:
    """The untouched base folder: the 19 gold papers, three kept distractors, the pool rows and three old questions.

    The distractor PMC102 writes every alloy of the stand-in PMC902 five times, so it studies them, and promoting
    PMC902 removes it from the corpus.
    """
    base = root / "base"
    export_gold_papers(base / "papers" / "gold")
    distractors = base / "papers" / "distractors"
    distractors.mkdir(parents=True)
    (distractors / "PMC100.md").write_text("# A kept paper\n\nIt studies a steel.\n", encoding="utf-8")
    (distractors / "PMC101.md").write_text("# Another kept paper\n\nIt studies a bronze.\n", encoding="utf-8")
    alloys = sorted({m["composition"] for m in expert_annotation(STAND_INS["PMC902"])["materials"]})
    studies = "".join(f"We also cast {alloy} here. " for alloy in alloys) * 5
    (distractors / "PMC102.md").write_text(f"# A third kept paper\n\n{studies}\n", encoding="utf-8")
    with (base / "distractors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(DISTRACTOR_COLUMNS)
        for pmcid in ("PMC100", "PMC101", "PMC102"):
            writer.writerow([pmcid, f"10.1000/{pmcid}", f"Kept paper {pmcid}", 2020, "J", "cc by", "kept", 2000, 0, ""])
        for pmcid in STAND_INS:
            writer.writerow([pmcid, f"10.9999/{pmcid}", f"Paper {pmcid}", 2024, "J", "cc by", "not_needed", 0, 0, ""])
    lines = "".join(json.dumps(q) + "\n" for q in BASE_QUESTIONS)
    (base / "questions.jsonl").write_text(lines, encoding="utf-8")
    return base


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()
    }


def paper_sentences(text: str) -> set[str]:
    """The sentences of 6 or more words of a paper, outside its heading lines (a heading may be a kept pointer)."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return {s.strip() for line in lines for s in re.split(r"(?<=[.!?])\s+", line) if len(s.split()) >= 6}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The base folder, the data-v2 copy of it, and the fakes.

    data-v2 keeps all 19 gold texts, which the score and the gold extraction read. The base loses the three
    stand-in texts (see the module docstring). promote makes data-v2's gold folder match the base plus the
    promoted papers, so after a promote the three stand-in gold texts are gone from data-v2 too. That is why the
    test reruns the gold steps before the first promote. A real base holds all 19 gold papers.
    """
    base = make_base(tmp_path)
    data = tmp_path / "data-v2"
    shutil.copytree(base, data)
    for paper_id in STAND_INS.values():
        (base / "papers" / "gold" / f"{paper_id}.md").unlink()
    monkeypatch.setattr(collision, "gold_alloy_keys", lambda: set())
    gold_texts = {pid: (data / "papers" / "gold" / f"{pid}.md").read_text(encoding="utf-8") for pid in gold_paper_ids()}
    # The fetch returns the pmcid, and the converter turns it into the stand-in's gold text.
    monkeypatch.setattr(pool, "jats_to_markdown", lambda pmcid: gold_texts[STAND_INS[pmcid]])
    opus = FakeOpus({text: expert_annotation(paper_id) for paper_id, text in gold_texts.items()})
    monkeypatch.setattr(anthropic, "Anthropic", lambda *args, **kwargs: opus)
    return SimpleNamespace(base=base, data=data, tmp=tmp_path, opus=opus)


def test_the_whole_silver_pipeline_runs_offline_and_promote_is_stable(world, monkeypatch, capsys):
    base, data = world.base, world.data
    base_questions = (base / "questions.jsonl").read_bytes()

    counts = pool.fetch_pool(pool.pool_candidates(data / "distractors.csv"), lambda pmcid: pmcid, data)
    assert counts == {"fetched": 3}

    score.main(["--data", str(data), "--budget-usd", "5"], client=FakeHaiku())
    scores = {line["paper_id"]: line for line in read_jsonl(silver_path(data, score.SCORES_FILE))}
    assert all(scores[pmcid]["rule"] is None and scores[pmcid]["total"] == 10 for pmcid in STAND_INS)

    extract.main(["--data", str(data), "--gold", "--budget-usd", "100"])
    calibrate.main(["--data", str(data), "--out", str(world.tmp / "results" / "silver-calibration.md")])
    calibration = json.loads(silver_path(data, extract.CALIBRATION_FILE).read_text(encoding="utf-8"))
    assert calibration["passed"] is True and calibration["n_incomplete"] == 0
    assert "PASS" in capsys.readouterr().out
    assert extract.calibration_problem(data) is None

    # The answer gate opens the candidates: its questions are built from the gold extractions, checked by fake GPT
    # runners that answer each question's gold value and confirm it, and compared with the experts' rows. Here the
    # extractions are the experts' own annotations, so every comparable answer agrees.
    assert "missing" in extract.answer_gate_problem(data)
    # A fake model words every gate question as its own template, so every question counts as worded.
    from alloy_rag.wording import Wording, build_prompt

    template_of = {build_prompt(r): r["question"] for r in gate.build_gate_questions(data, "test")}

    class FakeWorder:
        def __init__(self):
            self.messages = self

        def parse(self, **request):
            prompt = request["messages"][0]["content"]
            usage = SimpleNamespace(input_tokens=1000, output_tokens=0)
            return SimpleNamespace(
                usage=usage, stop_reason="end_turn", parsed_output=Wording(question=template_of[prompt])
            )

    gate.main(
        ["--data", str(data), "--split", "test", "--build", "--llm", "--budget-usd", "3"], client_factory=FakeWorder
    )
    gate_questions = read_jsonl(gate.questions_path(data, "test"))
    by_text = {q["question"]: q for q in gate_questions}

    def asked(prompt: str) -> dict:
        return next(q for text, q in by_text.items() if f"QUESTION\n========\n{text}" in prompt)

    def blind(prompt: str, schema: dict) -> dict:
        q = asked(prompt)
        if not q["answerable"]:
            return {"value": None, "unit": None, "not_found": True, "where": ""}
        return {"value": q["gold_value"], "unit": q["gold_unit"], "not_found": False, "where": "Table 1"}

    def confirm(prompt: str, schema: dict) -> dict:
        q = asked(prompt)
        return {"reported_exactly": q["answerable"], "sibling_risk": False, "wording_changes_answer": False, "note": ""}

    gate.run_gate_checks(data, "test", blind, confirm, workers=3)
    gate.main(["--data", str(data), "--split", "test", "--report", "--out", str(world.tmp / "gate.md")])
    report = json.loads(silver_path(data, extract.ANSWER_GATE_FILE).read_text(encoding="utf-8"))
    assert report["n_pending"] == 0 and report["comparable"] >= gate.MIN_COMPARABLE, report
    # The experts' own labels never disagree with themselves. The only misses are "unclear": a range whose lower and
    # upper ends lose their statistic in the writer's round trip, so the question cannot say which end it asks.
    assert {d["result"] for d in report["disagreements"]} <= {"unclear"}, report["disagreements"]
    assert report["accuracy"] >= gate.MIN_ACCURACY
    assert report["passed"] is True and extract.answer_gate_problem(data) is None
    capsys.readouterr()

    extract.main(["--data", str(data), "--candidates", "--budget-usd", "60"])
    candidate_lines = [
        line for line in read_jsonl(silver_path(data, extract.EXTRACT_FILE)) if line["kind"] == "candidate"
    ]
    assert sorted(line["paper_id"] for line in candidate_lines) == sorted(STAND_INS)
    assert all(line["stop"] == "submitted" for line in candidate_lines)
    assert world.opus.n_calls == len(gold_paper_ids()) + len(STAND_INS)  # one turn per paper

    questions.main(["--data", str(data)])
    built = read_jsonl(silver_path(data, questions.QUESTIONS_FILE))
    assert built and {q["split"] for q in built} == {"test2"} and min(q["qid"] for q in built) == "q0322"

    # One answerable question of PMC901 fails its check, so it goes to questions_dropped.csv.
    wrong = next(q["qid"] for q in built if q["paper_id"] == "PMC901" and q["answerable"])
    monkeypatch.setattr(check, "codex_runner", fake_codex(data, {wrong}))
    check.main(["--data", str(data), "--workers", "3"])
    check_lines = read_jsonl(silver_path(data, check.CHECK_FILE))
    assert all(line["error"] is None and line["question_sha256"] for line in check_lines)
    # The judge confirms every question, and its lines are kept apart from the check lines.
    confirm = {"reported_exactly": True, "sibling_risk": False, "wording_changes_answer": False, "note": "ok"}
    unanswerable = {**confirm, "reported_exactly": False}
    by_text = {q["question"]: q for q in built}

    def fake_judge(prompt: str, schema: dict) -> dict:
        asked = next(q for text, q in by_text.items() if f"QUESTION\n========\n{text}" in prompt)
        return confirm if asked["answerable"] else unanswerable

    judged = judge.run_judge(data, fake_judge, workers=3)
    assert judged["errors"] == 0 and judged["asked"] > 0

    # A rerun of every step pays nothing: each paid item is finished, and each check line still matches its question.
    calls = world.opus.n_calls
    score.main(["--data", str(data), "--budget-usd", "5"])  # the patched client has no parse, so a call would fail
    extract.main(["--data", str(data), "--gold", "--budget-usd", "100"])
    extract.main(["--data", str(data), "--candidates", "--budget-usd", "60"])
    questions.main(["--data", str(data)])
    assert read_jsonl(silver_path(data, questions.QUESTIONS_FILE)) == built
    assert check.run_checks(data, fake_codex(data, set()))["asked"] == 0
    assert world.opus.n_calls == calls

    first = promote.promote(data, base)
    assert first["promoted"], first["statuses"]
    files = snapshot(data)
    second = promote.promote(data, base)
    assert second["changed"] == [] and snapshot(data) == files
    assert second["promoted"] == first["promoted"]

    # PMC902 studies the alloys that PMC102 studies, so PMC102 left the corpus and is marked in distractors.csv.
    assert "PMC902" in first["promoted"] and first["removed_total"] == 1
    assert sorted(path.name for path in (data / "papers" / "distractors").iterdir()) == ["PMC100.md", "PMC101.md"]
    with (data / "distractors.csv").open(newline="", encoding="utf-8") as f:
        assert {row["pmcid"]: row["status"] for row in csv.DictReader(f)}["PMC102"] == "dropped_collision"

    # After promote, a promoted paper that writes its own kept alloys 5 times studies a promoted alloy, so the plan
    # now marks it skipped_collision. A finished paper is never skipped, so the next candidate run writes no line
    # and calls nothing, and promote stays the same.
    extract_lines = read_jsonl(silver_path(data, extract.EXTRACT_FILE))
    assert extract.SKIPPED_COLLISION_STOP in {e["skip"] for e in extract.candidate_plan(data)}
    extract.main(["--data", str(data), "--candidates", "--budget-usd", "60"])
    assert read_jsonl(silver_path(data, extract.EXTRACT_FILE)) == extract_lines and world.opus.n_calls == calls
    assert promote.promote(data, base)["changed"] == []

    # The old question lines are copied byte for byte, then the kept test2 lines follow.
    corpus_questions = (data / "questions.jsonl").read_bytes()
    assert corpus_questions.startswith(base_questions)
    kept = [json.loads(line) for line in corpus_questions[len(base_questions) :].splitlines()]
    assert kept and {q["split"] for q in kept} == {"test2"} and wrong not in {q["qid"] for q in kept}
    assert {q["paper_id"] for q in kept} == set(first["promoted"])
    for paper_id in first["promoted"]:
        assert (data / "papers" / "gold" / f"{paper_id}.md").read_bytes() == pool.candidate_text(
            data, paper_id
        ).encode()

    # The committed files hold no sentence of any paper, no event description and no "where" of GPT.
    committed = {
        name: (data / name).read_text(encoding="utf-8")
        for name in ("silver_ground_truth.csv", "test2_questions.jsonl", "silver/candidates.csv")
    }
    sentences = set().union(*(paper_sentences(pool.candidate_text(data, pmcid)) for pmcid in STAND_INS))
    assert len(sentences) > 100
    for name, text in committed.items():
        assert not [sentence for sentence in sentences if sentence in text], name
    with (data / "silver_ground_truth.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {row["paper_id"] for row in rows} == set(first["promoted"])
    assert {event["description"] for row in rows for event in json.loads(row["process_events_json"])} <= {""}
    test2 = [json.loads(line) for line in committed["test2_questions.jsonl"].splitlines()]
    assert all("where" not in q["check"] for q in test2)
    assert {q["qid"] for q in test2 if q["kept"]} == {q["qid"] for q in kept}
    dropped = list(csv.DictReader((data / "silver" / "questions_dropped.csv").open(newline="", encoding="utf-8")))
    assert wrong in {row["qid"] for row in dropped}
