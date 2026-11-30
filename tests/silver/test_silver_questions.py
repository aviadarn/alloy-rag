"""Tests for silver step 3, the per-paper test2 questions with stable qids. A fake client stands in for the model."""

import json
from types import SimpleNamespace

import pytest
from litxbench.litxalloy import papers

from alloy_rag import wording
from alloy_rag.questions import gold_paper_text
from alloy_rag.silver import questions as silver_questions
from alloy_rag.silver.extract import ANNOTATION_DIR, EXTRACT_FILE
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path
from alloy_rag.silver.questions import (
    QIDS_FILE,
    WORDING_FILE,
    assign_qids,
    build_silver_questions,
    eligible_papers,
    next_qid_number,
    paper_questions,
    word_silver_questions,
)
from alloy_rag.silver.schema import annotation_from_experiments
from alloy_rag.wording import Wording, build_prompt

# Each silver paper is the writer annotation of a LitXBench paper, renamed to a PMC id. Its text is the gold text.
SOURCES = {
    "PMC1": "doi_10_1038__ncomms10602",  # 18 answerable questions
    "PMC2": "doi_10_1038__s41467_019_08460_2",  # 7 answerable questions
    "PMC3": "doi_10_3390__e21030288",  # 8 answerable questions
    "PMC4": "doi_10_1016__j_proeng_2012_03_043",  # 4 answerable questions: too few to be worded
}
INPUT_TOKENS_PER_CALL = 10_000  # $0.04 per call at $4 per million input tokens


def add_extraction(data_dir, paper_id, ok=True, kind="candidate"):
    """Write what the extraction step leaves for one paper: an extract line, and when ok, the annotation and text."""
    source = SOURCES[paper_id]
    append_jsonl(
        silver_path(data_dir, EXTRACT_FILE),
        {"paper_id": paper_id, "kind": kind, "ok": ok, "stop": "submitted" if ok else "refusal", "cost_usd": 1.0},
    )
    if ok:
        annotation = silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json")
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(json.dumps(annotation_from_experiments(papers[source])), encoding="utf-8")
        text = silver_path(data_dir, f"candidates/{paper_id}.md")
        text.parent.mkdir(parents=True, exist_ok=True)
        text.write_text(gold_paper_text(source), encoding="utf-8")


def end_base_at_q0321(data_dir):
    """Rewrite the fixture's third base line so the base ends at q0321, where the real one ends."""
    path = data_dir / "questions.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    lines[2]["qid"] = "q0321"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


class FakeClient:
    """A model that words every question as its template, and records the prompt of every call."""

    def __init__(self, records):
        self.template_of = {build_prompt(r): r["question"] for r in records}
        self.prompts = []
        self.messages = self

    def parse(self, **request):
        prompt = request["messages"][0]["content"]
        self.prompts.append(prompt)
        usage = SimpleNamespace(input_tokens=INPUT_TOKENS_PER_CALL, output_tokens=0)
        return SimpleNamespace(
            usage=usage, stop_reason="end_turn", parsed_output=Wording(question=self.template_of[prompt])
        )


def test_questions_are_test2_silver_and_numbered_after_q0321(data_v2):
    end_base_at_q0321(data_v2)
    add_extraction(data_v2, "PMC1")
    add_extraction(data_v2, "PMC2")

    records = build_silver_questions(data_v2, seed=0)

    assert {(r["split"], r["labels"], r["wording"]) for r in records} == {("test2", "silver", "template")}
    assert records[0]["qid"] == "q0322" and [r["qid"] for r in records] == sorted(r["qid"] for r in records)
    assert len({r["qid"] for r in records}) == len(records)
    assert {r["paper_id"] for r in records} == {"PMC1", "PMC2"}


def test_a_new_paper_never_renumbers_or_changes_an_earlier_papers_questions(data_v2):
    end_base_at_q0321(data_v2)
    add_extraction(data_v2, "PMC1")
    add_extraction(data_v2, "PMC2")
    first = build_silver_questions(data_v2, seed=0)

    add_extraction(data_v2, "PMC3")
    second = build_silver_questions(data_v2, seed=0)

    assert [r for r in second if r["paper_id"] != "PMC3"] == first
    assert min(r["qid"] for r in second if r["paper_id"] == "PMC3") > max(r["qid"] for r in first)


def test_papers_are_built_in_extraction_order_and_only_when_the_latest_line_is_ok(data_v2):
    end_base_at_q0321(data_v2)
    add_extraction(data_v2, "PMC2")
    add_extraction(data_v2, "PMC1")
    add_extraction(data_v2, "PMC3")
    add_extraction(data_v2, "PMC3", ok=False)  # a later failed line takes the paper out
    add_extraction(data_v2, "PMC4", kind="gold")  # a gold line is not a candidate

    records = build_silver_questions(data_v2, seed=0)

    assert [r["paper_id"] for r in records if r["qid"] == "q0322"] == ["PMC2"]
    assert {r["paper_id"] for r in records} == {"PMC1", "PMC2"}


def test_a_known_key_keeps_its_qid_and_a_new_key_takes_the_next_number(tmp_path):
    registry = tmp_path / "qids.jsonl"
    append_jsonl(registry, {"paper_id": "PMC1", "question": "old question?", "qid": "q0400"})
    records = [
        {"paper_id": "PMC1", "question": "new question?", "qid": ""},
        {"paper_id": "PMC1", "question": "old question?", "qid": ""},
    ]

    assign_qids(records, registry, next_number=401)

    assert [r["qid"] for r in records] == ["q0401", "q0400"]
    assert [line["qid"] for line in read_jsonl(registry)] == ["q0400", "q0401"]
    again = [{"paper_id": "PMC1", "question": "new question?", "qid": ""}]
    assign_qids(again, registry, next_number=999)
    assert again[0]["qid"] == "q0401" and len(read_jsonl(registry)) == 2


def test_two_questions_with_the_same_key_are_an_error(tmp_path):
    records = [{"paper_id": "PMC1", "question": "same?", "qid": ""}] * 2
    with pytest.raises(ValueError, match="same text"):
        assign_qids(records, tmp_path / "qids.jsonl", next_number=1)


def test_the_next_number_follows_the_registry_and_the_non_test2_base_questions(data_v2):
    assert next_qid_number(data_v2) == 4
    end_base_at_q0321(data_v2)
    assert next_qid_number(data_v2) == 322
    with (data_v2 / "questions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"qid": "q0999", "paper_id": "x", "split": "test2"}) + "\n")
    assert next_qid_number(data_v2) == 322  # a test2 line of the base file does not count
    append_jsonl(silver_path(data_v2, QIDS_FILE), {"paper_id": "PMC1", "question": "q?", "qid": "q0330"})
    assert next_qid_number(data_v2) == 331


def test_paper_questions_make_the_drops_of_the_paper_with_its_own_row_ids():
    source = "doi_10_1038__s41598_017_16509_9"
    annotation = annotation_from_experiments(papers[source])

    records, dropped = paper_questions("PMC9", annotation, gold_paper_text(source), seed=0)

    assert {r["paper_id"] for r in records} == {"PMC9"} and {r["split"] for r in records} == {"test2"}
    assert len(dropped) == 4 and {d["paper_id"] for d in dropped} == {"PMC9"}
    assert set(dropped[0]) == set(silver_questions.DROPPED_COLUMNS)
    assert all(0 <= d["row_id"] < 10 for d in dropped)


def test_a_paper_with_fewer_than_5_answerable_questions_is_not_worded(data_v2):
    for paper_id in SOURCES:
        add_extraction(data_v2, paper_id)
    records = build_silver_questions(data_v2, seed=0)
    assert eligible_papers(records) == {"PMC1", "PMC2", "PMC3"}
    small = [r for r in records if r["paper_id"] == "PMC4"]
    assert small and sum(r["answerable"] for r in small) == 4
    client = FakeClient(records)

    result = word_silver_questions(client, records, data_v2, budget_usd=100.0)

    asked = {prompt for prompt in client.prompts}
    assert not asked & {build_prompt(r) for r in small}
    assert {r["wording"] for r in small} == {"template"}
    assert {r["wording"] for r in records if r["paper_id"] != "PMC4"} == {"llm"}
    assert result["papers_worded"] == 3 and result["stopped"] == ""


def test_wording_reuses_progress_and_stops_at_the_budget(data_v2):
    for paper_id in ("PMC1", "PMC2", "PMC3"):
        add_extraction(data_v2, paper_id)
    records = build_silver_questions(data_v2, seed=0)
    n_first = len([r for r in records if r["paper_id"] == "PMC1"])
    client = FakeClient(records)

    # PMC1 costs about $0.04 per question, so the budget of $0.10 is reached after it.
    result = word_silver_questions(client, records, data_v2, budget_usd=0.10)

    assert result["stopped"] == "budget" and result["papers_worded"] == 1
    assert len(client.prompts) == n_first
    assert {r["wording"] for r in records if r["paper_id"] == "PMC1"} == {"llm"}
    assert {r["wording"] for r in records if r["paper_id"] != "PMC1"} == {"template"}
    spent = result["total_usd"]
    assert spent == pytest.approx(0.04 * n_first) and result["this_run_usd"] == spent

    # A second run counts the saved usage, so the same budget stops it at once, and the saved wordings come back.
    fresh = build_silver_questions(data_v2, seed=0)
    again = word_silver_questions(client, fresh, data_v2, budget_usd=0.10)
    assert again["papers_worded"] == 0 and again["this_run_usd"] == 0 and len(client.prompts) == n_first
    assert {r["wording"] for r in fresh if r["paper_id"] == "PMC1"} == {"llm"}

    # With more budget, only the other papers are paid for. PMC1 is never asked again.
    more = word_silver_questions(client, fresh, data_v2, budget_usd=100.0)
    assert more["papers_worded"] == 3 and more["stopped"] == ""
    assert len(client.prompts) == len(records)
    assert len(read_jsonl(silver_path(data_v2, WORDING_FILE))) == len(records)


def test_limit_is_the_most_papers_worded_in_one_run(data_v2):
    for paper_id in ("PMC1", "PMC2"):
        add_extraction(data_v2, paper_id)
    records = build_silver_questions(data_v2, seed=0)
    client = FakeClient(records)

    result = word_silver_questions(client, records, data_v2, budget_usd=100.0, limit=1)

    assert result["stopped"] == "limit" and result["papers_worded"] == 1


def test_offline_run_builds_no_client(data_v2, monkeypatch, capsys):
    end_base_at_q0321(data_v2)
    add_extraction(data_v2, "PMC1")
    # Saved wordings from an earlier paid run: one question was worded, the file also holds its usage.
    records = build_silver_questions(data_v2, seed=0)
    saved = {
        "qid": records[0]["qid"],
        "template": records[0]["question"],
        "question": "Worded by the model?",
        "wording": "llm",
        "wording_note": "",
        "usage": {"calls": 1, "failed_calls": 0, "input_tokens": 1000, "output_tokens": 100},
    }
    append_jsonl(silver_path(data_v2, WORDING_FILE), saved)

    def no_client(*args, **kwargs):
        raise AssertionError("no client may be built without --llm")

    monkeypatch.setattr(silver_questions.anthropic, "Anthropic", no_client)
    silver_questions.main(["--data", str(data_v2)])

    out = capsys.readouterr().out
    assert "1 reused" in out and "PMC1" in out and "recorded wording cost" in out
    written = read_jsonl(silver_path(data_v2, "questions.jsonl"))
    assert [r["question"] for r in written if r["qid"] == saved["qid"]] == ["Worded by the model?"]
    assert (silver_path(data_v2, "questions_build_dropped.csv")).exists()
    cost = json.loads(silver_path(data_v2, "cost_questions.json").read_text(encoding="utf-8"))
    assert cost["cost"]["est_usd"] == wording.cost_summary([saved["usage"]])["est_usd"]


def test_llm_needs_a_budget_and_a_limit_needs_llm(data_v2):
    with pytest.raises(SystemExit):
        silver_questions.main(["--data", str(data_v2), "--llm"])
    with pytest.raises(SystemExit):
        silver_questions.main(["--data", str(data_v2), "--limit", "2"])


def test_llm_run_uses_the_client_built_in_main_and_prints_the_cost_line(data_v2, monkeypatch, capsys):
    add_extraction(data_v2, "PMC2")
    built = []

    def fake_anthropic():
        built.append(1)
        return FakeClient(build_silver_questions(data_v2, seed=0))

    monkeypatch.setattr(silver_questions.anthropic, "Anthropic", fake_anthropic)
    silver_questions.main(["--data", str(data_v2), "--llm", "--budget-usd", "5"])

    assert built == [1]
    assert "budget $5.00" in capsys.readouterr().out


# --- Row ids for the answer gate (silver answer gate, Task 1) ---

SHIFT_SOURCES = (
    "doi_10_3390__e21020114",
    "doi_10_3390__e21010015",
    "doi_10_3390__e21020169",
    "doi_10_3390__ma12071136",
    "doi_10_1038__s41598_019_43329_w",
)


def test_the_default_question_build_carries_no_row_ids():
    from alloy_rag.data.ground_truth import build_ground_truth
    from alloy_rag.questions import build_question_records

    records, _ = build_question_records(build_ground_truth(), seed=0)

    assert not any("row_id" in r or "shifted_process_events_json" in r for r in records)


def test_silver_records_point_at_their_rows_and_shifts_carry_their_new_events():
    from alloy_rag.silver.schema import silver_rows

    shifts = 0
    for source in SHIFT_SOURCES:
        annotation = annotation_from_experiments(papers[source])
        records, _ = paper_questions("PMC9", annotation, gold_paper_text(source), seed=0)
        rows = silver_rows("PMC9", annotation)
        for record in records:
            row = rows[record["row_id"]]
            assert row.material_id == record["material_id"]
            if record["answerable"]:
                assert (row.property, row.value_num) == (record["property"], record["gold_value"])
            if record.get("unanswerable_kind") == "temperature_shift":
                shifts += 1
                old = json.loads(row.process_events_json)
                new = json.loads(record["shifted_process_events_json"])
                changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
                # Only temperatures move, all from one old value to one new value.
                assert changed and all({k for k in a if a[k] != b[k]} == {"temperature"} for a, b in changed)
                assert (
                    len({a["temperature"] for a, _ in changed}) == 1
                    and len({b["temperature"] for _, b in changed}) == 1
                )
            else:
                assert "shifted_process_events_json" not in record
    assert shifts > 0


def test_assign_qids_takes_a_prefix(tmp_path):
    records = [{"paper_id": "P", "question": "a"}, {"paper_id": "P", "question": "b"}]

    assign_qids(records, tmp_path / "qids.jsonl", 1, prefix="g")

    assert [r["qid"] for r in records] == ["g0001", "g0002"]
    assert [line["qid"] for line in read_jsonl(tmp_path / "qids.jsonl")] == ["g0001", "g0002"]


def test_wording_can_save_its_progress_in_another_file(data_v2, tmp_path):
    add_extraction(data_v2, "PMC1")
    records = build_silver_questions(data_v2, seed=0)
    progress = tmp_path / "gate" / "wording_progress.jsonl"

    result = word_silver_questions(FakeClient(records), records, data_v2, budget_usd=100.0, progress=progress)

    assert result["papers_worded"] == 1
    assert len(read_jsonl(progress)) == len(records)
    assert not silver_path(data_v2, WORDING_FILE).exists()
