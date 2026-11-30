"""Tests of silver step 5, promote. The promote_world fixture writes every record file that the earlier steps leave."""

import csv
import hashlib
import json
import re
import shutil
from dataclasses import fields, replace
from pathlib import Path

import pytest

from alloy_rag.chunking import load_corpus
from alloy_rag.data.compositions import composition_key
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.data.ground_truth import GroundTruthRow, classify_source
from alloy_rag.silver import collision
from alloy_rag.silver.check import CHECK_FILE
from alloy_rag.silver.extract import ANNOTATION_DIR, EXTRACT_FILE, SKIPPED_COLLISION_STOP, SKIPPED_STOP
from alloy_rag.silver.judge import JUDGE_FILE
from alloy_rag.silver.ledger import append_jsonl, read_jsonl, silver_path
from alloy_rag.silver.pool import CANDIDATE_DIR, POOL_FILE
from alloy_rag.silver.promote import (
    MIN_ANSWERABLE_PASSED,
    PAPER_PASS_SHARE,
    PROMOTED_FILE,
    TARGET,
    CopiedTextError,
    decide,
    main,
    paper_headings,
    paper_verdict,
    promote,
    text_free_question,
    text_free_row,
)
from alloy_rag.silver.questions import QUESTIONS_FILE
from alloy_rag.silver.schema import silver_rows
from alloy_rag.silver.score import SCORES_FILE
from alloy_rag.splits import SILVER_NOTE

# The alloy of each candidate that has an annotation. None of them is a LitXBench gold alloy.
ALLOY = {
    "PMC900": "Mo0.5NbTaW",  # the plain passing paper
    "PMC901": "Hf0.5NbTaTiZr",  # the distractor PMC101 studies it
    "PMC902": "Cr0.5MoNbTi",  # the distractor PMC102 studies it
    "PMC903": "Al0.3NbTaZr",  # 7 of its 10 questions pass
    "PMC904": "V0.5NbTaTi",  # one question has only an error line
    "PMC905": "NbTaTiZr0.5",  # its text studies the alloy of PMC900
    "PMC911": "CrNbTiZr0.5",  # only 4 answerable questions
}
# (answerable, unanswerable, failed): the last `failed` answerable questions of the paper fail their check.
PLAN = {
    "PMC900": (6, 1, 0),
    "PMC901": (6, 1, 0),
    "PMC902": (6, 1, 0),
    "PMC903": (9, 1, 3),
    "PMC904": (6, 1, 0),
    "PMC905": (6, 1, 0),
    "PMC911": (4, 0, 0),
}
# The order of the candidate lines in extract.jsonl. PMC906 was refused and PMC907 was skipped as too costly.
EXTRACTION_ORDER = ["PMC900", "PMC901", "PMC902", "PMC903", "PMC904", "PMC905", "PMC906", "PMC907", "PMC911"]
# PMC908 fails a free rule, PMC909 scores under the gold threshold, PMC910 passes but is not extracted yet.
POOL = [*EXTRACTION_ORDER, "PMC908", "PMC909", "PMC910"]
GOLD_TOTAL = 7

# Sentences of every candidate text. The annotations and the check copy them, the committed files must not.
QUOTE = "The yield strength of the alloy reached 1250 MPa after the final heat treatment."
DESCRIPTION = "The ingots were flipped and remelted five times to make them homogeneous."
# Sources that look like pointers to classify_source but carry paper text (ruling R19). NUMBER_QUOTE is a part of
# QUOTE that starts with a number, so classify_source calls it a section.
NUMBER_QUOTE = "1250 MPa after the final heat treatment"
TABLE_QUOTE = "Table 2 shows that the alloy reached 400 MPa after annealing at 900 C for 2 h and then fractured"
FIGURE_QUOTE = "Fig. 5 The yield strength increases with the Al content"
# Two headings of every candidate text. The long one has 10 words, so it holds 8-word runs of the paper.
SECTION = "3.2. Mechanical Properties"
LONG_SECTION = "3.1. Microstructure of the as-cast and annealed alloys"
WHERE = f"Results section: {QUOTE}"


def paper_text(alloy: str, extra: str = "") -> str:
    """A candidate text that names its alloy three times, so it studies no alloy (that needs 5 mentions)."""
    return (
        f"# A study of {alloy}\n\n## {LONG_SECTION}\n\nWe made {alloy} by arc melting. {DESCRIPTION}\n\n"
        f"## {SECTION}\n\n{QUOTE} {TABLE_QUOTE}.\n\n{FIGURE_QUOTE}.\n\n"
        f"| Alloy | Yield strength (MPa) |\n| --- | --- |\n| {alloy} | 1250 |\n\n{extra}"
    )


def annotation(alloy: str) -> dict:
    """One material with a described process and six values, one for each kind of source the rule handles."""
    event = {"temperature": None, "temperature_unit": None, "duration": None, "duration_unit": None}
    measurement = {
        "qualifier": "EXACT",
        "unit": "MPa",
        "test_temperature": 23,
        "test_temperature_unit": "degC",
        "statistic": None,
        "percentile": None,
        "measurement_group": None,
    }
    return {
        "materials": [
            {
                "name": "annealed",
                "composition": alloy,
                "allow_unbalanced_composition": False,
                "process": [
                    {**event, "kind": "ArcMelting", "description": DESCRIPTION},
                    {**event, "kind": "AsCast", "description": None},
                    {
                        **event,
                        "kind": "Annealing",
                        "temperature": 1000,
                        "temperature_unit": "degC",
                        "duration": 2,
                        "duration_unit": "hour",
                        "description": QUOTE,
                    },
                ],
                "measurements": [
                    {**measurement, "property": "yield_strength_tension", "value": 1250, "source": QUOTE},
                    {**measurement, "property": "yield_strength_compression", "value": 1500, "source": "Table 1"},
                    {**measurement, "property": "ultimate_tensile_strength", "value": 1400, "source": LONG_SECTION},
                    {**measurement, "property": "fracture_strength_tension", "value": 1250, "source": NUMBER_QUOTE},
                    {**measurement, "property": "ultimate_compressive_strength", "value": 400, "source": TABLE_QUOTE},
                    {**measurement, "property": "fracture_strength_compression", "value": 900, "source": FIGURE_QUOTE},
                ],
            }
        ]
    }


def question(qid: str, paper_id: str, answerable: bool, source: str) -> dict:
    """A test2 record with the fields of a real one. Its alloy is the paper's alloy."""
    alloy = ALLOY[paper_id]
    source_type = classify_source(source) if source else ""
    record = {
        "qid": qid,
        "paper_id": paper_id,
        "material_id": f"{paper_id}#m0",
        "question": f"What is the tensile yield strength of {alloy} after arc melting ({qid})?",
        "property": "yield_strength_tension" if answerable else "vickers_hardness",
        "gold_value": 1250.0 if answerable else None,
        "gold_unit": "megapascal" if answerable else "HV",
        "qualifier": "EXACT" if answerable else "",
        "sibling_values": [{"value": 1500.0, "unit": "megapascal", "process_text": "arc melting", "conditions": ""}],
        "source": source,
        "source_type": source_type,
        "figure_only": False,
        "answerable": answerable,
        "split": "test2",
        "composition": alloy,
        "composition_formula": alloy,
        "alloy_name_source": "exact",
        "process_text": "arc melting",
        "conditions": "",
        "wording": "template",
        "wording_note": "",
        "unanswerable_kind": "" if answerable else "property_swap",
        "distractor_alloy_mentions": None,
        "labels": "silver",
    }
    return record


def check_line(q: dict, passed: bool = True, error: str | None = None) -> dict:
    """A check line. A passing answerable question got the gold value; a failing one got 900 MPa."""
    line = {
        "qid": q["qid"],
        "paper_id": q["paper_id"],
        "question_sha256": hashlib.sha256(q["question"].encode("utf-8")).hexdigest(),
        "answerable": q["answerable"],
        "gold_value": q["gold_value"],
        "gold_unit": q["gold_unit"],
        "qualifier": q["qualifier"],
        "value": None,
        "unit": None,
        "not_found": None,
        "where": None,
        "passed": None,
        "reason": None,
        "seconds": 1.0,
        "error": error,
    }
    if error is not None:
        return line
    if not q["answerable"]:
        return line | {"not_found": True, "where": "", "passed": passed, "reason": "GPT found no value"}
    value = 1250 if passed else 900
    reason = "matches the gold value" if passed else "GPT answered 900 megapascal; gold 1250 megapascal"
    return line | {
        "value": value,
        "unit": "MPa",
        "not_found": False,
        "where": WHERE,
        "passed": passed,
        "reason": reason,
    }


def judge_line(q: dict, passed: bool = True) -> dict:
    """A judge line: a passing one confirms the gold value, a failing one sees a sibling value."""
    reason = "the judge confirmed the value" if passed else "a reader could reach a sibling value"
    return check_line(q) | {"passed": passed, "reason": reason}


def add_distractor(folder: Path, pmcid: str, text: str, gold_mentions_max: int = 0) -> None:
    """Add a kept distractor: its text in papers/distractors and its row at the end of distractors.csv."""
    (folder / "papers" / "distractors" / f"{pmcid}.md").write_text(text, encoding="utf-8")
    with (folder / "distractors.csv").open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([pmcid, f"10.1000/{pmcid}", f"Kept paper {pmcid}", 2020, "Journal", "cc-by", "kept",
                                2000, gold_mentions_max, ""])  # fmt: skip


@pytest.fixture
def promote_world(data_v2: Path) -> tuple[Path, Path]:
    """A data-v2 folder with the record files of twelve candidates, and the untouched base folder it was copied from.

    The base distractors: PMC100 names the alloy of PMC900 twice, PMC101 studies the alloy of PMC901 and names the
    alloy of PMC900 once, and PMC102 studies the alloy of PMC902. With the default limits PMC900, PMC901 and PMC902
    are promoted, and PMC101 and PMC102 leave the corpus.
    """
    distractors = data_v2 / "papers" / "distractors"
    with (distractors / "PMC100.md").open("a", encoding="utf-8") as f:
        f.write("Our reference alloy is Mo0.5NbTaW. " * 2 + "\n")
    with (distractors / "PMC101.md").open("a", encoding="utf-8") as f:
        f.write("We also cast Hf0.5NbTaTiZr. " * 6 + "It is close to Mo0.5NbTaW.\n")
    add_distractor(data_v2, "PMC102", "# Kept paper three\n\n" + "We also cast Cr0.5MoNbTi. " * 5 + "\n", 9)
    base = data_v2.parent / "base"
    shutil.copytree(data_v2, base)
    shutil.rmtree(base / "silver")

    for pmcid in POOL:
        extra = "We compare it with Mo0.5NbTaW. " * 5 if pmcid == "PMC905" else ""
        text = paper_text(ALLOY.get(pmcid, "Ti0.5NbTaZr"), extra)
        path = silver_path(data_v2, f"{CANDIDATE_DIR}/{pmcid}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        pool_line = {"pmcid": pmcid, "doi": f"10.2000/{pmcid}", "title": f"Paper {pmcid}", "year": 2024,
                     "journal": "Journal", "license": "cc by", "origin": "distractors_not_needed",
                     "status": "fetched", "n_words": len(text.split()), "error": ""}  # fmt: skip
        append_jsonl(silver_path(data_v2, POOL_FILE), pool_line)

    score = {"rule": None, "stop_reason": "end_turn", "error": None, "cost_usd": 0.01}
    for paper_id in gold_paper_ids():
        # The lowest gold total is the threshold, so the threshold is GOLD_TOTAL.
        total = GOLD_TOTAL if paper_id == gold_paper_ids()[0] else 9
        append_jsonl(silver_path(data_v2, SCORES_FILE), {**score, "paper_id": paper_id, "kind": "gold", "total": total})
    for pmcid in POOL:
        line = {**score, "paper_id": pmcid, "kind": "candidate", "total": 8}
        if pmcid == "PMC908":
            line |= {"rule": "too short: 900 words", "stop_reason": None, "total": None, "cost_usd": 0.0}
        if pmcid == "PMC909":
            line["total"] = GOLD_TOTAL - 2
        append_jsonl(silver_path(data_v2, SCORES_FILE), line)

    for pmcid in EXTRACTION_ORDER:
        line = {"paper_id": pmcid, "kind": "candidate", "ok": True, "stop": "submitted", "cost_usd": 1.0, "error": None}
        if pmcid == "PMC906":
            line |= {"ok": False, "stop": "refusal"}
        if pmcid == "PMC907":
            line = {"paper_id": pmcid, "kind": "candidate", "ok": False, "stop": SKIPPED_STOP, "cost_usd": 0.0,
                    "removed_estimate": 19}  # fmt: skip
        append_jsonl(silver_path(data_v2, EXTRACT_FILE), line)
        if line["ok"]:
            path = silver_path(data_v2, f"{ANNOTATION_DIR}/{pmcid}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(annotation(ALLOY[pmcid])), encoding="utf-8")

    number = 322
    for pmcid, (n_answerable, n_unanswerable, n_failed) in PLAN.items():
        records = []
        for i in range(n_answerable + n_unanswerable):
            answerable = i < n_answerable
            sources = [QUOTE, SECTION, NUMBER_QUOTE, TABLE_QUOTE]
            source = (sources[i] if i < len(sources) else "Table 1") if answerable else ""
            records.append(question(f"q{number:04d}", pmcid, answerable, source))
            number += 1
        for record in records:
            append_jsonl(silver_path(data_v2, QUESTIONS_FILE), record)
        if pmcid == "PMC911":
            continue  # fewer than 5 answerable questions are never checked
        for i, record in enumerate(records):
            failed = n_answerable - n_failed <= i < n_answerable
            if pmcid == "PMC904" and i == len(records) - 1:
                append_jsonl(silver_path(data_v2, CHECK_FILE), check_line(record, error="CheckError: codex timed out"))
                continue
            append_jsonl(silver_path(data_v2, CHECK_FILE), check_line(record, passed=not failed))
            # The judge confirms every question; a test that needs a judge failure appends one.
            append_jsonl(silver_path(data_v2, JUDGE_FILE), judge_line(record))
    return data_v2, base


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()
    }


def mtimes(folder: Path) -> dict[str, int]:
    return {
        path.relative_to(folder).as_posix(): path.stat().st_mtime_ns for path in folder.rglob("*") if path.is_file()
    }


def statuses(decision: dict) -> dict[str, str]:
    return {pmcid: entry["status"] for pmcid, entry in decision["candidates"].items()}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def silver_questions(data_dir: Path, paper_id: str) -> list[dict]:
    return [q for q in read_jsonl(silver_path(data_dir, QUESTIONS_FILE)) if q["paper_id"] == paper_id]


def fail_checks(data_dir: Path, paper_id: str, n: int) -> None:
    """Append failing check lines for the first n answerable questions of a paper. A later finished line wins."""
    answerable = [q for q in silver_questions(data_dir, paper_id) if q["answerable"]]
    for q in answerable[:n]:
        append_jsonl(silver_path(data_dir, CHECK_FILE), check_line(q, passed=False))


# --- paper_verdict ---


def verdict_case(n_answerable: int, n_unanswerable: int, failing: set[int], errored: set[int] = frozenset()):
    """Questions 0, 1, ... with the answerable ones first. Those in failing fail; those in errored have an error."""
    questions, checks = [], {}
    for i in range(n_answerable + n_unanswerable):
        q = {"qid": f"q{i:04d}", "paper_id": "PMC1", "answerable": i < n_answerable}
        questions.append(q)
        if i in errored:
            checks[q["qid"]] = {"qid": q["qid"], "passed": None, "reason": None, "error": "CheckError: exit 1"}
        else:
            checks[q["qid"]] = {"qid": q["qid"], "passed": i not in failing, "reason": f"reason {i}", "error": None}
    return questions, checks


def test_the_pass_rules_are_the_spec_values():
    assert (PAPER_PASS_SHARE, MIN_ANSWERABLE_PASSED, TARGET, PROMOTED_FILE) == (0.80, 5, 20, "promoted.json")


def test_a_paper_passes_with_80_percent_and_5_answerable():
    questions, checks = verdict_case(5, 1, failing={5})
    verdict = paper_verdict(questions, checks)
    assert verdict["status"] == "pass"
    assert verdict["kept"] == ["q0000", "q0001", "q0002", "q0003", "q0004"]
    assert verdict["dropped"] == [{"qid": "q0005", "reason": "reason 5"}]


def test_four_passing_answerable_questions_are_not_enough():
    # Every question passes (100 %), but only 4 of them are answerable.
    questions, checks = verdict_case(4, 1, failing=set())
    verdict = paper_verdict(questions, checks)
    assert verdict["status"] == "fail" and verdict["kept"] == []
    assert "4 answerable" in verdict["reason"]


def test_seven_of_ten_is_under_80_percent():
    questions, checks = verdict_case(10, 0, failing={7, 8, 9})
    verdict = paper_verdict(questions, checks)
    assert verdict["status"] == "fail" and verdict["kept"] == []
    assert "7 of 10" in verdict["reason"]
    # A failed paper drops every question: the failing ones with their check reason, the others with the paper's.
    assert [d["qid"] for d in verdict["dropped"]] == [q["qid"] for q in questions]
    assert verdict["dropped"][9]["reason"] == "reason 9"
    assert verdict["dropped"][0]["reason"].startswith("the paper failed the check")
    # 8 of 10 is exactly 80 %, which passes.
    questions, checks = verdict_case(10, 0, failing={8, 9})
    assert paper_verdict(questions, checks)["status"] == "pass"


def test_an_unfinished_check_keeps_the_paper_pending():
    questions, checks = verdict_case(6, 1, failing={0}, errored={3})
    verdict = paper_verdict(questions, checks)
    assert verdict == {"status": "pending", "reason": verdict["reason"], "kept": [], "dropped": []}
    assert "1 of 7" in verdict["reason"]
    # A question with no check line at all also keeps the paper pending.
    questions, checks = verdict_case(6, 1, failing=set())
    del checks["q0002"]
    assert paper_verdict(questions, checks)["status"] == "pending"


# --- decide ---


def test_every_candidate_gets_its_status(promote_world):
    data_v2, base = promote_world
    decision = decide(data_v2, base)
    assert statuses(decision) == {
        "PMC900": "promoted",
        "PMC901": "promoted",
        "PMC902": "promoted",
        "PMC903": "dropped_check",  # 7 of 10 questions passed
        "PMC904": "pending",  # a Codex error is never a failed question
        "PMC905": "dropped_collision",
        "PMC906": "dropped_extract",
        "PMC907": "dropped_collision_cost",
        "PMC911": "dropped_check",  # only 4 answerable questions
        "PMC908": "dropped_quality",
        "PMC909": "dropped_quality",
        "PMC910": "pending",
    }
    reasons = {pmcid: entry["reason"] for pmcid, entry in decision["candidates"].items()}
    assert reasons["PMC907"] == "skipped before extraction: it would remove 19 distractors"
    assert reasons["PMC908"] == "too short: 900 words"
    assert reasons["PMC909"] == f"rubric total {GOLD_TOTAL - 2} is under the gold threshold {GOLD_TOTAL}"
    assert "refusal" in reasons["PMC906"] and "not extracted yet" in reasons["PMC910"]
    assert "4 answerable" in reasons["PMC911"] and "7 of 10" in reasons["PMC903"]
    assert [entry["paper_id"] for entry in decision["promoted"]] == ["PMC900", "PMC901", "PMC902"]
    assert decision["promoted"][1] == {"paper_id": "PMC901", "alloys": [composition_key(ALLOY["PMC901"])],
                                       "removed": {"PMC101": 6}}  # fmt: skip
    assert decision["removed_total"] == 2


def test_a_paper_that_studies_an_earlier_promoted_alloy_is_a_collision(promote_world):
    data_v2, base = promote_world
    entry = decide(data_v2, base)["candidates"]["PMC905"]
    key = composition_key(ALLOY["PMC900"])
    assert entry["status"] == "dropped_collision"
    assert entry["reason"] == f"it studies the alloy {key} of the promoted paper PMC900 (5 mentions)"
    # When PMC900 is not promoted, its alloy is free again, so PMC905 is promoted.
    fail_checks(data_v2, "PMC900", 3)
    assert statuses(decide(data_v2, base))["PMC905"] == "promoted"


def test_a_paper_whose_alloy_a_gold_or_promoted_paper_studies_is_a_collision(promote_world):
    data_v2, base = promote_world
    # The promoted paper PMC900 now writes the alloy of PMC901 five times.
    path = silver_path(data_v2, f"{CANDIDATE_DIR}/PMC900.md")
    path.write_text(path.read_text(encoding="utf-8") + "Hf0.5NbTaTiZr. " * 5, encoding="utf-8")
    entry = decide(data_v2, base)["candidates"]["PMC901"]
    key = composition_key(ALLOY["PMC901"])
    assert entry == entry | {"status": "dropped_collision"}
    assert entry["reason"] == f"the promoted paper PMC900 studies its alloy {key} (5 mentions)"
    # A LitXBench gold paper of the base that studies the alloy of PMC902 stops PMC902 too.
    gold = base / "papers" / "gold" / f"{gold_paper_ids()[0]}.md"
    gold.write_text(gold.read_text(encoding="utf-8") + "Cr0.5MoNbTi " * 5, encoding="utf-8")
    entry = decide(data_v2, base)["candidates"]["PMC902"]
    assert entry["status"] == "dropped_collision"
    assert entry["reason"].startswith(f"the gold paper {gold_paper_ids()[0]} studies its alloy")


def test_more_than_5_removed_distractors_is_too_costly(promote_world):
    data_v2, base = promote_world
    # Five more base distractors study the alloy of PMC901, so it would remove 6 (with PMC101), more than 5.
    for n in range(5):
        add_distractor(base, f"PMC30{n}", "We also cast Hf0.5NbTaTiZr. " * 5)
    decision = decide(data_v2, base)
    entry = decision["candidates"]["PMC901"]
    assert entry["status"] == "dropped_collision_cost"
    assert entry["reason"] == "it would remove 6 distractors, more than 5"
    assert entry["removed_estimate"] == 6
    assert statuses(decision)["PMC902"] == "promoted" and decision["removed_total"] == 1


def test_a_distractor_removed_by_an_earlier_paper_is_not_counted_again(promote_world):
    data_v2, base = promote_world
    # PMC102 now studies the alloy of PMC901 too, so PMC901 removes it, before PMC902 comes.
    path = base / "papers" / "distractors" / "PMC102.md"
    path.write_text(path.read_text(encoding="utf-8") + "We also cast Hf0.5NbTaTiZr. " * 5, encoding="utf-8")
    decision = decide(data_v2, base)
    assert decision["promoted"][1]["removed"] == {"PMC101": 6, "PMC102": 5}
    assert decision["promoted"][2] == decision["promoted"][2] | {"paper_id": "PMC902", "removed": {}}
    assert decision["candidates"]["PMC902"]["removed_estimate"] == 0
    assert decision["removed_total"] == 2


def test_the_total_removal_cap(promote_world, monkeypatch):
    data_v2, base = promote_world
    monkeypatch.setattr(collision, "MAX_REMOVED_TOTAL", 1)
    decision = decide(data_v2, base)
    # PMC901 removes PMC101, and the total is then at the cap of 1, so PMC902 may not remove PMC102.
    assert statuses(decision)["PMC901"] == "promoted"
    entry = decision["candidates"]["PMC902"]
    assert entry["status"] == "dropped_collision_cost"
    assert entry["reason"] == "it would remove 1 more distractor, and 2 in total is more than 1"
    assert decision["removed_total"] == 1


def test_the_target_leaves_later_passing_papers_not_needed(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base, target=1)
    decision = decide(data_v2, base, target=1)
    found = statuses(decision)
    assert (found["PMC900"], found["PMC901"], found["PMC902"]) == ("promoted", "not_needed", "not_needed")
    assert found["PMC905"] == "dropped_collision"  # the collision rule comes before the target
    assert sorted(p.name for p in (data_v2 / "papers" / "distractors").iterdir()) == [
        "PMC100.md", "PMC101.md", "PMC102.md"
    ]  # fmt: skip
    assert json.loads(silver_path(data_v2, PROMOTED_FILE).read_text())["target"] == 1
    # With no distractor removed, every row is written again byte for byte.
    assert (data_v2 / "distractors.csv").read_bytes() == (base / "distractors.csv").read_bytes()


def test_a_skip_line_is_not_final_and_the_latest_extract_line_counts(promote_world):
    data_v2, base = promote_world
    extract_path = silver_path(data_v2, EXTRACT_FILE)
    key = composition_key("Ti0.5NbTaZr")
    # PMC910 passed the score; a later extract run found that it studies an alloy of a promoted paper.
    append_jsonl(extract_path, {"paper_id": "PMC910", "kind": "candidate", "ok": False, "stop": SKIPPED_COLLISION_STOP,
                                "cost_usd": 0.0, "removed_estimate": 0, "studies_promoted": [key, 6]})  # fmt: skip
    # PMC907 was skipped as too costly, and a later run extracted it, because its estimate had dropped.
    append_jsonl(extract_path, {"paper_id": "PMC907", "kind": "candidate", "ok": False, "stop": "refusal",
                                "cost_usd": 1.0, "error": None})  # fmt: skip
    entries = decide(data_v2, base)["candidates"]
    assert (entries["PMC910"]["status"], entries["PMC910"]["reason"]) == (
        "dropped_collision", f"skipped before extraction: it studies the promoted alloy {key} (6 mentions)"
    )  # fmt: skip
    assert entries["PMC910"]["removed_estimate"] == 0
    assert (entries["PMC907"]["status"], entries["PMC907"]["removed_estimate"]) == ("dropped_extract", "")


def test_the_extraction_order_skips_the_skip_lines(promote_world):
    data_v2, base = promote_world
    # PMC902 was skipped before any other candidate ran, and extracted after the others. Its place in the order is
    # that of its extraction, so it is still the last of the three promoted papers.
    extract_path = silver_path(data_v2, EXTRACT_FILE)
    lines = read_jsonl(extract_path)
    skip = {"paper_id": "PMC902", "kind": "candidate", "ok": False, "stop": SKIPPED_STOP, "cost_usd": 0.0,
            "removed_estimate": 6}  # fmt: skip
    extract_path.write_text("".join(json.dumps(line) + "\n" for line in [skip, *lines]), encoding="utf-8")
    decision = decide(data_v2, base)
    assert [entry["paper_id"] for entry in decision["promoted"]] == ["PMC900", "PMC901", "PMC902"]


def rewrite_questions(data_dir: Path, change) -> None:
    """Write silver/questions.jsonl again, with change(record) applied to every record."""
    path = silver_path(data_dir, QUESTIONS_FILE)
    records = [change(dict(q)) for q in read_jsonl(path)]
    path.write_text("".join(json.dumps(q) + "\n" for q in records), encoding="utf-8")


@pytest.mark.parametrize(
    "field, value",
    # 400 is written in the paper (TABLE_QUOTE), so the text check passes and only the stale check line matters.
    [("question", "A new wording of the question?"), ("gold_value", 400.0), ("gold_unit", "gigapascal")],
)
def test_a_check_line_of_another_question_text_or_gold_value_is_not_finished(promote_world, field, value):
    data_v2, base = promote_world
    first = silver_questions(data_v2, "PMC900")[0]["qid"]
    rewrite_questions(data_v2, lambda q: q | {field: value} if q["qid"] == first else q)
    decision = decide(data_v2, base)
    entry = decision["candidates"]["PMC900"]
    assert (entry["status"], entry["reason"]) == ("pending", "1 of 7 questions have no finished check yet")
    # The paper after it takes its place, so the stale line changes the corpus until the question is checked again.
    assert [e["paper_id"] for e in decision["promoted"]] == ["PMC901", "PMC902", "PMC905"]
    promote(data_v2, base)
    test2 = [json.loads(line) for line in (data_v2 / "test2_questions.jsonl").read_text().splitlines()]
    assert first not in {q["qid"] for q in test2}


def test_an_old_check_line_without_a_hash_is_not_finished(promote_world):
    data_v2, base = promote_world
    q = silver_questions(data_v2, "PMC901")[0]
    path = silver_path(data_v2, CHECK_FILE)
    lines = [line for line in read_jsonl(path) if line["qid"] != q["qid"]]
    old = {key: value for key, value in check_line(q).items() if key != "question_sha256"}
    path.write_text("".join(json.dumps(line) + "\n" for line in [*lines, old]), encoding="utf-8")
    assert statuses(decide(data_v2, base))["PMC901"] == "pending"
    # The question is checked again, and the new line counts.
    append_jsonl(path, check_line(q))
    assert statuses(decide(data_v2, base))["PMC901"] == "promoted"


def test_decide_writes_nothing(promote_world):
    data_v2, base = promote_world
    before = snapshot(data_v2.parent)
    decide(data_v2, base)
    assert snapshot(data_v2.parent) == before


# --- promote: the data-v2 files ---


def test_the_base_lines_stay_byte_identical_and_test2_follows(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base)
    lines = (data_v2 / "questions.jsonl").read_bytes().splitlines(keepends=True)
    assert lines[:3] == (base / "questions.jsonl").read_bytes().splitlines(keepends=True)
    assert all(json.loads(line)["split"] == "test2" for line in lines[3:])
    test2 = [json.loads(line) for line in lines[3:]]
    # The 7 questions of each of the three promoted papers, in qid order. Kept records are the full records.
    assert [q["qid"] for q in test2] == [f"q{n:04d}" for n in range(322, 343)]
    assert test2[0]["source"] == QUOTE


def test_distractor_mentions_count_the_final_distractors(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base)
    test2 = [json.loads(line) for line in (data_v2 / "questions.jsonl").read_text().splitlines()[3:]]
    mentions = {q["paper_id"]: q["distractor_alloy_mentions"] for q in test2}
    # PMC100 and PMC101 both name the alloy of PMC900, but PMC101 has left the corpus, so the count is 1.
    assert mentions == {"PMC900": 1, "PMC901": 0, "PMC902": 0}


def test_the_corpus_folders_and_distractors_csv(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base)
    gold = sorted(p.name for p in (data_v2 / "papers" / "gold").iterdir())
    assert gold == sorted([f"{paper_id}.md" for paper_id in gold_paper_ids()] + ["PMC900.md", "PMC901.md", "PMC902.md"])
    assert sorted(p.name for p in (data_v2 / "papers" / "distractors").iterdir()) == ["PMC100.md"]
    rows = {row["pmcid"]: row for row in read_csv(data_v2 / "distractors.csv")}
    base_rows = {row["pmcid"]: row for row in read_csv(base / "distractors.csv")}
    assert rows["PMC101"] == base_rows["PMC101"] | {"status": "dropped_collision", "gold_mentions_max": "6"}
    # PMC102 had 9 gold mentions already, more than its 5 mentions of the new alloy, so 9 stays.
    assert rows["PMC102"] == base_rows["PMC102"] | {"status": "dropped_collision"}
    assert {k: v for k, v in rows.items() if k not in ("PMC101", "PMC102")} == {
        k: v for k, v in base_rows.items() if k not in ("PMC101", "PMC102")
    }
    promoted = json.loads(silver_path(data_v2, PROMOTED_FILE).read_text())
    assert promoted["removed_total"] == 2 and promoted["target"] == TARGET
    assert collision.promoted_alloy_keys(data_v2) == {composition_key(ALLOY[p]) for p in ("PMC900", "PMC901", "PMC902")}


def test_the_silver_record_csvs(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base)
    rows = {row["pmcid"]: row for row in read_csv(silver_path(data_v2, "candidates.csv"))}
    assert list(rows) == POOL
    assert list(rows["PMC900"]) == ["pmcid", "doi", "title", "year", "journal", "license", "n_words", "rubric_total",
                                    "removed_estimate", "n_questions", "n_kept", "status", "reason"]  # fmt: skip
    assert {k: rows["PMC901"][k] for k in ("rubric_total", "removed_estimate", "n_questions", "n_kept", "status")} == {
        "rubric_total": "8", "removed_estimate": "1", "n_questions": "7", "n_kept": "7", "status": "promoted"
    }  # fmt: skip
    assert rows["PMC907"]["removed_estimate"] == "19" and rows["PMC910"]["n_questions"] == ""
    assert (rows["PMC903"]["n_questions"], rows["PMC903"]["n_kept"]) == ("10", "0")
    dropped = read_csv(silver_path(data_v2, "questions_dropped.csv"))
    # Only the papers with a verdict drop questions: the 10 of the failed PMC903. PMC904 is still pending.
    assert {row["paper_id"] for row in dropped} == {"PMC903"} and len(dropped) == 10
    failing = [row for row in dropped if row["gpt_value"] == "900"]
    assert len(failing) == 3 and {row["gpt_unit"] for row in failing} == {"MPa"}
    assert failing[0]["reason"] == "blind check: GPT answered 900 megapascal; gold 1250 megapascal"


def test_a_second_run_is_byte_identical_and_restores_a_distractor(promote_world):
    data_v2, base = promote_world
    first = promote(data_v2, base)
    files, times = snapshot(data_v2), mtimes(data_v2)
    second = promote(data_v2, base)
    assert snapshot(data_v2) == files
    assert mtimes(data_v2) == times  # a file whose bytes do not change is not written again
    assert first["changed"] and second["changed"] == []
    assert not (data_v2 / "papers" / "distractors" / "PMC101.md").exists()

    # The remover of PMC101 now fails its check, so PMC101 comes back and PMC901 leaves the gold papers.
    fail_checks(data_v2, "PMC901", 2)
    promote(data_v2, base)
    restored = data_v2 / "papers" / "distractors" / "PMC101.md"
    assert restored.read_bytes() == (base / "papers" / "distractors" / "PMC101.md").read_bytes()
    rows = {row["pmcid"]: row for row in read_csv(data_v2 / "distractors.csv")}
    assert rows["PMC101"] == {row["pmcid"]: row for row in read_csv(base / "distractors.csv")}["PMC101"]
    assert not (data_v2 / "papers" / "gold" / "PMC901.md").exists()
    assert "PMC901" not in {
        json.loads(line)["paper_id"] for line in (data_v2 / "questions.jsonl").read_text().splitlines()
    }


def test_committed_outputs_hold_no_paper_text(promote_world):
    data_v2, base = promote_world
    # The inputs do hold the sentences, so the test can catch a leak.
    assert QUOTE in silver_path(data_v2, "annotations/PMC900.json").read_text()
    assert WHERE in silver_path(data_v2, CHECK_FILE).read_text()
    promote(data_v2, base)

    ground_truth = read_csv(data_v2 / "silver_ground_truth.csv")
    assert list(ground_truth[0]) == [f.name for f in fields(GroundTruthRow)]
    assert {row["paper_id"] for row in ground_truth} == {"PMC900", "PMC901", "PMC902"}
    # QUOTE and NUMBER_QUOTE become "quote", the long table and figure sources keep their pointers, and the long
    # heading stays as a section, with a source_type that matches each committed source.
    assert {(row["source"], row["source_type"]) for row in ground_truth} == {
        ("quote", "quote"),
        ("Table 1", "table"),
        (LONG_SECTION, "section"),
        ("Table 2", "table"),
        ("Fig. 5", "figure"),
    }
    events = [event for row in ground_truth for event in json.loads(row["process_events_json"])]
    assert events and {event["description"] for event in events} == {""}
    assert {event["kind"] for event in events} == {"ArcMelting", "AsCast", "Annealing"}

    test2 = [json.loads(line) for line in (data_v2 / "test2_questions.jsonl").read_text().splitlines()]
    # Every checked question of every paper that reached the check (ruling R20): not the 4 of PMC911, and not the
    # question of PMC904 that has only an error line. That is 7 + 7 + 7 + 10 + 7 + 7 - 1 = 44 questions.
    assert {q["paper_id"] for q in test2} == {"PMC900", "PMC901", "PMC902", "PMC903", "PMC904", "PMC905"}
    assert len(test2) == 44 and "q0359" not in {q["qid"] for q in test2}
    assert {(q["source"], q["source_type"]) for q in test2} == {
        ("quote", "quote"),
        (SECTION, "section"),
        ("Table 2", "table"),
        ("Table 1", "table"),
        ("", ""),
    }
    assert all(set(q["check"]) == {"value", "unit", "not_found", "passed", "reason"} for q in test2)
    assert {q["paper_id"] for q in test2 if q["kept"]} == {"PMC900", "PMC901", "PMC902"}

    texts = [path.read_text() for path in silver_path(data_v2, CANDIDATE_DIR).glob("*.md")]
    # The heading lines are left out: a heading is a pointer that the committed files may hold.
    lines = [line for text in texts for line in text.splitlines() if not line.startswith("#")]
    sentences = {s.strip() for line in lines for s in re.split(r"(?<=[.!?])\s+", line) if len(s.split()) >= 6}
    assert {QUOTE, DESCRIPTION, f"{TABLE_QUOTE}."} <= sentences
    for name in ("silver_ground_truth.csv", "test2_questions.jsonl"):
        committed = (data_v2 / name).read_text()
        assert not [s for s in sentences if s in committed], name


@pytest.mark.parametrize(
    "source, expected",
    [
        # The four leaks the review found: a number-led quote looked like a section, and a source that starts with
        # "Table" or "Fig" was kept whole.
        (NUMBER_QUOTE, "quote"),
        ("2.5 GPa was reached after aging at 600 C for 10 h", "quote"),
        (TABLE_QUOTE, "Table 2"),
        (FIGURE_QUOTE, "Fig. 5"),
        # Pointers stay, and only the pointer of a longer source is kept.
        ("Table 2", "Table 2"),
        ("Table S1", "Table S1"),
        ("Fig. 3", "Fig. 3"),
        ("Fig.5", "Fig.5"),
        ("Figure 3(a) shows the grains", "Figure 3(a)"),
        ("Tables 1 and 2", "quote"),
        # A section stays only when it is a heading of the paper.
        (SECTION, SECTION),
        (LONG_SECTION, LONG_SECTION),
        ("3.3. Hardness", "quote"),
        ("Mechanical properties", "quote"),
        (QUOTE, "quote"),
        ("", ""),
    ],
)
def test_the_committed_source_rule(source, expected):
    headings = paper_headings(paper_text("Mo0.5NbTaW"))
    assert {SECTION, LONG_SECTION} <= headings
    source_type = classify_source(source) if source else ""
    expected_type = "quote" if expected == "quote" else source_type
    record = {"qid": "q0400", "source": source, "source_type": source_type}
    check = {
        "value": 1.0,
        "unit": "MPa",
        "not_found": False,
        "where": QUOTE,
        "passed": True,
        "reason": "r",
        "error": None,
    }
    out = text_free_question(record, check, kept=True, headings=headings)
    assert (out["source"], out["source_type"], out["kept"]) == (expected, expected_type, True)
    assert out["check"] == {"value": 1.0, "unit": "MPa", "not_found": False, "passed": True, "reason": "r"}
    row = silver_rows("PMC1", annotation("Mo0.5NbTaW"))[0]
    row = text_free_row(replace(row, source=source, source_type=classify_source(source)), headings)
    assert (row.source, row.source_type) == (expected, "quote" if expected == "quote" else classify_source(source))
    # Without the paper's headings, no section is kept.
    assert text_free_question(record, None, kept=False)["source"] == (
        "quote" if source in (SECTION, LONG_SECTION) else expected
    )


def copy_into_annotation(data_v2: Path, paper_id: str, field: str, value: str) -> None:
    """Set a field of the second measurement of a paper's annotation."""
    path = silver_path(data_v2, f"{ANNOTATION_DIR}/{paper_id}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["materials"][0]["measurements"][1][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_copied_measurement_group_stops_promote_before_any_write(promote_world):
    data_v2, base = promote_world
    # 8 words in a row of DESCRIPTION, which is in the paper. Each word is counted: ingots (1) ... to (8).
    copy_into_annotation(data_v2, "PMC900", "measurement_group", "ingots were flipped and remelted five times to")
    before = snapshot(data_v2)
    with pytest.raises(CopiedTextError) as raised:
        promote(data_v2, base)
    message = str(raised.value)
    assert "silver_ground_truth.csv row 2 (PMC900#m0, yield_strength_compression)" in message
    assert 'measurement_group holds 8 words of PMC900: "ingots were flipped and remelted five times to"' in message
    assert snapshot(data_v2) == before  # nothing is written, not even the corpus files
    for name in ("silver_ground_truth.csv", "test2_questions.jsonl", "silver/candidates.csv"):
        assert not (data_v2 / name).exists()


def test_a_copied_property_name_stops_promote(promote_world):
    data_v2, base = promote_world
    # A property name is free text when no known name fits. Its words, split at the underscores, are 8 words of QUOTE.
    copied = "the_yield_strength_of_the_alloy_reached_1250"
    copy_into_annotation(data_v2, "PMC900", "property", copied)
    with pytest.raises(CopiedTextError, match=r"row 2 \(PMC900#m0, the_yield_strength.*property holds 8 words"):
        promote(data_v2, base)

    copy_into_annotation(data_v2, "PMC900", "property", "yield_strength_compression")
    q = silver_questions(data_v2, "PMC901")[0]
    rewrite_questions(data_v2, lambda record: record | {"property": copied} if record["qid"] == q["qid"] else record)
    with pytest.raises(CopiedTextError, match=rf"{q['qid']} \(PMC901\): property holds 8 words"):
        promote(data_v2, base)


def test_a_copied_check_unit_stops_promote(promote_world):
    data_v2, base = promote_world
    q = silver_questions(data_v2, "PMC900")[0]
    line = check_line(q) | {"unit": "reached 1250 MPa after the final heat treatment"}  # 8 words of QUOTE
    append_jsonl(silver_path(data_v2, CHECK_FILE), line)
    with pytest.raises(CopiedTextError, match=r"test2_questions.jsonl q0322 \(PMC900\): check.unit holds 8 words"):
        promote(data_v2, base)
    # Seven words of the paper are not a run of 8, so they pass.
    append_jsonl(silver_path(data_v2, CHECK_FILE), check_line(q) | {"unit": "MPa after the final heat treatment"})
    promote(data_v2, base)


def test_promote_never_writes_into_base(promote_world):
    data_v2, base = promote_world
    before, times = snapshot(base), mtimes(base)
    promote(data_v2, base)
    fail_checks(data_v2, "PMC901", 2)
    promote(data_v2, base)
    assert snapshot(base) == before and mtimes(base) == times


def test_the_promoted_paper_reads_like_any_other_paper(promote_world):
    data_v2, base = promote_world
    promote(data_v2, base)
    assert "PMC900" in {chunk.paper_id for chunk in load_corpus(data_v2)}  # PMC900 = the fixture's passing paper
    assert (data_v2 / "papers" / "gold" / "PMC900.md").read_bytes() == (
        data_v2 / "silver" / "candidates" / "PMC900.md"
    ).read_bytes()


def test_an_unexpected_file_in_a_corpus_folder_is_removed(promote_world):
    data_v2, base = promote_world
    (data_v2 / "papers" / "gold" / "PMC999.md").write_text("an old silver paper", encoding="utf-8")
    (data_v2 / "papers" / "distractors" / "PMC100.md").write_text("edited by hand", encoding="utf-8")
    promote(data_v2, base)
    assert not (data_v2 / "papers" / "gold" / "PMC999.md").exists()
    assert (data_v2 / "papers" / "distractors" / "PMC100.md").read_bytes() == (
        base / "papers" / "distractors" / "PMC100.md"
    ).read_bytes()


# --- main ---


def test_main_prints_the_summary_and_the_silver_note(promote_world, capsys):
    data_v2, base = promote_world
    main(["--data", str(data_v2), "--base", str(base)])
    out = capsys.readouterr().out
    assert "promoted: 3 of the target 20" in out
    assert "distractors removed: 2 in total (at most 30)" in out
    assert re.search(r"dropped_check\s+2", out) and re.search(r"pending\s+2", out)
    assert "test2: 21 questions kept from 3 papers (18 answerable, 3 unanswerable)" in out
    assert SILVER_NOTE in out


def test_main_refuses_the_same_or_nested_folders(promote_world, capsys):
    data_v2, _ = promote_world
    before = snapshot(data_v2.parent)
    cases = [
        (data_v2, data_v2, "--data and --base are the same folder"),
        (data_v2, data_v2 / ".." / "data-v2", "--data and --base are the same folder"),
        (data_v2 / "papers", data_v2, f"--data ({data_v2.resolve() / 'papers'}) is inside --base"),
        (data_v2, data_v2 / "papers", f"--base ({data_v2.resolve() / 'papers'}) is inside --data"),
    ]
    for data, base_dir, message in cases:
        with pytest.raises(SystemExit):
            main(["--data", str(data), "--base", str(base_dir)])
        assert f"refused: {message}" in capsys.readouterr().err
    with pytest.raises(ValueError, match="same folder"):
        promote(data_v2, data_v2)
    assert snapshot(data_v2.parent) == before


# --- The judge check (silver answer gate, Task 4) ---


def test_a_question_that_fails_the_judge_is_dropped(promote_world):
    data_v2, base = promote_world
    q = next(q for q in silver_questions(data_v2, "PMC900") if q["answerable"])
    append_jsonl(silver_path(data_v2, JUDGE_FILE), judge_line(q, passed=False))

    verdict = decide(data_v2, base)["verdicts"]["PMC900"]

    assert q["qid"] not in verdict["kept"]
    assert {"qid": q["qid"], "reason": "judge check: a reader could reach a sibling value"} in verdict["dropped"]


def test_a_paper_without_judge_lines_is_pending(promote_world):
    data_v2, base = promote_world
    path = silver_path(data_v2, JUDGE_FILE)
    kept_lines = [line for line in read_jsonl(path) if line["paper_id"] != "PMC900"]
    path.write_text("".join(json.dumps(line) + "\n" for line in kept_lines), encoding="utf-8")

    assert statuses(decide(data_v2, base))["PMC900"] == "pending"
