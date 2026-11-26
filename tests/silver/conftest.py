"""Shared fixtures of the silver tests. Later tasks add their own fixtures here."""

import csv
import json
from pathlib import Path

import pytest

from alloy_rag.data.gold import gold_paper_ids

CSV_HEADER = ["pmcid", "doi", "title", "year", "journal", "license", "status", "n_words", "gold_mentions_max", "error"]
# (pmcid, doi, title, status). PMC201 has the DOI of a gold paper, PMC202 is a correction notice.
ROWS = [
    ("PMC100", "10.1000/a", "Kept paper one", "kept"),
    ("PMC101", "10.1000/b", "Kept paper two", "kept"),
    ("PMC200", "10.1000/c", "A spare paper", "not_needed"),
    ("PMC201", "10.3390/e21050448", "A paper with a gold DOI", "not_needed"),
    ("PMC202", "10.1000/e", "Correction: a spare paper", "not_needed"),
]


@pytest.fixture
def data_v2(tmp_path: Path) -> Path:
    """A small data-v2 folder: distractors.csv, distractor and gold papers, three questions and an empty silver/."""
    root = tmp_path / "data-v2"
    root.mkdir()
    with (root / "distractors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for pmcid, doi, title, status in ROWS:
            writer.writerow([pmcid, doi, title, 2020, "Journal", "cc-by", status, 2000, 0, ""])
    distractors = root / "papers" / "distractors"
    distractors.mkdir(parents=True)
    (distractors / "PMC100.md").write_text("# Kept paper one\n\nNothing about the gold alloys.\n", encoding="utf-8")
    # Al0.5CoCrFeNi is a gold composition, written six times, so this paper collides with the gold papers.
    (distractors / "PMC101.md").write_text(
        "# Kept paper two\n\n" + "We studied Al0.5CoCrFeNi here. " * 6 + "\n", encoding="utf-8"
    )
    gold = root / "papers" / "gold"
    gold.mkdir()
    for paper_id in gold_paper_ids():
        (gold / f"{paper_id}.md").write_text(f"# Gold paper {paper_id}\n\nShort text.\n", encoding="utf-8")
    questions = [
        {"qid": "q0001", "paper_id": gold_paper_ids()[0], "split": "dev"},
        {"qid": "q0002", "paper_id": gold_paper_ids()[1], "split": "test"},
        {"qid": "q0003", "paper_id": gold_paper_ids()[2], "split": "test"},
    ]
    (root / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    (root / "silver").mkdir()
    return root
