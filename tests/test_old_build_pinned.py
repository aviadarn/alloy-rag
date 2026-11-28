"""Characterization tests: the build from the LitXBench default must never change.

The silver-papers work reuses `build_ground_truth` and the question code. These tests fail if that work
silently changes the old ground-truth table or the 321 old questions.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from alloy_rag.data.ground_truth import build_ground_truth, write_ground_truth_csv
from alloy_rag.questions import assign_split, build_question_records, split_papers
from alloy_rag.splits import GOLD_DEV_PAPER_IDS

REPO = Path(__file__).resolve().parents[1]
# The digest of the template-worded questions, the dropped rows, the dev papers and the split seed, computed on
# commit 5a7a116 before any silver change (Task 1, Step 3). If it changes, the old questions changed.
PINNED_QUESTIONS_SHA256 = "cfc8bbe50d06c3b2032812ef5095075d78d712664e22af20dfc463c351a7c11e"


def test_ground_truth_csv_is_byte_identical_to_the_committed_file(tmp_path):
    write_ground_truth_csv(build_ground_truth(), tmp_path / "ground_truth.csv")
    assert (tmp_path / "ground_truth.csv").read_bytes() == (REPO / "data" / "ground_truth.csv").read_bytes()


def test_the_default_question_build_is_unchanged():
    rows = build_ground_truth()
    records, dropped = build_question_records(rows, seed=0)
    dev, seed_used = split_papers({r.paper_id for r in rows}, records, seed=0)
    assign_split(records, dev)
    blob = json.dumps([records, dropped, sorted(dev), seed_used], ensure_ascii=False, sort_keys=True)
    assert len(records) == 321
    assert Counter(r["split"] for r in records) == {"dev": 130, "test": 191}
    assert "labels" not in records[0]
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == PINNED_QUESTIONS_SHA256


def test_the_gold_dev_paper_ids_are_the_dev_papers_of_the_default_split():
    # Calibration v2 writes its rules from these 6 papers and gates on the other 13, so the constant must be the
    # dev papers of the old build, not a list typed by hand that could drift from it.
    rows = build_ground_truth()
    records, _dropped = build_question_records(rows, seed=0)
    dev, _seed_used = split_papers({r.paper_id for r in rows}, records, seed=0)
    assert GOLD_DEV_PAPER_IDS == tuple(sorted(dev))
    assert len(GOLD_DEV_PAPER_IDS) == 6
