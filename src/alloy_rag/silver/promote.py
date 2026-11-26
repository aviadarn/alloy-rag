"""Step 5 of the silver pipeline: decide the status of every candidate, and rebuild the data-v2 corpus from it.

`promote` is the only writer of the data-v2 corpus files: papers/gold/, papers/distractors/, distractors.csv,
questions.jsonl, silver_ground_truth.csv and test2_questions.jsonl. Never run build-data on data-v2. Every run
builds all of these files again from two inputs only:
- the base folder (the untouched data/ folder), which promote only ever reads;
- the record files that the earlier steps wrote to data-v2/silver/ (pool, scores, extract, annotations, questions
  and check).
So a second run with the same inputs gives the same bytes, and a file whose bytes do not change is not written at
all. When a new round changes a verdict, the corpus follows: a distractor that no paper removes any more is copied
back from the base, and a paper that is no longer promoted leaves papers/gold/.

How a candidate gets its status. The record files are read in pipeline order, and the first step that stops the
paper gives its status:
- pool and score: a paper that could not be fetched, a free-rule failure, a rubric reply without a total, or a
  rubric total under the gold threshold → dropped_quality. Work that a step will try again (a fetch error, a rubric
  call that got no reply) and work that has not run yet → pending.
- extract: a paper skipped before extraction because it would remove too many distractors →
  dropped_collision_cost; a stop other than "submitted" → dropped_extract. An API error is tried again by the
  extract step, so it is pending.
- questions and check (see paper_verdict): fewer than 5 answerable questions → dropped_check; a question without a
  finished check line → pending, because a Codex failure is never a failed question; a failed verdict →
  dropped_check.
The papers that pass the check then meet the collision rules, one at a time in extraction order:
- dropped_collision: the paper studies a LitXBench gold alloy or an alloy of a paper promoted before it, or a gold
  paper or an earlier promoted paper studies one of its alloys. "Studies" means 5 or more mentions (collision.py).
  A paper's alloys are the compositions of its kept questions only, so a reference alloy without a kept question
  does not count.
- dropped_collision_cost: the paper would remove more than collision.MAX_REMOVED_PER_PAPER (5) distractors that are
  still in the corpus, or all removals together would pass collision.MAX_REMOVED_TOTAL (30). The corpus is not
  refilled. Worked example from the spec: a candidate on AlCoCrFeNi would remove 19 of the 150 distractors, so it is
  skipped; a candidate on an alloy that no distractor studies removes none.
- not_needed: `target` papers are promoted already. Otherwise the paper is promoted.
"""

import argparse
import csv
import io
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.ground_truth import GroundTruthRow, classify_source, write_ground_truth_csv
from alloy_rag.questions import count_distractor_mentions
from alloy_rag.silver import collision
from alloy_rag.silver.check import CHECK_FILE
from alloy_rag.silver.extract import ANNOTATION_DIR, EXTRACT_FILE, SKIPPED_STOP
from alloy_rag.silver.ledger import latest_by, read_jsonl, silver_path
from alloy_rag.silver.pool import CANDIDATE_DIR, POOL_FILE, candidate_text
from alloy_rag.silver.questions import MIN_ANSWERABLE, QUESTIONS_FILE, eligible_papers
from alloy_rag.silver.schema import silver_rows
from alloy_rag.silver.score import SCORES_FILE, candidate_passes, gold_threshold
from alloy_rag.splits import SILVER_NOTE

PAPER_PASS_SHARE = 0.80
MIN_ANSWERABLE_PASSED = 5
TARGET = 20
PROMOTED_FILE = collision.PROMOTED_FILE  # "promoted.json", the file that collision.promoted_alloy_keys reads
CANDIDATES_FILE = "candidates.csv"
QUESTIONS_DROPPED_FILE = "questions_dropped.csv"
SILVER_GROUND_TRUTH_FILE = "silver_ground_truth.csv"
TEST2_QUESTIONS_FILE = "test2_questions.jsonl"
# The columns of silver/candidates.csv. removed_estimate is, for a paper skipped before extraction, the extract
# step's estimate from its likely alloys; for a paper that reached the cost rule, how many distractors still in the
# corpus its kept alloys remove (or would remove); and empty for every other paper. n_kept counts the paper's
# questions in data-v2/questions.jsonl, so it is 0 unless the paper is promoted.
CANDIDATE_COLUMNS = [
    "pmcid",
    "doi",
    "title",
    "year",
    "journal",
    "license",
    "n_words",
    "rubric_total",
    "removed_estimate",
    "n_questions",
    "n_kept",
    "status",
    "reason",
]
DROPPED_COLUMNS = ["qid", "paper_id", "reason", "gpt_value", "gpt_unit"]
# The fields of a check line that go into test2_questions.jsonl. GPT's "where" is left out, because it often
# quotes the paper.
CHECK_FIELDS = ("value", "unit", "not_found", "passed", "reason")


# --- The verdict of one paper ---


def _finished(check: dict | None) -> dict | None:
    """The check line when it is finished (its error is null), else None. An error line is asked again later."""
    return check if check is not None and check.get("error") is None else None


def paper_verdict(questions: list[dict], checks: dict[str, dict]) -> dict:
    """Decide one paper from the check lines of its questions.

    Returns {"status", "reason", "kept", "dropped"}, where kept is a list of qids and dropped a list of
    {"qid", "reason"}, both in the order of the questions.
    - pending: a question has no finished check line (none at all, or only error lines). Nothing is kept or
      dropped, because a Codex failure is never a failed question.
    - pass: at least 80 % of the questions pass, and at least 5 of the passing ones are answerable. Only the
      passing questions are kept; each failing one is dropped with the reason of its check.
    - fail: otherwise. Nothing is kept, and every question is dropped: a failing one with the reason of its check,
      a passing one with the reason of the paper.
    Worked examples: 5 answerable questions pass and 1 unanswerable fails, so 5 of 6 (83 %) pass: pass, 5 kept.
    8 of 10 is exactly 80 %, which passes. 7 of 10 fails. All 5 questions pass but only 4 are answerable: fail.
    """
    unfinished = [q["qid"] for q in questions if _finished(checks.get(q["qid"])) is None]
    if unfinished:
        reason = f"{len(unfinished)} of {len(questions)} questions have no finished check yet"
        return {"status": "pending", "reason": reason, "kept": [], "dropped": []}
    passed = [q["qid"] for q in questions if checks[q["qid"]]["passed"]]
    n_answerable = sum(q["answerable"] for q in questions if q["qid"] in passed)
    counts = f"{len(passed)} of {len(questions)} questions passed ({n_answerable} answerable)"
    # The share is computed by a division, so 8 of 10 gives exactly the float 0.8 and passes.
    share_ok = bool(questions) and len(passed) / len(questions) >= PAPER_PASS_SHARE
    if share_ok and n_answerable >= MIN_ANSWERABLE_PASSED:
        return {
            "status": "pass",
            "reason": counts,
            "kept": passed,
            "dropped": [
                {"qid": q["qid"], "reason": checks[q["qid"]]["reason"]} for q in questions if q["qid"] not in passed
            ],
        }
    problems = [] if share_ok else [f"under {PAPER_PASS_SHARE:.0%}"]
    if n_answerable < MIN_ANSWERABLE_PASSED:
        problems.append(f"fewer than {MIN_ANSWERABLE_PASSED} answerable")
    reason = f"{counts}: {' and '.join(problems)}"
    dropped = [
        {
            "qid": q["qid"],
            "reason": f"the paper failed the check ({reason})" if q["qid"] in passed else checks[q["qid"]]["reason"],
        }
        for q in questions
    ]
    return {"status": "fail", "reason": reason, "kept": [], "dropped": dropped}


# --- Reading the record files ---


@dataclass
class _Records:
    """Everything the earlier steps wrote, read once. Each dict keeps the order in which its file first names a key."""

    pool: dict[str, dict]  # the latest pool line of each candidate, in pool order
    scores: dict[str, dict]  # the latest score line of each paper, gold papers included
    threshold: int | None  # the lowest gold rubric total
    extract: dict[str, dict]  # the latest candidate line of extract.jsonl, in extraction order
    questions: dict[str, list[dict]]  # the test2 questions of each paper, in file order
    checks: dict[str, dict]  # the check line that counts for each qid (see _checks_by_qid)


def _checks_by_qid(lines: list[dict]) -> dict[str, dict]:
    """The check line that counts for each qid: the latest finished line, or else the latest error line.

    Worked example: q1 has an error line and then a finished line, so the finished line counts. An error line after
    a finished line does not hide it. A later finished line replaces an earlier one.
    """
    checks: dict[str, dict] = {}
    for line in lines:
        old = checks.get(line["qid"])
        if line["error"] is None or old is None or old["error"] is not None:
            checks[line["qid"]] = line
    return checks


def _read_records(data_dir: Path) -> _Records:
    scores = latest_by(read_jsonl(silver_path(data_dir, SCORES_FILE)))
    extract_lines = [line for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE)) if line["kind"] == "candidate"]
    questions: dict[str, list[dict]] = {}
    for record in read_jsonl(silver_path(data_dir, QUESTIONS_FILE)):
        questions.setdefault(record["paper_id"], []).append(record)
    return _Records(
        pool=latest_by(read_jsonl(silver_path(data_dir, POOL_FILE)), "pmcid"),
        scores=scores,
        threshold=gold_threshold(list(scores.values())),
        # latest_by keeps each paper at the place of its first line, which is the extraction order.
        extract=latest_by(extract_lines),
        questions=questions,
        checks=_checks_by_qid(read_jsonl(silver_path(data_dir, CHECK_FILE))),
    )


def _texts(folder: Path) -> dict[str, str]:
    """The papers of a folder by id (the file name without ".md"), sorted by file name."""
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.md"))}


# --- The decision ---


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _early_status(pool_line: dict, score: dict | None, threshold: int | None, extract: dict | None):
    """(status, reason) when the pool, the score or the extraction stops the paper, else None.

    None means that the extraction was submitted, so the paper goes on to its questions.
    """
    if pool_line["status"] == "fetch_error":
        return "pending", f"the fetch failed and the pool step tries it again: {pool_line['error']}"
    if pool_line["status"] != "fetched":
        return "dropped_quality", f"not fetched: {pool_line['status']}"
    if score is None:
        return "pending", "not scored yet"
    if score["rule"] is not None:
        return "dropped_quality", score["rule"]
    if score["stop_reason"] is None:
        return "pending", f"the rubric call got no reply and the score step tries it again: {score['error']}"
    if score["total"] is None:
        return (
            "dropped_quality",
            f"the rubric reply has no total (stop_reason {score['stop_reason']}): {score['error']}",
        )
    if threshold is None:
        return "pending", "no gold paper has a rubric total yet, so there is no threshold"
    if not candidate_passes(score, threshold):
        return "dropped_quality", f"rubric total {score['total']} is under the gold threshold {threshold}"
    if extract is None:
        return "pending", "passed the quality score, not extracted yet"
    if extract["stop"] == SKIPPED_STOP:
        return (
            "dropped_collision_cost",
            f"skipped before extraction: it would remove {extract['removed_estimate']} distractors",
        )
    if extract["stop"] == "api_error":
        return "pending", f"the extraction got no reply and the extract step tries it again: {extract.get('error')}"
    if not extract["ok"]:
        error = f": {extract['error']}" if extract.get("error") else ""
        return "dropped_extract", f"the extraction stopped with {extract['stop']}{error}"
    return None


def _entry(pmcid: str, pool_line: dict, records: _Records) -> dict:
    """The candidates.csv row of one candidate, with the status of the earlier steps (None when it got that far)."""
    score = records.scores.get(pmcid)
    extract = records.extract.get(pmcid)
    status, reason = _early_status(pool_line, score, records.threshold, extract) or (None, "")
    entry = {column: "" for column in CANDIDATE_COLUMNS}
    entry |= {key: pool_line.get(key, "") for key in ("pmcid", "doi", "title", "year", "journal", "license", "n_words")}
    if score is not None and score.get("total") is not None:
        entry["rubric_total"] = score["total"]
    if extract is not None and "removed_estimate" in extract:
        entry["removed_estimate"] = extract["removed_estimate"]
    return entry | {"status": status, "reason": reason}


def _collision(
    text: str, alloys: set[str], gold_keys: set[str], gold_texts: dict[str, str], promoted: list[dict], texts: dict
) -> str | None:
    """Why a paper collides with a gold or earlier promoted paper, or None. See the module docstring.

    texts holds the text of each paper in promoted. Two directions are checked, both with 5 or more mentions:
    the paper's own text studies a gold or promoted alloy, or the text of a gold or promoted paper studies one
    of the paper's alloys.
    """
    owner: dict[str, str] = {}  # each promoted alloy and the first promoted paper that has it
    for entry in promoted:
        for key in entry["alloys"]:
            owner.setdefault(key, entry["paper_id"])
    hit = collision.studies_any(text, gold_keys | set(owner))
    if hit is not None:
        key, n = hit
        if key in gold_keys:
            return f"it studies the LitXBench gold alloy {key} ({n} mentions)"
        return f"it studies the alloy {key} of the promoted paper {owner[key]} ({n} mentions)"
    for kind, papers in (("gold", gold_texts), ("promoted", texts)):
        for paper_id, other in papers.items():
            hit = collision.studies_any(other, alloys)
            if hit is not None:
                return f"the {kind} paper {paper_id} studies its alloy {hit[0]} ({hit[1]} mentions)"
    return None


def _decide(data_dir: Path, target: int, records: _Records, gold_texts: dict, distractor_texts: dict) -> dict:
    """The decision of decide, from records that are already read. gold_texts and distractor_texts are the base's."""
    gold_keys = collision.gold_alloy_keys()
    candidates = {pmcid: _entry(pmcid, line, records) for pmcid, line in records.pool.items()}
    eligible = eligible_papers([q for paper in records.questions.values() for q in paper])
    verdicts: dict[str, dict] = {}
    promoted: list[dict] = []
    promoted_texts: dict[str, str] = {}
    removed: dict[str, int] = {}  # every distractor removed so far, with the mentions of the alloy it studies

    def finish(entry: dict, status: str, reason: str) -> None:
        entry["status"], entry["reason"] = status, reason

    for paper_id in records.extract:
        entry = candidates.get(paper_id)
        if entry is None or entry["status"] is not None:
            continue
        own = records.questions.get(paper_id, [])
        entry["n_questions"], entry["n_kept"] = len(own), 0
        if paper_id not in eligible:
            n_answerable = sum(q["answerable"] for q in own)
            finish(
                entry,
                "dropped_check",
                f"{n_answerable} answerable questions, fewer than {MIN_ANSWERABLE}, so not checked",
            )
            continue
        verdict = verdicts[paper_id] = paper_verdict(own, records.checks)
        if verdict["status"] != "pass":
            finish(entry, "pending" if verdict["status"] == "pending" else "dropped_check", verdict["reason"])
            continue
        kept = set(verdict["kept"])
        alloys = sorted(
            {composition_key(q["composition_formula"]) for q in own if q["qid"] in kept and q["composition_formula"]}
        )
        text = candidate_text(data_dir, paper_id)
        reason = _collision(text, set(alloys), gold_keys, gold_texts, promoted, promoted_texts)
        if reason is not None:
            finish(entry, "dropped_collision", reason)
            continue
        # Only the distractors that are still in the corpus count: one that an earlier paper removed is gone already.
        new = collision.removed_distractors(
            set(alloys), {k: v for k, v in distractor_texts.items() if k not in removed}
        )
        entry["removed_estimate"] = len(new)
        total = len(removed) + len(new)
        if len(new) > collision.MAX_REMOVED_PER_PAPER:
            finish(
                entry,
                "dropped_collision_cost",
                f"it would remove {_plural(len(new), 'distractor')}, more than {collision.MAX_REMOVED_PER_PAPER}",
            )
        elif total > collision.MAX_REMOVED_TOTAL:
            more = _plural(len(new), "more distractor")
            finish(
                entry,
                "dropped_collision_cost",
                f"it would remove {more}, and {total} in total is more than {collision.MAX_REMOVED_TOTAL}",
            )
        elif len(promoted) >= target:
            finish(entry, "not_needed", f"the target of {target} promoted papers is reached")
        else:
            promoted.append({"paper_id": paper_id, "alloys": alloys, "removed": dict(sorted(new.items()))})
            promoted_texts[paper_id] = text
            removed |= new
            entry["n_kept"] = len(kept)
            finish(
                entry,
                "promoted",
                f"{len(kept)} of {len(own)} questions kept, it removes {_plural(len(new), 'distractor')}",
            )
    return {
        "target": target,
        "candidates": candidates,
        "promoted": promoted,
        "removed_total": len(removed),
        "verdicts": verdicts,
    }


def decide(data_dir: Path, base_dir: Path, target: int = TARGET) -> dict:
    """Decide every candidate's status from the record files, and write nothing.

    Returns {"target", "candidates", "promoted", "removed_total", "verdicts"}:
    - candidates maps each pool candidate, in pool order, to its candidates.csv row, with "status" and "reason";
    - promoted lists the promoted papers in extraction order, as {"paper_id", "alloys", "removed"}: the composition
      keys of the kept questions, and each distractor it removes with the mentions of the alloy that it studies;
    - verdicts holds the paper_verdict of every paper that reached the check.
    base_dir is the untouched data/ folder. Its gold papers and distractors are the ones the collision rules use.
    """
    return _decide(
        data_dir,
        target,
        _read_records(data_dir),
        _texts(base_dir / "papers" / "gold"),
        _texts(base_dir / "papers" / "distractors"),
    )


# --- The text-free copies ---


def _text_free_source(source: str) -> str:
    """A quote from the paper becomes the word "quote". A table, figure or section pointer, or no source, stays."""
    return "quote" if classify_source(source) == "quote" else source


def text_free_row(row: GroundTruthRow) -> GroundTruthRow:
    """The row without paper text: every event description is emptied, and a quote source becomes "quote".

    Worked example: the source "Table 2" and the source "3.2. Mechanical Properties" stay as they are, and the
    source "The yield strength reached 1250 MPa." becomes "quote". The event kinds, temperatures and durations stay.
    """
    events = json.loads(row.process_events_json)
    for event in events:
        event["description"] = ""
    return replace(
        row, process_events_json=json.dumps(events, ensure_ascii=False), source=_text_free_source(row.source)
    )


def text_free_question(record: dict, check: dict | None, kept: bool) -> dict:
    """The record for test2_questions.jsonl: the same source rule as text_free_row, the check verdict and kept.

    check is the question's finished check line, or None when it has none yet. Only its value, unit, not_found,
    passed and reason are copied; GPT's "where" is left out, because it often quotes the paper. kept is True when
    the question is in data-v2/questions.jsonl, which means its paper is promoted and the question passed.
    """
    out = dict(record)
    out["source"] = _text_free_source(record["source"])
    out["check"] = None if check is None else {key: check[key] for key in CHECK_FIELDS}
    out["kept"] = kept
    return out


# --- Writing the files ---


def _write_with(path: Path, write: Callable[[Path], None]) -> bool:
    """Write a file in one step, and only when its bytes change. Returns True when the file was written.

    write(temporary_path) fills a temporary file in the same folder. When it holds the same bytes as the file that
    is already there, the temporary file is deleted and the old file is left alone, so even its modification time
    stays. Otherwise os.replace puts it in place in one step, so a crash leaves the old file or the new one, never
    half a file. Worked example: a second run of promote with unchanged inputs writes no file at all.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        write(temporary)
        if path.is_file() and path.read_bytes() == temporary.read_bytes():
            temporary.unlink()
            return False
        temporary.chmod(0o644)  # mkstemp makes the file readable by its owner only
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return True


def _write_bytes(path: Path, data: bytes) -> bool:
    if path.is_file() and path.read_bytes() == data:
        return False
    return _write_with(path, lambda temporary: temporary.write_bytes(data))


def _csv_bytes(columns: list[str], rows: list[dict]) -> bytes:
    """Rows written the way csv.DictWriter writes them to a file, so with "\\r\\n" line ends like distractors.csv."""
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def _jsonl_bytes(records: list[dict]) -> bytes:
    """The same lines as questions.write_questions_jsonl writes."""
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")


def _sync_folder(folder: Path, sources: dict[str, Path], data_dir: Path) -> list[str]:
    """Make the folder hold exactly the given files, each a byte copy of its source. Returns what changed.

    Every other file in the folder is deleted, such as a paper that is no longer promoted or a temporary file left
    by a crash. A file that already has the right bytes is not written again.
    """
    folder.mkdir(parents=True, exist_ok=True)
    changed = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name not in sources:
            path.unlink()
            changed.append(path)
    for name, source in sources.items():
        if _write_bytes(folder / name, source.read_bytes()):
            changed.append(folder / name)
    return [path.relative_to(data_dir).as_posix() for path in changed]


def _distractors_csv(base_csv: Path, removed: dict[str, int]) -> bytes:
    """The base distractors.csv with each removed row marked dropped_collision.

    A removed row's gold_mentions_max becomes the larger of its old value and the mentions of the new alloy, so it
    keeps meaning "the most mentions of any gold alloy". Worked example: old 2 and new 6 give 6; old 9 and new 5
    keep 9. Every other row is written again as it was.
    """
    with base_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    for row in rows:
        if row["pmcid"] in removed:
            row["status"] = "dropped_collision"
            row["gold_mentions_max"] = str(max(int(row["gold_mentions_max"] or 0), removed[row["pmcid"]]))
    return _csv_bytes(columns, rows)


def folder_problem(data_dir: Path, base_dir: Path) -> str | None:
    """Why promote must not run on these two folders, or None. The base must stay apart from data-v2.

    promote writes into data_dir. If data_dir were base_dir, or one folder held the other, promote would write
    into the base, or read files it had just written as if they were the base.
    """
    data, base = data_dir.resolve(), base_dir.resolve()
    if data == base:
        return f"--data and --base are the same folder ({data})"
    if data.is_relative_to(base):
        return f"--data ({data}) is inside --base ({base})"
    if base.is_relative_to(data):
        return f"--base ({base}) is inside --data ({data})"
    return None


def promote(data_dir: Path, base_dir: Path, target: int = TARGET) -> dict:
    """Decide every candidate, then rebuild the data-v2 corpus files and the silver CSVs from base_dir and the records.

    base_dir is only read. The files written (each only when its bytes change, see _write_with):
    - papers/gold/: the base gold papers plus silver/candidates/<pmcid>.md of each promoted paper, byte copies;
      any other file is deleted.
    - papers/distractors/: the base distractors minus the removed ones. A distractor that is no longer removed is
      copied back from the base.
    - distractors.csv: the base rows, the removed ones marked (see _distractors_csv).
    - questions.jsonl: the base lines byte for byte, then the kept test2 questions sorted by qid, with
      distractor_alloy_mentions counted over the final distractors.
    - silver_ground_truth.csv: the text-free rows of the promoted papers (text_free_row), in the columns of
      ground_truth.csv.
    - test2_questions.jsonl: every question of every paper that reached the check, text-free (text_free_question).
    - silver/candidates.csv, silver/questions_dropped.csv and silver/promoted.json.
    Returns a summary: the promoted papers, the removals, the statuses by count, the test2 counts, and "changed",
    the files written or deleted (relative to data_dir).
    """
    problem = folder_problem(data_dir, base_dir)
    if problem is not None:
        raise ValueError(problem)
    records = _read_records(data_dir)
    gold_dir, distractor_dir = base_dir / "papers" / "gold", base_dir / "papers" / "distractors"
    distractor_texts = _texts(distractor_dir)
    decision = _decide(data_dir, target, records, _texts(gold_dir), distractor_texts)
    promoted_ids = [entry["paper_id"] for entry in decision["promoted"]]
    removed = {pmcid: n for entry in decision["promoted"] for pmcid, n in entry["removed"].items()}
    verdicts = decision["verdicts"]
    kept = {qid for paper_id in promoted_ids for qid in verdicts[paper_id]["kept"]}
    changed: list[str] = []

    def write(path: Path, data: bytes) -> None:
        if _write_bytes(path, data):
            changed.append(path.relative_to(data_dir).as_posix())

    gold_files = {path.name: path for path in sorted(gold_dir.glob("*.md"))}
    gold_files |= {
        f"{paper_id}.md": silver_path(data_dir, f"{CANDIDATE_DIR}/{paper_id}.md") for paper_id in promoted_ids
    }
    changed += _sync_folder(data_dir / "papers" / "gold", gold_files, data_dir)
    distractor_files = {path.name: path for path in sorted(distractor_dir.glob("*.md")) if path.stem not in removed}
    changed += _sync_folder(data_dir / "papers" / "distractors", distractor_files, data_dir)
    write(data_dir / "distractors.csv", _distractors_csv(base_dir / "distractors.csv", removed))

    # Copies, so the record files read above are never changed. Each count looks at its own alloy only, so counting
    # all test2 questions at once gives the kept ones the same numbers as counting them alone.
    test2 = sorted((dict(q) for paper_id in verdicts for q in records.questions[paper_id]), key=lambda q: q["qid"])
    count_distractor_mentions(test2, [text for pmcid, text in distractor_texts.items() if pmcid not in removed])
    kept_records = [q for q in test2 if q["qid"] in kept]
    base_lines = (base_dir / "questions.jsonl").read_bytes()
    if base_lines and not base_lines.endswith(b"\n"):
        base_lines += b"\n"  # so the first test2 line starts on a line of its own
    write(data_dir / "questions.jsonl", base_lines + _jsonl_bytes(kept_records))

    rows = []
    for paper_id in promoted_ids:
        annotation = json.loads(silver_path(data_dir, f"{ANNOTATION_DIR}/{paper_id}.json").read_text(encoding="utf-8"))
        rows += [text_free_row(row) for row in silver_rows(paper_id, annotation)]
    if _write_with(data_dir / SILVER_GROUND_TRUTH_FILE, lambda temporary: write_ground_truth_csv(rows, temporary)):
        changed.append(SILVER_GROUND_TRUTH_FILE)
    checks = {q["qid"]: _finished(records.checks.get(q["qid"])) for q in test2}
    write(
        data_dir / TEST2_QUESTIONS_FILE,
        _jsonl_bytes([text_free_question(q, checks[q["qid"]], q["qid"] in kept) for q in test2]),
    )

    write(silver_path(data_dir, CANDIDATES_FILE), _csv_bytes(CANDIDATE_COLUMNS, list(decision["candidates"].values())))
    dropped = []
    for paper_id, verdict in verdicts.items():
        for item in verdict["dropped"]:
            check = checks[item["qid"]] or {}
            dropped.append(
                {"qid": item["qid"], "paper_id": paper_id, "reason": item["reason"],
                 "gpt_value": check.get("value"), "gpt_unit": check.get("unit")}
            )  # fmt: skip
    write(
        silver_path(data_dir, QUESTIONS_DROPPED_FILE),
        _csv_bytes(DROPPED_COLUMNS, sorted(dropped, key=lambda d: d["qid"])),
    )
    # Written last, because the score step reads it (collision.promoted_alloy_keys). Sorted keys make it stable.
    promoted_json = {"target": target, "promoted": decision["promoted"], "removed_total": decision["removed_total"]}
    write(silver_path(data_dir, PROMOTED_FILE), (json.dumps(promoted_json, indent=2, sort_keys=True) + "\n").encode())

    finished = [check for check in checks.values() if check is not None]
    return {
        "target": target,
        "promoted": promoted_ids,
        "removed_total": decision["removed_total"],
        "statuses": dict(sorted(Counter(entry["status"] for entry in decision["candidates"].values()).items())),
        "test2": {
            "kept": len(kept_records),
            "kept_answerable": sum(q["answerable"] for q in kept_records),
            "kept_papers": len(promoted_ids),
            "papers_checked": len(verdicts),
            "checked": len(finished),
            "check_passed": sum(check["passed"] for check in finished),
        },
        "changed": changed,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Silver step 5: promote the checked papers into the data-v2 corpus.")
    parser.add_argument(
        "--data", type=Path, required=True, help="the data-v2 folder; promote is its corpus's only writer"
    )
    parser.add_argument("--base", type=Path, required=True, help="the untouched data/ folder, which is only read")
    parser.add_argument("--target", type=int, default=TARGET, help="the most papers to promote")
    args = parser.parse_args(argv)
    problem = folder_problem(args.data, args.base)
    if problem is not None:
        parser.error(f"refused: {problem}")

    summary = promote(args.data, args.base, args.target)
    print(f"promoted: {len(summary['promoted'])} of the target {summary['target']}")
    for paper_id in summary["promoted"]:
        print(f"  {paper_id}")
    print(f"distractors removed: {summary['removed_total']} in total (at most {collision.MAX_REMOVED_TOTAL})")
    print("candidates by status:")
    for status, n in summary["statuses"].items():
        print(f"  {status:<24}{n:>5}")
    t = summary["test2"]
    print(
        f"test2: {t['kept']} questions kept from {t['kept_papers']} papers "
        f"({t['kept_answerable']} answerable, {t['kept'] - t['kept_answerable']} unanswerable)"
    )
    print(
        f"check: {t['checked']} questions of {t['papers_checked']} papers checked, "
        f"{t['check_passed']} passed, {t['checked'] - t['check_passed']} failed"
    )
    print(f"files changed: {len(summary['changed'])}")
    print(SILVER_NOTE)


if __name__ == "__main__":
    main()
