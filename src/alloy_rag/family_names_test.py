"""The test of family_names on papers that were not used to build it. Search only, no API call.

The plan and its rules are in analysis/PLAN-family-names.md, committed before the run. Three groups of questions:
- family: 12 papers with a family name in the title. They decide whether the switch helps.
- plain: 12 papers without one. Their questions on which the switch cannot act decide whether it does harm.
- common: 4 papers on alloys that many papers study. Reported, without a vote.

The questions and the papers are local only. The plan froze them, and the run refuses to start with any others. It also refuses to run a
second time. --practice runs the same code on the 27 practice papers and compares its lists with those of the practice run.
"""

import argparse
import json
from pathlib import Path

from alloy_rag.chunking import Chunk, corpus_hash, load_corpus
from alloy_rag.corpus_scale_test import compare_rows
from alloy_rag.family_names import chunk_tokens, question_tokens
from alloy_rag.family_names_dev import DEPTHS, SETS, SOURCE_PAPERS, both_searches, depth_rows
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.retry_not_found import changed_files
from alloy_rag.run_slice import add_contexts, load_questions

DATA = Path("data-big/corpus-1468")
CONTEXTS = Path("data-big/contexts.jsonl")
TEST = Path("runs/family-test")
GROUPS = {
    "family": TEST / "questions-draft.jsonl",
    "plain": TEST / "questions-plain.jsonl",
    "common": TEST / "questions-common.jsonl",
}
# The papers that study an alloy of the family or the plain group. They leave the corpus.
REMOVED = TEST / "removed.json"
# The files that the plan froze before the run. The run refuses to start with any other.
FROZEN = {
    GROUPS["family"]: "656c51fccf043589b3513b107e35f9556ad9f6998554357768046c70dc24ad32",
    GROUPS["plain"]: "70a52ceef8fd73c0bade1b00619c30e07af4b718209936bad0ebfb481b327757",
    GROUPS["common"]: "90c6e9acf4f08ac2d6d330a3a7764b605215bf78118b0fdbaf96d6d55d7b545d",
    REMOVED: "112dccef956ec680c6acf440b6333c2f4b8219e4d2335113343c0a62ec747aba",
    CONTEXTS: "5eafa44d2cc7a51ee8e7d8042da251a84f933b48dc73f9311cc4ba227a6a05d1",
    Path("src/alloy_rag/family_names.py"): "3c4bab09995ce0589b8b479809feb133c8784711903e87e3fbb4402abd96575d",
}
FROZEN_CORPUS = "ae0f08f09d195098"
# A gain must be larger than this, as in the earlier tests.
MIN_GAIN = 0.006
# Harm: the lower end of the interval must stay above the margin, and the net loss within the cap.
HARM_MARGIN = -0.05
MAX_NET_LOSS = 3
FIELDS = ("hit_ctx", "value_ctx")


def can_act(question: str, gold: list[Chunk]) -> bool:
    """Whether a family token of the question is on its passage. Elsewhere the switch cannot lift the passage."""
    families = {token for token in question_tokens(question) if "|" in token}
    return any(families & set(chunk_tokens(chunk.index_text)) for chunk in gold)


def harm_passes(comparison: dict) -> bool:
    return comparison["lo"] > HARM_MARGIN and comparison["lost"] - comparison["won"] <= MAX_NET_LOSS


def outcome(clear: bool, diff: float, harm: bool) -> str:
    """The sentence of the plan for each case."""
    if clear and diff < 0:
        gain = "The switch makes the search worse on papers with a family name."
    elif clear and diff > MIN_GAIN:
        gain = "The switch helps on papers with a family name."
    else:
        gain = "The test does not show that the switch helps."
    return f"{gain} {'No harm above the margin' if harm else 'Harm is not ruled out'} on the other papers."


def summary(rows: dict[str, list[dict]]) -> dict:
    paper_of = {row["qid"]: row["paper_id"] for row in rows["plain@10"]}

    def compare(k: int, field: str, group: str, acts: bool | None = None) -> dict | None:
        a, b = (
            [row for row in rows[f"{name}@{k}"] if row["group"] == group and acts in (None, row["can_act"])]
            for name in ("plain", "switch")
        )
        return compare_rows(a, b, field, paper_of) if len({row["paper_id"] for row in a}) > 1 else None

    gain, harm = compare(10, "hit_ctx", "family"), compare(10, "hit_ctx", "plain", acts=False)
    reported = {}
    for group in GROUPS:
        for part, acts in (("all", None), ("can act", True), ("cannot act", False)):
            for k in DEPTHS:
                for field in FIELDS:
                    if found := compare(k, field, group, acts):
                        reported[f"{group}, {part}, top {k}, {field}"] = found
    common = reported.get("common, all, top 10, hit_ctx")
    return {
        "gain": gain,
        "harm": harm,
        "harm_passes": harm_passes(harm),
        "common_warning": bool(common and common["lost"] - common["won"] > MAX_NET_LOSS),
        "outcome": outcome(gain["clear"], gain["diff"], harm_passes(harm)),
        "reported": reported,
    }


def search_group(chunks: list[Chunk], groups: dict[str, list[dict]], device: str) -> dict[str, list[dict]]:
    """The scores of every question with and without the switch, at each depth."""
    by_id, by_paper = {chunk.chunk_id: chunk for chunk in chunks}, chunks_by_paper(chunks)
    rows: dict[str, list[dict]] = {f"{name}@{k}": [] for name in ("plain", "switch") for k in DEPTHS}
    for search, retriever in both_searches(chunks, device).items():
        for group, questions in groups.items():
            for question in questions:
                gold = locate_gold_chunks(question, by_paper)
                act = can_act(question["question"], [by_id[chunk_id] for chunk_id in gold])
                ids = [chunk.chunk_id for chunk, _ in retriever.search(question["question"], 200)]
                for k, row in depth_rows(question, ids, gold, by_id).items():
                    rows[f"{search}@{k}"].append(row | {"group": group, "can_act": act})
    return rows


def refuse_second_run(out: Path) -> None:
    if (out / "rows.json").exists():
        raise SystemExit(f"the test was run already, see {out / 'rows.json'}; it runs once")


def frozen_rows(device: str) -> dict[str, list[dict]]:
    if changed := changed_files(FROZEN):
        raise SystemExit(f"not the files of the plan: {', '.join(changed)}; stopped")
    removed = set(json.loads(REMOVED.read_text(encoding="utf-8")))
    chunks = [chunk for chunk in load_corpus(DATA) if chunk.paper_id not in removed]
    if corpus_hash(chunks) != FROZEN_CORPUS:
        raise SystemExit(f"not the corpus of the plan: {corpus_hash(chunks)}; stopped")
    chunks, _ = add_contexts(chunks, CONTEXTS)
    groups = {name: load_questions(path, "test", None) for name, path in GROUPS.items()}
    return search_group(chunks, groups, device)


def practice_rows(device: str) -> dict[str, list[dict]]:
    """The same code on the 27 practice papers. Every list must equal that of the practice run."""
    rows: dict[str, list[dict]] = {}
    for _, data, contexts, split, _ in SETS:
        chunks, _ = add_contexts(load_corpus(data), contexts)
        questions = [q for q in load_questions(data / "questions.jsonl", split, None) if q["answerable"]]
        groups = {"family": [q for q in questions if q["paper_id"] in SOURCE_PAPERS]}
        groups["plain"] = [q for q in questions if q["paper_id"] not in SOURCE_PAPERS]
        for key, found in search_group(chunks, groups, device).items():
            rows.setdefault(key, []).extend(found)
    saved = json.loads(Path("runs/family-names/rows.json").read_text(encoding="utf-8"))["rows"]
    for key, found in rows.items():
        want = {row["qid"]: row["passed"] for row in saved[key]}
        if {row["qid"]: row["passed"] for row in found} != want:
            raise SystemExit(f"{key} differs from the practice run; stopped")
        print(f"check: {len(want)} lists of {key} equal those of the practice run", flush=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--practice", action="store_true", help="run on the 27 practice papers, not on the test")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args(argv)
    out = TEST / ("practice" if args.practice else "result")
    if not args.practice:
        refuse_second_run(out)
    rows = practice_rows(args.device) if args.practice else frozen_rows(args.device)
    result = summary(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps({"summary": result, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    for name, c in {"GAIN": result["gain"], "HARM": result["harm"], **result["reported"]}.items():
        low, high = c["without_one_paper"]
        print(
            f"{name}: n {c['n']}, {100 * c['a']:.1f} -> {100 * c['b']:.1f}, {100 * c['diff']:+.1f} "
            f"[{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}], won {c['won']}, lost {c['lost']}, "
            f"one paper left out {100 * low:+.1f} to {100 * high:+.1f}, clear {c['clear']}"
        )
    print(result["outcome"], "Common alloys: warning." if result["common_warning"] else "Common alloys: no warning.")


if __name__ == "__main__":
    main()
