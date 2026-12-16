"""The pre-registered test of a second try: ask with 10 chunks, and ask again with 20 only after "not found".

    uv run python -m alloy_rag.retry_not_found replay
    uv run python -m alloy_rag.retry_not_found smoke
    uv run python -m alloy_rag.retry_not_found run --prereg analysis/PREREGISTRATION-retry-not-found.md
    uv run python -m alloy_rag.retry_not_found report

Both steps are ordinary run_slice runs (hybrid, section chunks, contexts, effort low), so the prompt, the answer model
and the scorer are those of the published rows. This module adds:
- the second step: a data folder with the same papers and only the questions that the first step did not find;
- the merged row: the second answer where there is one, the first answer everywhere else, and the cost of both;
- a hard stop on everything this test costs: contexts, question wording, smoke run and both steps;
- replay: the merge on the saved rows of corpus_scale_answers, with no API call, as a check of the code;
- report: the comparison of the pre-registration, and what the second try did to each question.
"""

import argparse
import hashlib
import json
from pathlib import Path

import anthropic

from alloy_rag import corpus_scale_answers, run_slice
from alloy_rag.answer import USD_PER_MILLION_TOKENS
from alloy_rag.big_contexts import row_usd
from alloy_rag.chunking import load_corpus
from alloy_rag.corpus_scale_answers import AA_GAP, BudgetClient, answerable, spent_so_far
from alloy_rag.corpus_scale_test import blocked, compare_rows
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.score import score_run
from alloy_rag.sweep_metrics import question_scores, rate

BIG = Path("data-big")
DATA = BIG / "corpus-retry"
SECOND_DATA = BIG / "corpus-retry-second"
SMOKE_DATA = BIG / "corpus-retry-smoke"
CONTEXTS = BIG / "contexts-retry.jsonl"
OLD_CONTEXTS = BIG / "contexts.jsonl"
WORDING = BIG / "corpus-retry-wording.jsonl"
RUNS = Path("runs/retry-not-found")
# Not in RUNS: its lines repeat the answers of both steps, and spent() counts every answer in RUNS.
MERGED = Path("runs/retry-not-found-merged")
K_FIRST, K_SECOND = 10, 20
BUDGET_USD = 20.0
# The files that the plan froze before the run. The run refuses to start with any other.
FROZEN = {
    DATA / "questions.jsonl": "704e9935b846dde5e56ed9697ea5ad91710816dda93db57351dc4a662370b13e",
    CONTEXTS: "f41c2b9a8d6ac43142450f5e8cd7772ef874c1a73c2badea945fcb2a426701fb",
}
FROZEN_PAPERS = "b19efbe969a38272103cc9f4d67648f3cf21e5e29c20ed3985595e30aff123c4"
# The questions on oxidation rate constants, a kind of value that no earlier test question asked for.
OXIDATION = "oxidation_rate_constant"


def changed_files(frozen: dict[Path, str]) -> list[str]:
    """The frozen files that are missing or not the ones of the plan."""
    return [
        str(path)
        for path, digest in frozen.items()
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest
    ]


def papers_digest(data: Path) -> str:
    """One hash over the names and the text of every paper of a corpus."""
    digest = hashlib.sha256()
    for path in sorted((data / "papers").glob("*/*.md"), key=lambda path: path.stem):
        digest.update(path.stem.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def not_found_qids(lines: list[dict]) -> set[str]:
    """The questions that the model answered with "not found". A failed call or a refusal has no such answer."""
    return {line["qid"] for line in lines if line["not_found"] is True}


def merge(first: list[dict], second: list[dict]) -> list[dict]:
    """One line per question: the second answer after "not found", and the first answer otherwise.

    The tokens are the sum of both calls, so the cost of the merged row is the cost of the whole method. A question
    that was not found and has no second line stops the merge: the second step did not finish.
    """
    again = {line["qid"]: line for line in second}
    wanted = not_found_qids(first)
    if wanted != wanted & again.keys():
        raise SystemExit(f"the second step is incomplete: {len(wanted - again.keys())} questions have no second answer")
    merged = []
    for line in first:
        if line["qid"] not in wanted:
            merged.append(line | {"tries": 1})
            continue
        later = again[line["qid"]]
        tokens = {kind: line.get(kind, 0) + later.get(kind, 0) for kind in USD_PER_MILLION_TOKENS}
        merged.append(later | tokens | {"tries": 2})
    return merged


def prepare_second(first: list[dict], data: Path = DATA, second_data: Path = SECOND_DATA) -> int:
    """The data folder of the second step: the same papers, and only the questions not found. Returns their number."""
    wanted = not_found_qids(first)
    lines = (data / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    text = "".join(line + "\n" for line in lines if json.loads(line)["qid"] in wanted)
    second_data.mkdir(parents=True, exist_ok=True)
    if not (second_data / "papers").exists():
        (second_data / "papers").symlink_to((data / "papers").resolve())
    path = second_data / "questions.jsonl"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} holds other questions than the first step left open; it is from another run")
    path.write_text(text, encoding="utf-8")
    return len(wanted)


def spent(runs: Path = RUNS, contexts: Path = CONTEXTS, old: Path = OLD_CONTEXTS, wording: Path = WORDING) -> float:
    """What this test has cost so far: the new contexts, the wording of the questions and every saved answer."""
    paid_before = {row["chunk_id"] for row in run_slice._read_lines(old)}
    usd = sum(row_usd(row) for row in run_slice._read_lines(contexts) if row["chunk_id"] not in paid_before)
    for row in run_slice._read_lines(wording):
        usage, price = row["usage"], USD_PER_MILLION_TOKENS
        tokens = usage["input_tokens"] * price["input_tokens"] + usage["output_tokens"] * price["output_tokens"]
        usd += tokens / 1_000_000
    return usd + spent_so_far(runs)


def slice_args(run_id: str, k: int, data: Path, split: str) -> argparse.Namespace:
    arguments = ["--data", str(data), "--split", split, "--k", str(k), "--retriever", "hybrid", "--device", "mps"]
    arguments += ["--contexts", str(CONTEXTS), "--cache-dir", str(BIG / "cache" / "embeddings"), "--llm"]
    arguments += ["--run-id", run_id, "--runs-dir", str(RUNS)]
    return run_slice.parse_args(arguments)


def prepare_smoke(data: Path = DATA, smoke: Path = SMOKE_DATA) -> int:
    """A data folder with two answerable and two unanswerable dev questions, so that both steps run."""
    dev = [q for q in run_slice._read_lines(data / "questions.jsonl") if q["split"] == "dev" and not q["figure_only"]]
    chosen = [q for kind in (True, False) for q in [q for q in dev if q["answerable"] is kind][:2]]
    smoke.mkdir(parents=True, exist_ok=True)
    if not (smoke / "papers").exists():
        (smoke / "papers").symlink_to((data / "papers").resolve())
    (smoke / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in chosen), encoding="utf-8")
    return len(chosen)


def both_steps(client: BudgetClient, name: str, data: Path, second_data: Path, split: str) -> None:
    """Ask every question of the split with K_FIRST chunks, and those not found again with K_SECOND."""
    run_slice.run(slice_args(f"{name}first", K_FIRST, data, split), client)
    print(f"after the first step: ${client.spent:.2f}", flush=True)
    n = prepare_second(run_slice._read_lines(RUNS / f"{name}first" / "answers.jsonl"), data, second_data)
    print(f"{n} questions were not found and are asked again with {K_SECOND} chunks", flush=True)
    if n:
        run_slice.run(slice_args(f"{name}second", K_SECOND, second_data, split), client)


def write_merged(first_dir: Path, second_dir: Path, out: Path) -> None:
    """Save the merged row as a run folder that score_run can read. Its config is the one of the first step."""
    lines = merge(
        run_slice._read_lines(first_dir / "answers.jsonl"), run_slice._read_lines(second_dir / "answers.jsonl")
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text((first_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (out / "answers.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    run_slice._write_json(run_slice.cost_summary(lines), out / "cost.json")


def gave_value(row: dict) -> bool:
    """Whether a scored answer is a value. A failed call and a refusal are not: they have no citation to check."""
    return not row["abstained"] and row["citation_ok"] is not None


def with_wrong(rows: list[dict]) -> list[dict]:
    """The scored rows with "wrong": an answerable question that got a value, and not the right one."""
    return [row | {"wrong": bool(row["answerable"] and not row["correct"] and gave_value(row))} for row in rows]


def second_try_counts(first: list[dict], merged: list[dict]) -> dict[str, int]:
    """What became of the questions that the first step did not find, from the scored rows of both."""
    later = {row["qid"]: row for row in merged}
    tried = [later[row["qid"]] for row in first if row["abstained"]]
    yes, no = ([row for row in tried if row["answerable"] is kind] for kind in (True, False))
    return {
        "answerable, now right": sum(row["correct"] for row in yes),
        "answerable, now a wrong value": sum(not row["correct"] and gave_value(row) for row in yes),
        "answerable, still not found": sum(row["abstained"] for row in yes),
        "no answer exists, still not found": sum(row["abstained"] for row in no),
        "no answer exists, now a made-up value": sum(gave_value(row) for row in no),
        "the second call failed or was refused": sum(not row["abstained"] and not gave_value(row) for row in tried),
    }


def text_rates(run_dir: Path, data: Path) -> tuple[float, float]:
    """(value@ctx, hit@ctx) over every chunk that the last call of each question was given."""
    chunks = load_corpus(data)
    by_id, by_paper = {chunk.chunk_id: chunk for chunk in chunks}, chunks_by_paper(chunks)
    questions = {q["qid"]: q for q in run_slice._read_lines(data / "questions.jsonl")}
    rows = []
    for line in run_slice._read_lines(run_dir / "answers.jsonl"):
        question = questions[line["qid"]]
        gold = locate_gold_chunks(question, by_paper)
        rows.append(question_scores(question, line["retrieved_chunk_ids"], by_id, gold, len(by_id), {}))
    headline = [row for row in rows if not row["figure_only"]]
    return rate(headline, "value_ctx"), rate(headline, "hit_ctx")


def rate_of(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def comparison_line(name: str, a: list[dict], b: list[dict], field: str, paper_of: dict[str, str]) -> str:
    c = compare_rows(a, b, field, paper_of)
    low, high = c["without_one_paper"]
    clear = c["clear"] and abs(c["diff"]) > AA_GAP
    return (
        f"| {name} | {c['n']} | {100 * c['a']:.1f} | {100 * c['b']:.1f} | {100 * c['diff']:+.1f} "
        f"[{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}] | {c['won']}/{c['lost']} | {100 * low:+.1f} to "
        f"{100 * high:+.1f} | {'clear' if clear else 'not clear'} |"
    )


def report(first_dir: Path, second_dir: Path, merged_dir: Path, data: Path) -> str:
    """The table of both rows, the comparison with and without the oxidation questions, and the second tries."""
    split = json.loads((first_dir / "config.json").read_text(encoding="utf-8"))["args"]["split"]
    questions = {q["qid"]: q for q in run_slice._read_lines(data / "questions.jsonl") if q["split"] == split}
    done = {line["qid"] for line in run_slice._read_lines(first_dir / "answers.jsonl")}
    if done != questions.keys():
        return f"The first step is incomplete: {len(done)} of {len(questions)} questions. Nothing is scored."
    write_merged(first_dir, second_dir, merged_dir)
    names = ("accuracy", "wrong_state_rate", "false_abstain_rate", "abstention_accuracy", "citation_ok_rate", "errors")
    lines = ["# Ask again after not found", "", "| row | value@ctx | hit@ctx | " + " | ".join(names) + " | cost |"]
    lines.append("| --- " * (len(names) + 4) + "|")
    scores = {}
    for name, run_dir in (("10 chunks", first_dir), ("10, then 20 after not found", merged_dir)):
        summary = score_run(run_dir, data)
        scores[name] = with_wrong(run_slice._read_lines(run_dir / "scores.jsonl"))
        m = summary["by_split"][split]
        cells = [percent(value) for value in text_rates(run_dir, data)]
        cells += [str(m[key]) if key == "errors" else percent(m[key]) for key in names]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | ${summary['cost_usd']:.2f} |")
    first, merged = scores.values()
    paper_of = {qid: q["paper_id"] for qid, q in questions.items()}
    oxidation = frozenset(qid for qid, q in questions.items() if q["property"].endswith(OXIDATION))
    lines += ["", "| comparison (B - A) | n | A | B | diff [95 % CI] | won/lost | one paper left out | verdict |"]
    lines.append("| --- " * 8 + "|")
    groups = [("all", frozenset())] + ([("without oxidation", oxidation)] if oxidation else [])
    for group, drop in groups:
        for field, label in (("correct", "accuracy"), ("wrong", "wrong values")):
            a, b = answerable(first, drop), answerable(merged, drop)
            lines.append(comparison_line(f"{label}, {group}", a, b, field, paper_of))
    lines += ["", "| what the second try did | questions |", "| --- | --- |"]
    counts = second_try_counts(first, merged)
    lines += [f"| {name} | {n} |" for name, n in counts.items()]
    right, values = counts["answerable, now right"], sum(n for name, n in counts.items() if ", now " in name)
    lines += [
        "",
        f"Values that the second try brought: {values}, right: {right} ({percent(rate_of(right, values))} %).",
    ]
    ids = {line["qid"]: line["retrieved_chunk_ids"] for line in run_slice._read_lines(first_dir / "answers.jsonl")}
    moved = [
        line["qid"]
        for line in run_slice._read_lines(second_dir / "answers.jsonl")
        if line["qid"] in ids and line["retrieved_chunk_ids"][: len(ids[line["qid"]])] != ids[line["qid"]]
    ]
    lines += ["", f"Second tries whose first {K_FIRST} chunks are not those of the first try: {len(moved)}."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["replay", "smoke", "run", "report"])
    parser.add_argument("--prereg", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.step == "replay":
        old = corpus_scale_answers
        print(report(old.RUNS / "ctx-10", old.RUNS / "ctx-20", Path("runs/retry-replay"), old.DATA))
        return
    if args.step == "report":
        text = report(RUNS / "first", RUNS / "second", MERGED, DATA)
        MERGED.mkdir(parents=True, exist_ok=True)
        (MERGED / "report.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return
    if args.step == "run":
        if args.prereg is None:
            parser.error("run needs --prereg")
        # A resume after a crash is allowed, so only the commit state is checked, not an earlier result.
        if problem := blocked(args.prereg, RUNS):
            raise SystemExit(f"run refused: {problem}")
        changed = changed_files(FROZEN)
        changed += [] if papers_digest(DATA) == FROZEN_PAPERS else [str(DATA / "papers")]
        if changed:
            raise SystemExit(f"run refused: not the files of the plan: {', '.join(changed)}")
    client = BudgetClient(anthropic.Anthropic(), BUDGET_USD, spent())
    if args.step == "smoke":
        prepare_smoke()
        smoke_second = SMOKE_DATA.with_name(f"{SMOKE_DATA.name}-second")
        both_steps(client, "smoke-", SMOKE_DATA, smoke_second, "dev")
        print(report(RUNS / "smoke-first", RUNS / "smoke-second", Path(f"{MERGED}-smoke"), SMOKE_DATA))
    else:
        both_steps(client, "", DATA, SECOND_DATA, "test")
    print(f"spent on this test so far: ${client.spent:.2f} of ${BUDGET_USD:.2f}")


if __name__ == "__main__":
    main()
