"""The pre-registered answer run on the larger corpus: 10 and 20 chunks with contexts, on the test split.

    uv run python -m alloy_rag.corpus_scale_answers preflight
    uv run python -m alloy_rag.corpus_scale_answers smoke
    uv run python -m alloy_rag.corpus_scale_answers run --prereg analysis/PREREGISTRATION-corpus-scale-answers.md
    uv run python -m alloy_rag.corpus_scale_answers report

Each row is an ordinary run_slice run (hybrid, section chunks, contexts, effort low), so the prompt, the answer model
and the scorer are those of the published rows. This module adds what run_slice does not have:
- a data folder without the papers that were left out of the larger corpus;
- preflight: the search of both rows, with no API call, must give exactly the lists of the search-only test run;
- a hard stop on the cost of the smoke run and both rows together, checked before each question;
- run starts only when git tracks the pre-registration, with no uncommitted change in it or in src/alloy_rag;
- report: the comparisons of the pre-registration.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import anthropic

from alloy_rag import run_slice
from alloy_rag.answer import USD_PER_MILLION_TOKENS
from alloy_rag.big_contexts import left_out
from alloy_rag.chunking import load_corpus
from alloy_rag.corpus_scale_test import blocked, compare_rows
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks
from alloy_rag.score import score_run
from alloy_rag.sweep_metrics import question_scores, rate

BIG = Path("data-big")
DATA = BIG / "corpus-1468"
RUNS = Path("runs/corpus-scale-answers")
PUBLISHED = Path("runs/from-int/test-hybrid-ctx")
SEARCH_RUN = Path("runs/corpus-scale-test/test.json")
ROWS = {"ctx-10": 10, "ctx-20": 20}
BUDGET_USD = 25.0
# No question of the run costs more than this, so a question is asked only when this much is left.
RESERVE_USD = 0.30
AA_GAP = 0.006  # the accuracy gap of the two identical published runs, results/test-aa.txt
# The questions for which another paper gives a different value of the same alloy and property (checked by hand).
RIVALS = frozenset(
    ["q0004", "q0006", "q0045", "q0060", "q0148", "q0158", "q0165", "q0174", "q0200", "q0213", "q0304", "q0317"]
)
COMPARISONS = {
    "A1 20 chunks against 10, 1,468 papers": ("ctx-10", "ctx-20"),
    "A2 10 chunks, 169 papers to 1,468": ("published", "ctx-10"),
    "A3 published row to 20 chunks at 1,468 papers": ("published", "ctx-20"),
}


class BudgetClient:
    """An Anthropic client that refuses the next question when the budget could be passed.

    spent_before is what earlier calls of this job cost. Only messages.parse is offered, the one call of answer.py.
    """

    def __init__(self, client, budget_usd: float, spent_before: float = 0.0):
        self.client, self.budget_usd, self.spent = client, budget_usd, spent_before
        self.messages = SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        if self.spent + RESERVE_USD > self.budget_usd:
            raise SystemExit(f"stopped at ${self.spent:.2f}: the budget is ${self.budget_usd:.2f}")
        response = self.client.messages.parse(**kwargs)
        self.spent += (
            sum((getattr(response.usage, kind) or 0) * price for kind, price in USD_PER_MILLION_TOKENS.items())
            / 1_000_000
        )
        return response


def spent_so_far(runs_dir: Path = RUNS) -> float:
    """What the saved answers of every run in runs_dir cost."""
    return sum(
        run_slice.cost_summary(run_slice._read_lines(path))["est_usd"] for path in runs_dir.glob("*/answers.jsonl")
    )


def prepare(big: Path = BIG, data: Path = DATA) -> int:
    """Make a data folder of links to the papers of the larger corpus that are not left out. Returns their number."""
    skipped = left_out(json.loads((big / "token_counts.json").read_text(encoding="utf-8")))
    n = 0
    for folder in ("gold", "distractors"):
        (data / "papers" / folder).mkdir(parents=True, exist_ok=True)
        for path in sorted((big / "papers" / folder).glob("*.md")):
            if path.stem in skipped:
                continue
            link = data / "papers" / folder / path.name
            if not link.exists():
                link.symlink_to(path.resolve())
            n += 1
    if not (data / "questions.jsonl").exists():
        (data / "questions.jsonl").symlink_to((big / "questions.jsonl").resolve())
    return n


def slice_args(run_id: str, k: int, split: str, llm: bool, limit: int | None = None) -> argparse.Namespace:
    arguments = ["--data", str(DATA), "--split", split, "--k", str(k), "--retriever", "hybrid", "--device", "mps"]
    arguments += ["--contexts", str(BIG / "contexts.jsonl"), "--cache-dir", str(BIG / "cache" / "embeddings")]
    arguments += ["--run-id", run_id, "--runs-dir", str(RUNS)]
    arguments += ["--llm"] if llm else []
    arguments += ["--limit", str(limit)] if limit else []
    return run_slice.parse_args(arguments)


def different_lists(answers: list[dict], searched: dict[str, list[str]]) -> list[str]:
    """The questions whose first chunks are not those of the search-only run, or that one of the two lacks."""
    got = {line["qid"]: line["retrieved_chunk_ids"] for line in answers}
    return sorted(
        qid
        for qid in got.keys() | searched.keys()
        if qid not in got or qid not in searched or got[qid][: len(searched[qid])] != searched[qid]
    )


def check_lists(run_id: str) -> None:
    rows = json.loads(SEARCH_RUN.read_text(encoding="utf-8"))["rows"]
    searched = {q["qid"]: q["passed"] for q in rows["hybrid+ctx@big"]["questions"]}
    answers = run_slice._read_lines(RUNS / run_id / "answers.jsonl")
    if different := different_lists(answers, searched):
        raise SystemExit(f"{run_id}: the search gives other chunks for {len(different)} questions: {different[:5]}")
    lengths = sorted({len(line["retrieved_chunk_ids"]) for line in answers})
    print(f"{run_id}: the first 10 chunks match the search-only run for all {len(answers)} questions; {lengths} chunks")


def answerable(scores: list[dict], drop: frozenset[str] = frozenset()) -> list[dict]:
    """The rows that accuracy counts. An unanswerable question is "correct" when the model abstains, so it is left
    out here, as in the scorer's accuracy."""
    return [row for row in scores if row["answerable"] and row["qid"] not in drop]


def passed_text_rates(run_dirs: dict[str, Path], split: str = "test") -> dict[str, tuple[float, float]]:
    """(value@ctx, hit@ctx) of each run over every chunk it passed on, 10 or 20, for the headline questions."""
    chunks = load_corpus(DATA)
    by_id, by_paper = {chunk.chunk_id: chunk for chunk in chunks}, chunks_by_paper(chunks)
    questions = {q["qid"]: q for q in run_slice.load_questions(DATA / "questions.jsonl", split, None)}
    gold = {qid: locate_gold_chunks(question, by_paper) for qid, question in questions.items()}
    rates = {}
    for name, run_dir in run_dirs.items():
        scores = [
            question_scores(
                questions[line["qid"]], line["retrieved_chunk_ids"], by_id, gold[line["qid"]], len(by_id), {}
            )
            for line in run_slice._read_lines(run_dir / "answers.jsonl")
        ]
        headline = [row for row in scores if not row["figure_only"]]
        rates[name] = (rate(headline, "value_ctx"), rate(headline, "hit_ctx"))
    return rates


def answered(run_dir: Path, qids: set[str]) -> int:
    """How many of the questions the run has answered. A run that never started has answered none."""
    path = run_dir / "answers.jsonl"
    return len(qids & {line["qid"] for line in run_slice._read_lines(path)}) if path.exists() else 0


def report() -> str:
    """The scores and the pre-registered comparisons. A row that the budget cut short is named, not scored or compared."""
    qids = {q["qid"] for q in run_slice.load_questions(DATA / "questions.jsonl", "test", None)}
    n_answered = {name: answered(RUNS / name, qids) for name in ROWS}
    complete = [name for name in ROWS if n_answered[name] == len(qids)]
    paper_of = {q["qid"]: q["paper_id"] for q in run_slice._read_lines(DATA / "questions.jsonl")}
    scores = {"published": run_slice._read_lines(PUBLISHED / "scores.jsonl")}
    summaries = {"published": json.loads((PUBLISHED / "summary.json").read_text(encoding="utf-8"))}
    for name in complete:
        summaries[name] = score_run(RUNS / name, DATA)
        scores[name] = run_slice._read_lines(RUNS / name / "scores.jsonl")
    names = (
        "accuracy",
        "wrong_state_rate",
        "other_paper_rate",
        "wrong_other_paper_rate",
        "citation_ok_rate",
        "false_abstain_rate",
    )
    names += ("abstention_accuracy", "errors")
    lines = [
        "# Answers on the larger corpus, test split",
        "",
        "| row | value@ctx | hit@ctx | " + " | ".join(names) + " | cost |",
    ]
    lines.append("| --- " * (len(names) + 4) + "|")
    in_text = passed_text_rates({"published": PUBLISHED} | {name: RUNS / name for name in complete})
    for name, summary in summaries.items():
        m = summary["by_split"]["test"]
        cells = [str(m[key]) if key == "errors" else f"{100 * m[key]:.1f}" for key in names]
        cells = [f"{100 * value:.1f}" for value in in_text[name]] + cells
        lines.append(f"| {name} | " + " | ".join(cells) + f" | ${summary['cost_usd']:.2f} |")
    for name in ROWS:
        if name not in complete:
            lines += [
                "",
                f"{name} is incomplete: {n_answered[name]} of {len(qids)} questions answered. It is not compared.",
            ]
    for title, drop in (("All 175 answerable questions", frozenset()), ("Without the 12 with a rival value", RIVALS)):
        lines += [
            "",
            f"## {title}",
            "",
            "| comparison (B - A) | A | B | diff [95 % CI] | won/lost | one paper left out |",
        ]
        lines[-1] += " verdict |"
        lines.append("| --- " * 7 + "|")
        for name, (a, b) in COMPARISONS.items():
            if a not in scores or b not in scores:
                continue
            kept = [answerable(scores[side], drop) for side in (a, b)]
            c = compare_rows(*kept, "correct", paper_of)
            low, high = c["without_one_paper"]
            clear = c["clear"] and abs(c["diff"]) > AA_GAP
            lines.append(
                f"| {name} | {100 * c['a']:.1f} | {100 * c['b']:.1f} | {100 * c['diff']:+.1f} "
                f"[{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}] | {c['won']}/{c['lost']} | "
                f"{100 * low:+.1f} to {100 * high:+.1f} | {'clear' if clear else 'not clear'} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["preflight", "smoke", "run", "report"])
    parser.add_argument("--prereg", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.step == "report":
        text = report()
        (RUNS / "report.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return
    print(f"{prepare()} papers in {DATA}", flush=True)
    if args.step == "preflight":
        for name, k in ROWS.items():
            run_slice.run(slice_args(f"search-{name}", k, "test", llm=False))
            check_lists(f"search-{name}")
        return
    if args.step == "run":
        if args.prereg is None:
            parser.error("run needs --prereg")
        # A resume after a crash is allowed, so only the commit state is checked, not an earlier result.
        if problem := blocked(args.prereg, RUNS):
            raise SystemExit(f"answer run refused: {problem}")
    client = BudgetClient(anthropic.Anthropic(), BUDGET_USD, spent_so_far())
    if args.step == "smoke":
        run_slice.run(slice_args("smoke-dev", 20, "dev", llm=True, limit=3), client)
        print(json.dumps(run_slice._read_lines(RUNS / "smoke-dev" / "answers.jsonl")[0], ensure_ascii=False)[:1500])
    else:
        for name, k in ROWS.items():
            run_slice.run(slice_args(name, k, "test", llm=True), client)
            check_lists(name)
    print(f"spent on this job so far: ${client.spent:.2f} of ${BUDGET_USD:.2f}")


if __name__ == "__main__":
    main()
