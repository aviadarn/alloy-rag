"""After-the-run checks of the corpus-scale curve (analysis/EXPLORATORY-corpus-scale.md). Dev only, no API call.

    uv run python analysis/corpus_scale_checks.py data-big runs/corpus-scale/curve.json

1. Right paper, wrong chunk: how often the gold paper is in the hybrid's top 10, and leads it.
2. For each question the hybrid loses in the full corpus: do the new chunks above the gold chunk come from papers that
   name the question's alloy (kept by the collision rule, because they name it fewer than 5 times)?
3. How many dev questions have an alloy that a kept distractor names, in the published and in the full corpus.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from alloy_rag.data.aliases import gold_alloy_mentions
from alloy_rag.data.compositions import composition_key
from alloy_rag.run_slice import load_questions

big, curve = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
points = {(p["row"], p["corpus"], p["seed"]): p for p in curve["points"]}
base, full = points["hybrid", "base", None], points["hybrid", "all", None]
questions = {q["qid"]: q for q in load_questions(big / "questions.jsonl", "dev", None)}


def paper(chunk_id: str) -> str:
    return chunk_id.split("::")[0]


for name, point in (("169 papers", base), ("full corpus", full)):
    rows = [q for q in point["questions"] if q["answerable"] and not q["figure_only"]]
    ranked = {q["qid"]: [paper(c) for c in q["retrieved"]] for q in rows}
    leads = {qid: sorted(set(ps), key=lambda p, ps=ps: (-ps.count(p), ps.index(p))) for qid, ps in ranked.items()}
    missed = [q for q in rows if q["hit10"] is False]
    print(
        f"{name}: {len(rows)} answerable; gold paper in the top 10 for "
        f"{sum(q['paper_id'] in ranked[q['qid']] for q in rows)}, with the most chunks for "
        f"{sum(leads[q['qid']][0] == q['paper_id'] for q in rows)}, in the top 2 papers for "
        f"{sum(q['paper_id'] in leads[q['qid']][:2] for q in rows)}; missed {len(missed)} of "
        f"{sum(q['hit10'] is not None for q in rows)} located gold chunks, "
        f"{sum(q['paper_id'] in ranked[q['qid']] for q in missed)} of them with the gold paper in the top 10"
    )

key_of = {qid: composition_key(q["composition_formula"]) for qid, q in questions.items()}
keys = set(key_of.values())
published = {path.stem for path in Path("data/papers/distractors").glob("*.md")}
mentions = {
    path.stem: gold_alloy_mentions(path.read_text(encoding="utf-8"), keys)
    for path in sorted((big / "papers" / "distractors").glob("*.md"))
}
before = {q["qid"]: q for q in base["questions"]}
print("\nhybrid losses:")
for q in full["questions"]:
    if q["qid"] in full["vs_base"]["losses"]:
        key = key_of[q["qid"]]
        new = [paper(c) for c in q["retrieved"] if c not in before[q["qid"]]["retrieved"]]
        naming = [p for p in new if p != q["paper_id"] and mentions.get(p, {}).get(key, 0) > 0]
        rank = f"{before[q['qid']]['gold_rank100']} -> {q['gold_rank100']}"
        print(
            f"  {q['qid']} {questions[q['qid']]['composition_formula'][:40]}: gold rank {rank}; {len(new)} new chunks, {len(naming)} from papers naming it"
        )

for name, papers in (("published 150", published), ("all 1,458", set(mentions))):
    counts = {qid: sum(mentions[p].get(key, 0) > 0 for p in papers) for qid, key in key_of.items()}
    by_key = Counter({key_of[qid]: n for qid, n in counts.items()})
    print(f"\n{name}: {sum(n > 0 for n in counts.values())} of {len(counts)} dev questions have an alloy that a kept")
    print(f"  distractor names; papers per alloy: {dict(by_key.most_common())}")
