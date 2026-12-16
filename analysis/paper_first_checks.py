"""After-the-run checks of paper-first search (analysis/EXPLORATORY-paper-first.md). Dev only, no API call.

uv run python analysis/paper_first_checks.py runs/paper-first/paper_first.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for corpus in result["corpora"]:
    rows = {name: {q["qid"]: q for q in row["questions"]} for name, row in corpus["rows"].items()}
    print(f"\n== {corpus['papers']} papers")
    for row, control in (("P1", "C1"), ("P2", "C2"), ("P2-top20", "C20"), ("P2-top20", "H10"), ("P2-top20", "P2")):
        a, b = rows[control], rows[row]
        located = [qid for qid in b if b[qid]["hit_ctx"] is not None and not b[qid]["figure_only"]]
        won = [qid for qid in located if b[qid]["hit_ctx"] and not a[qid]["hit_ctx"]]
        lost = [qid for qid in located if a[qid]["hit_ctx"] and not b[qid]["hit_ctx"]]
        papers = sorted({b[qid]["paper_id"] for qid in located})
        print(f"{row} against {control}: won {len(won)}, lost {len(lost)}")
        print(f"  won by paper  {dict(Counter((b[q]['paper_id'][-12:], b[q]['source_type']) for q in won))}")
        print(f"  lost by paper {dict(Counter((b[q]['paper_id'][-12:], b[q]['source_type']) for q in lost))}")
        left_out = []
        for paper in papers:
            rest = [qid for qid in located if b[qid]["paper_id"] != paper]
            diff = sum(b[qid]["hit_ctx"] - a[qid]["hit_ctx"] for qid in rest) / len(rest)
            left_out.append(f"{paper[-12:]} {100 * diff:+.1f}")
        print(f"  without one paper: {', '.join(left_out)}")
    missed = [q for q in rows["P2-top20"].values() if q["hit_ctx"] is False and not q["figure_only"]]
    inside = sum(any(c.split("::")[0] == q["paper_id"] for c in q["passed"]) for q in missed)
    print(f"P2-top20 misses {len(missed)}, {inside} of them with the gold paper among its two papers")
