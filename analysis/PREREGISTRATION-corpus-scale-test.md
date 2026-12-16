# Pre-registration: search in the larger corpus, on the test split (one run)

Sections 1 to 6 were written 2026-12-16 while the contexts of the new papers were still being written, before any row
with contexts was run in the larger corpus, on dev or test. Section 7 was added after the dev rehearsal. All of it was
committed before the test run.

## 1. The question
The published results use 169 papers. With 1,477 papers the plain hybrid search loses 6 to 7 points on dev
(analysis/EXPLORATORY-corpus-scale.md). Do chunk contexts, which gave the largest gain in the 169-paper corpus, still
help when there are about 9 times more papers? Retrieval only: no answer model is called.

## 2. The corpora
- **169**: the published corpus, unchanged.
- **big**: 1,468 papers, 47,500 chunks. It is the 1,477-paper corpus of the dev curve without 9 papers.
- **The 9 papers left out** have at least one context prompt over 100,000 tokens, where Claude Haiku 5.5 costs 5 times
  more: PMC10141355, PMC11580296, PMC12023000, PMC12746421, PMC12947624, PMC13261796, PMC13527155, PMC13592404 and
  PMC13761209. All are added distractors. The choice used token counts only, and they are left out of every row of
  the big corpus, with and without contexts. PMC13592404 is a short paper with one very long chunk.
- **Contexts**: the published 5,121 are kept. The others are written by the same model with the same prompt and
  settings (src/alloy_rag/big_contexts.py calls contextualize.context_for_chunk).

## 3. The rows
Hybrid search (BM25 + dense, RRF), section chunks, top 10, in both corpora:
hybrid, hybrid+ctx (bge-small), hybrid-large, hybrid-large+ctx (bge-large).
In the big corpus also P2-top20 and its same-text control C20, as defined in analysis/EXPLORATORY-paper-first.md,
without and with contexts.

## 4. The comparisons (B minus A)
| | A | B | Decides |
| --- | --- | --- | --- |
| **C1, primary** | hybrid@big | hybrid+ctx@big | value@ctx |
| C2 | hybrid+ctx@169 | hybrid+ctx@big | value@ctx |
| C3 | C20@big | P2-top20@big | hit@ctx |
| C4 | hybrid@big | hybrid-large@big | value@ctx |

value@ctx counts a question when a passed chunk of the gold paper writes the gold value. hit@ctx counts it when the
located gold chunk is passed. For a top-10 row they equal value@10 and hit@10. C3 uses hit@ctx because its lists are
longer, and a longer list can hold the value by accident.

**The rule.** A difference is clear when both hold:
1. the 95 % interval of the paired paper-level bootstrap (B = 2000, seed 0) excludes 0;
2. the difference keeps its sign whichever single paper is left out.

The second part is new in this project. On dev one table of one paper decided several comparisons. Only C1 is the
primary result. C2 to C4 are secondary, with no correction for several comparisons. All other numbers are descriptive.

## 5. What we expect, written down first
- C1: contexts win by 10 to 18 points. Whether that is clear is open: in the 169-paper corpus the same difference was
  +15.4 [+0.0, +36.0], not clear, while hit@10 (+17.3) was. value@ctx still decides here, because it covers 175
  questions and hit@ctx 81, and changing the metric because of a seen test result would be choosing the winner.
- C2: contexts lose 1 to 5 points in the larger corpus, not clearly.
- C3: no clear difference. The dev gain came from one paper.
- C4: bge-large is ahead by 0 to 6 points, not clearly.

"No clear difference" is a valid result and will be reported as it is.

## 6. Rules and disclosures
- One run. The runner (src/alloy_rag/corpus_scale_test.py) refuses to start when this file or src/alloy_rag has
  uncommitted changes, or when a test result exists.
- The runner stops when hybrid@169 or hybrid+ctx@169 is more than one question away from its published value. The
  published rows ran on CPU and this run uses mps, so a difference of one question is allowed.
- A crash may be resumed with the same settings. If a code fix is needed after the commit, it is reported.
- The 169-paper test results were published and seen before this was written, including the contexts row. No test
  question has been run on the larger corpus.
- With 13 test papers only large differences can be clear.
- The corpus was cleaned with a rule that knows the gold alloys: a new paper that names one at least 5 times is left
  out. So the larger corpus is easier than a real collection of the same size.
- The larger corpus has not been checked for second valid answers. That matters for an answer run, not for this one,
  because both metrics accept only chunks of the gold paper.

## 7. Added after the dev rehearsal, before the commit and the test run
The contexts: 47,500 of 47,500 chunks, no error, no empty one, $18.49 for the 42,379 new ones. File sha256 (first 16)
5eafa44d2cc7a51e, corpus hash e04dd760e0ad6b31.

The runner was run once on dev, to check the code from end to end. No code, row, comparison, rule or expectation was
changed after it. hybrid@169 and hybrid+ctx@169 gave the published dev values exactly. What was seen on dev:

| | Diff [95 % CI] | Won/lost | With one paper left out | By the rule |
| --- | --- | --- | --- | --- |
| C1 | +13.5 [-2.7, +44.3] | 17/2 | +1.1 to +21.5 | not clear |
| C2 | -9.0 [-17.3, -4.3] | 0/10 | -10.2 to -6.1 | clear |
| C3 | +10.1 [-2.0, +35.8] | 12/2 | +0.0 to +15.5 | not clear |
| C4 | +5.4 [-2.8, +16.4] | 7/1 | -1.2 to +7.6 | not clear |

So on dev the contexts row loses more in the larger corpus than section 5 expects. The expectation stays as written.
The best dev row in the larger corpus is hybrid-large+ctx (value@ctx 87.4). It has no comparison of its own here, so
its test numbers are descriptive.

The run:

    uv run python -m alloy_rag.corpus_scale_test --prereg analysis/PREREGISTRATION-corpus-scale-test.md
