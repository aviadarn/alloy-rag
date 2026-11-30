# Exploratory plan: sentence entries for values quoted in prose (dev only)

Written 2026-11-30, before any number of this grid existed. Like analysis/EXPLORATORY-retrieval-v2.md, every row here
is exploratory and dev-only; the sweep refuses the test split.

## Why
Questions whose value is quoted in running text are the weakest type. On the 31 test ones, hybrid + contexts scores
77.4 % and v2-best 83.9 %, and the gold chunk is in the top 10 for 68.8 % and 75.0 % of the 16 whose gold chunk could
be located. A sentence that holds the value is diluted inside a chunk of up to 400 tokens.

## The switch
S7 `sentences=1` (src/alloy_rag/retrieval_v2.py): each prose sentence that holds a digit is also indexed, in BM25 and
in dense, as a small entry made of the sentence before it and the sentence, with its chunk's header and context. A
hit on an entry counts for its chunk, at the entry's best rank, as table rows do (S5).

## The grid (`--grid sentences`, device mps, the contexts file of the v2 sweep)
| Row | Settings |
| --- | --- |
| R1 | defaults (hybrid + contexts) |
| S7 | sentences=1 |
| BEST | embedder=large, neighbours=1, query_expansion=1 |
| BEST-S7 | BEST plus sentences=1 |

## The rule, fixed now
S7 is kept when BEST-S7 wins at least 1 question on hit@ctx against BEST and loses at most 1 (the rule that chose
BEST). S7 against R1 and the 22 dev quote questions are reported apart and do not decide.

## Expected, written down first
The room is small: on dev, BEST already finds a gold chunk for about 98 % of the located questions, and for 89.5 %
of the 19 located quote questions in its top 10. A gain of 1 or 2 questions is the most this grid can show, so it can
at best say "worth one test run". A kept S7 does not run on test without its own pre-registration and Aviad's go.

## Addendum (2026-11-30, after the first four rows were seen)
The first four rows gave: S7 against R1 won 1 quote question and lost 28 table questions on hit@ctx; BEST-S7 against
BEST won 1 and lost 1 (hit@ctx 98.0 % for both, hit@10 96.0 % against 89.9 %). So the entries push tables down.
After seeing this, one variant was added: `sentences=bm25`, with the entries in BM25 only, as rows S7b (R1 plus it)
and BEST-S7b (BEST plus it). It is chosen with the dev numbers in view, so its dev numbers are tuned on dev. The rule
for it is the same: BEST-S7b is kept when it wins at least 1 question on hit@ctx against BEST and loses at most 1.
No test run follows without its own pre-registration and Aviad's go.

## Result (2026-11-30)
BEST-S7 and BEST-S7b each won 1 question and lost 1 against BEST, so by the rule both are kept; on R1 the entries
lost 28 (S7) and 7 (S7b) table questions for 1 quote question. They push the gold chunk down for most questions, so
the net gain is zero, and Aviad agreed not to spend a test run on them. Numbers: results/sentences-sweep-dev.md.
