# Exploratory plan: pick the paper first, then read it (dev only)

Written 2026-12-15, before any row below was run. Exploratory, dev only, retrieval only, no API call.

## Why
In the 1,477-paper corpus (analysis/EXPLORATORY-corpus-scale.md) the hybrid misses 29 of 99 gold chunks, and for 25 of
them the gold paper is already in the top 10. So the paper is found and the wrong part of it is passed on.

**Already seen when this was written:** the gold paper is one of the two papers with the most chunks in the top 10 for
101 of the 111 answerable questions, and the first for 97. That nearly fixes what P1 and P2 score on value@ctx. What is
not known is the comparison that matters: plain hybrid search given the same amount of text.

## The switch
Paper-first search takes the hybrid top 10, ranks the papers by how many of those chunks they have (ties: the paper
with the best-ranked chunk first), and returns every chunk of the best papers, in document order.

## The rows (hybrid with bge-small, no contexts, 169 and 1,477 papers)
| Row | What is passed on |
| --- | --- |
| H10 | the hybrid top 10, the baseline |
| P1 | every chunk of the best paper |
| P2 | every chunk of the best two papers |
| P2-top20 | the 20 chunks of the best two papers that the hybrid ranks highest |
| C1, C2, C20 | the controls of P1, P2 and P2-top20: the plain hybrid list, cut for each question where its text reaches the length of that row's text. A control never gets less text than its row |

P2-top20 ranks with the hybrid built on the whole corpus, so a chunk that neither list has in its top 100 comes last,
in document order.

## Metrics
hit@ctx (99 questions) and value@ctx (111) over everything passed on, the mean index tokens, and the paired paper-level
bootstrap (B = 2000, seed 0). hit@ctx decides, because a whole paper has many numbers and can hold the gold value by
accident, which value@ctx counts.

## The rule, fixed now
Paper-first is worth one paid dev run when, in the 1,477-paper corpus, P2 against C2 wins at least 5 more questions
than it loses on hit@ctx, and the wins come from at least 2 papers. The second part is there because 17 of the 29
misses ask about one paper's tables, and one paper must not decide this. P1 and P2-top20 are judged by the same rule
against their own controls; if several pass, the one with the fewest tokens is proposed. A paid run still needs a go.

## Expected, written down first
P2 beats C2 by 5 to 15 questions. P1 is close to P2, because the best paper is the gold one for 97 of the 101.

## What this cannot show
Whether the answer model does well with two whole papers, one of them wrong. On dev it answered 110 of 111 questions
from the whole gold paper alone, but a second paper can add sibling values, and more text can invite made-up answers.

## Result (2026-12-15)
| 1,477 papers | hit@ctx | value@ctx | Tokens | hit@ctx against its control [95 % CI] | Won/lost | Rule |
| --- | --- | --- | --- | --- | --- | --- |
| H10 | 70.7 | 68.5 | 1,834 | - | - | - |
| P1 | 85.9 | 87.4 | 3,876 | +4.0 [-6.8, +22.6] (C1: 81.8) | 8/4 | fails |
| P2 | 89.9 | 91.0 | 7,890 | +3.0 [-7.4, +20.7] (C2: 86.9) | 6/3 | fails |
| P2-top20 | 88.9 | 87.4 | 3,331 | +10.1 [-2.0, +35.8] (C20: 78.8) | 12/2 | passes |

On the 169 papers P2-top20 gives 96.0 % against 80.8 % for its control (15/0), and P2 99.0 % against 94.9 % (4/0).

- **P2, the main row, fails.** Two whole papers find little more than plain hybrid search with the same amount of text.
  My expectation (P2 wins by 5 to 15 questions) was wrong.
- **P2-top20 passes the rule as written, but not what the rule was for.** Its 12 wins come from 3 papers, so the
  2-paper condition holds. But 10 of them ask about one table of one paper, and without that paper the gain is 0.0
  points (2 won, 2 lost). It should have asked for a gain that survives leaving any one paper out. It was also one of
  three rows that could pass. So no paid run is proposed on this evidence.
- **What that table is.** Table 3 of doi_10_3390__e16020870 names its alloys Al0, Al0.25 ... Al1.5, and the full
  formula is not in the row or column labels. The hybrid ranks other chunks of the same paper above it. Ranking only
  the chunks of two papers puts it back.
- **The contexts' dev gain has the same source.** On the 169 papers, 15 of the 16 questions they win ask about this
  table. The difference is the test split, where the contexts are better on 4 papers, tied on 8 and worse on 1
  (analysis/RESULTS.md, section 4). Paper-first has no such evidence.
- **More text helps by itself.** Against the plain top 10, P2-top20 wins 18 and loses none, and 5 of those are from
  other papers. Its control wins some of the same questions.
- **What is still missed.** P2-top20 misses 11 questions, 10 of them because the gold paper is not one of its two.
  7 of the 11 ask about the Q235 steel substrate, which many papers name.

So this dev set cannot say more about ideas of this kind: one table holds 17 of its 99 located questions. A
later plan should ask for a gain that holds whichever single paper is left out.
