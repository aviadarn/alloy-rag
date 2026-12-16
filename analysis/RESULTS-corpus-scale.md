# Results: search in the larger corpus, on the test split

Run once on 2026-12-16, at commit 70c20de, as pre-registered in analysis/PREREGISTRATION-corpus-scale-test.md.
Retrieval only: these are search scores, not answer accuracy. All rows: results/corpus-scale-test.md.
The two 169-paper checks gave the published values exactly.

## The pre-registered comparisons
| B - A, 1,468 papers unless noted | Decides | A | B | Diff [95 % CI] | Won/lost | One paper left out | Verdict | Expected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **C1, primary:** contexts vs none | value@ctx | 64.0 | 82.9 | **+18.9** [+2.5, +37.8] | 38/5 | +8.1 to +24.3 | **clear** | +10 to +18, open |
| C2: contexts row, 169 papers to 1,468 | value@ctx | 93.1 | 82.9 | -10.3 [-21.2, -2.7] | 0/18 | -13.2 to -5.5 | clear | -1 to -5, not clear |
| C3: paper-first vs the same amount of text | hit@ctx | 64.2 | 85.2 | +21.0 [+10.5, +40.7] | 19/2 | +15.8 to +24.1 | clear | no clear difference |
| C4: bge-large vs bge-small | value@ctx | 64.0 | 80.0 | +16.0 [+6.8, +27.5] | 30/2 | +13.1 to +20.6 | clear | 0 to +6, not clear |

value@ctx covers 175 questions of 13 papers, hit@ctx 81 questions of 9 papers. C2 to C4 are secondary, with no
correction for several comparisons.

- **C1.** Contexts still help with about 9 times more papers. 22 of the 38 wins are from one paper (e21020114). They
  are better on 5 papers, tied on 7 and worse on 1. On hit@ctx the gain is as large (+19.8), but the interval
  includes 0 ([-3.1, +37.0]).
- **C2.** Contexts do not protect the search from a larger corpus. I expected a loss of 1 to 5 points.
- **C3.** On value@ctx the same comparison is not clear (+9.7 [-11.4, +24.1]). See the post hoc part: the gain is gone
  once the chunks have contexts.
- **C4.** The larger embedder is better here and needs no API call. This does not show that the
  corpus size is the reason: at 169 papers it is already ahead on this test split (77.7 to 88.6, +10.9 [-2.1, +26.9],
  not clear, post hoc). On dev it was not clear either (+5.4).

All four differences fell outside the range I expected, C1 only just, and C2 to C4 also had the other verdict. Dev (6
papers) was a poor guide to the size of the differences on the test split.

## Post hoc: looked at after the result, not evidence of the same kind
From the saved lists of the same run.

| 1,468 papers unless noted | value@ctx | hit@ctx | Tokens |
| --- | --- | --- | --- |
| hybrid, 169 papers to 1,468 | 77.7 to 64.0 | 75.3 to 53.1 | 2,053 |
| hybrid-large+ctx, top 10 | 85.1 | 90.1 | 2,247 |
| hybrid+ctx, top 10 | 82.9 | 72.8 | 2,248 |
| **hybrid+ctx, about 20 chunks (C20+ctx)** | **92.6** | **91.4** | 4,580 |
| paper-first with contexts (P2-top20+ctx) | 90.3 | 87.7 | 4,452 |

- **Passing about 20 chunks instead of 10 finds far more, for twice the text.** hit@ctx +18.5 [+2.2, +40.5], 15 won and
  0 lost; value@ctx +9.7 [+2.4, +18.5], 17 won and 0 lost. The longer list starts with the same 10 chunks, so it cannot
  lose on these metrics, and only the size of the gain says something. With about 20 chunks at 1,468 papers the scores
  are as high as with 10 chunks at 169 papers (93.1 and 92.6), but that compares unequal amounts of text.
- **The right paper is nearly always found.** In 29 of the 30 misses of hybrid+ctx, the top 10 holds chunks of the
  gold paper, but not the one with the value.
- **Paper-first adds nothing on top of contexts** (value@ctx -2.3, hit@ctx -3.7, neither clear).
- **bge-large and contexts together** are not clearly better than either alone on value@ctx.

## Limits
- Search only. Whether the answers get better or worse has not been measured on the larger corpus.
- The larger corpus leaves out papers that name a gold alloy 5 times or more, so it is easier than a real collection.
- It has not been checked for second valid answers, which an answer run would need.
- 13 test papers. The test split has now been used for several rounds of comparisons.
- The 5,121 published contexts are from an earlier run of the same model and prompt. The new ones are about 5 % longer
  (median 346 characters against 329).
- 9 of the 1,477 papers were left out because their prompts cost 5 times more.
- The contexts cost $18.49 for 42,379 chunks, worked out from the token counts and the list price, not read from a bill.
