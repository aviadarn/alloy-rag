# Retrieval v2 sweep (exploratory, dev only)

Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md). 6 dev papers: intervals are wide.

Device: mps. R0 and R1 are recomputed on this device; the paid rows ran on CPU.

BEST was picked from the dev sweep (runs/sweep-dev), so its dev numbers are tuned on dev, optimistic.

| row | settings | k | hit@1 | hit@5 | hit@10 | value@1 | value@5 | value@10 | MRR@10 | hit@ctx | value@ctx | chunks | tokens | Δhit@ctx vs R1 [95% CI] | won/lost | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | defaults | 10 | 10.1 | 54.5 | 90.9 | 17.1 | 56.8 | 91.0 | 0.315 | 90.9 | 91.0 | 10.0 | 2169 | - | - | 8 |
| S7 | sentences=1 | 10 | 9.1 | 40.4 | 63.6 | 15.3 | 43.2 | 67.6 | 0.254 | 63.6 | 67.6 | 10.0 | 2288 | -27.3 [-49.6, -1.8] | 1/28 | 22 |
| BEST | embedder=large,neighbours=1,query_expansion=1 | 10 | 17.2 | 79.8 | 96.0 | 21.6 | 79.3 | 94.6 | 0.415 | 98.0 | 96.4 | 15.0 | 3138 | +7.1 [-3.5, +15.9] | 8/1 | 7 |
| BEST-S7 | embedder=large,neighbours=1,query_expansion=1,sentences=1 | 10 | 12.1 | 59.6 | 89.9 | 16.2 | 65.8 | 91.0 | 0.338 | 98.0 | 97.3 | 15.1 | 3255 | +7.1 [+0.0, +15.9] | 7/0 | 27 |
| S7b | sentences=bm25 | 10 | 10.1 | 43.4 | 84.8 | 16.2 | 45.9 | 85.6 | 0.288 | 84.8 | 85.6 | 10.0 | 2194 | -6.1 [-10.1, +0.0] | 1/7 | 14 |
| BEST-S7b | embedder=large,neighbours=1,query_expansion=1,sentences=bm25 | 10 | 15.2 | 64.6 | 94.9 | 19.8 | 68.5 | 95.5 | 0.374 | 98.0 | 98.2 | 15.0 | 3196 | +7.1 [+0.0, +15.9] | 7/0 | 16 |

## hit@ctx questions won and lost

- S7 vs R1: hit@ctx -27.3 [-49.6, -1.8], hit@10 -27.3 [-49.6, -1.8], value@ctx -23.4 [-43.3, +1.3]
  - won: q0281
  - lost: q0001, q0019, q0055, q0059, q0063, q0076, q0077, q0087, q0103, q0106, q0108, q0115, q0116, q0123, q0138, q0147, q0176, q0186, q0202, q0203, q0217, q0218, q0220, q0302, q0310, q0311, q0312, q0314
- BEST vs R1: hit@ctx +7.1 [-3.5, +15.9], hit@10 +5.1 [-3.5, +11.3], value@ctx +5.4 [-1.1, +11.5]
  - won: q0036, q0083, q0104, q0112, q0120, q0134, q0153, q0179
  - lost: q0277
- BEST-S7 vs R1: hit@ctx +7.1 [+0.0, +15.9], hit@10 -1.0 [-3.6, +0.0], value@ctx +6.3 [+0.0, +13.8]
  - won: q0036, q0083, q0104, q0112, q0120, q0134, q0153
  - lost: -
- S7b vs R1: hit@ctx -6.1 [-10.1, +0.0], hit@10 -6.1 [-10.1, +0.0], value@ctx -5.4 [-10.0, +2.6]
  - won: q0281
  - lost: q0019, q0063, q0203, q0218, q0302, q0311, q0312
- BEST-S7b vs R1: hit@ctx +7.1 [+0.0, +15.9], hit@10 +4.0 [+0.0, +8.3], value@ctx +7.2 [+0.9, +14.3]
  - won: q0036, q0083, q0104, q0112, q0120, q0134, q0179
  - lost: -

## Notes

- 130 dev questions searched; 125 in the headline (figure-only left out). hit@k, MRR and hit@ctx cover the 99 with a located gold chunk; value@k and value@ctx the 111 answerable ones.
- MRR@10: 1 / rank of the first gold chunk in the top 10, else 0.
- chunks and tokens: means per headline question; tokens are the BM25 tokens of each chunk's full text.
- Intervals: paired paper-level bootstrap, B = 2000, seed 0, in percentage points.
- 6 dev papers: intervals are wide.
- Any best-of combination picked from this table is tuned on dev and optimistic.

## Values quoted in prose (the 19 located dev quote questions) and the verdict

| Row pair | Questions won / lost on hit@ctx | Quote questions with a gold chunk in the list | Gold chunk ranked higher / lower |
| --- | --- | --- | --- |
| S7 vs R1 | 1 / 28 (every loss a table question) | 18 -> 19 of 19 | - |
| S7b vs R1 | 1 / 7 (every loss a table question) | 18 -> 19 of 19 | 6 / 36 |
| BEST-S7 vs BEST | 1 / 1 | 17 -> 18 of 19 | - |
| BEST-S7b vs BEST | 1 / 1 | 17 -> 18 of 19 | 4 / 43 |

By the rule of analysis/EXPLORATORY-sentences.md, BEST-S7 and BEST-S7b are kept (1 won, 1 lost). They were not run
on test: the net gain is zero, and the entries push the gold chunk down for most questions (hit@5 79.8 % -> 59.6 %
and 64.6 %). The switch stays in the code, off by default.
