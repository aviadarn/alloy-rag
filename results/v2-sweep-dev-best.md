# Retrieval v2 sweep (exploratory, dev only)

Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md). 6 dev papers: intervals are wide.

Device: mps. R0 and R1 are recomputed on this device; the paid rows ran on CPU.

BEST was picked from the dev sweep (runs/sweep-dev), so its dev numbers are tuned on dev, optimistic.

| row | settings | k | hit@1 | hit@5 | hit@10 | value@1 | value@5 | value@10 | MRR@10 | hit@ctx | value@ctx | chunks | tokens | Δhit@ctx vs R1 [95% CI] | won/lost | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | defaults | 10 | 10.1 | 54.5 | 90.9 | 17.1 | 56.8 | 91.0 | 0.315 | 90.9 | 91.0 | 10.0 | 2169 | - | - | 6 |
| BEST | embedder=large,neighbours=1,query_expansion=1 | 10 | 17.2 | 79.8 | 96.0 | 21.6 | 79.3 | 94.6 | 0.415 | 98.0 | 96.4 | 15.0 | 3138 | +7.1 [-3.5, +15.9] | 8/1 | 7 |

## hit@ctx questions won and lost

- BEST vs R1: hit@ctx +7.1 [-3.5, +15.9], hit@10 +5.1 [-3.5, +11.3], value@ctx +5.4 [-1.1, +11.5]
  - won: q0036, q0083, q0104, q0112, q0120, q0134, q0153, q0179
  - lost: q0277

## Notes

- 130 dev questions searched; 125 in the headline (figure-only left out). hit@k, MRR and hit@ctx cover the 99 with a located gold chunk; value@k and value@ctx the 111 answerable ones.
- MRR@10: 1 / rank of the first gold chunk in the top 10, else 0.
- chunks and tokens: means per headline question; tokens are the BM25 tokens of each chunk's full text.
- Intervals: paired paper-level bootstrap, B = 2000, seed 0, in percentage points.
- 6 dev papers: intervals are wide.
- Any best-of combination picked from this table is tuned on dev and optimistic.
