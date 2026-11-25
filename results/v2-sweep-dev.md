# Retrieval v2 sweep (exploratory, dev only)

Every row is exploratory and dev-only (analysis/EXPLORATORY-retrieval-v2.md). 6 dev papers: intervals are wide.

| row | settings | k | hit@1 | hit@5 | hit@10 | value@1 | value@5 | value@10 | MRR@10 | hit@ctx | value@ctx | chunks | tokens | Δhit@ctx vs R1 [95% CI] | won/lost | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | context_in=none | 10 | 14.1 | 58.6 | 76.8 | 15.3 | 59.5 | 75.7 | 0.299 | 76.8 | 75.7 | 10.0 | 1834 | -14.1 [-53.6, +4.2] | 2/16 | 49 |
| R1 | defaults | 10 | 10.1 | 54.5 | 90.9 | 17.1 | 56.8 | 91.0 | 0.315 | 90.9 | 91.0 | 10.0 | 2169 | - | - | 50 |
| S1a | embedder=base | 10 | 7.1 | 43.4 | 85.9 | 11.7 | 47.7 | 87.4 | 0.265 | 85.9 | 87.4 | 10.0 | 2139 | -5.1 [-16.0, +5.0] | 2/7 | 158 |
| S1b | embedder=large | 10 | 12.1 | 69.7 | 96.0 | 17.1 | 70.3 | 94.6 | 0.346 | 96.0 | 94.6 | 10.0 | 2163 | +5.1 [+0.0, +9.9] | 5/0 | 513 |
| S2 | context_in=bm25 | 10 | 16.2 | 70.7 | 88.9 | 18.0 | 68.5 | 85.6 | 0.356 | 88.9 | 85.6 | 10.0 | 2185 | -2.0 [-6.5, +0.0] | 0/2 | 4 |
| S3 | neighbours=1 | 10 | 10.1 | 54.5 | 90.9 | 17.1 | 56.8 | 91.0 | 0.315 | 97.0 | 94.6 | 15.6 | 3253 | +6.1 [+0.0, +13.3] | 6/0 | 4 |
| S3-ctrl | defaults | 20 | 10.1 | 54.5 | 90.9 | 17.1 | 56.8 | 91.0 | 0.315 | 94.9 | 95.5 | 20.0 | 4225 | +4.0 [+0.0, +8.3] | 4/0 | 4 |
| S4a | fusion=slots | 10 | 2.0 | 46.5 | 60.6 | 9.9 | 48.6 | 63.1 | 0.203 | 60.6 | 63.1 | 10.0 | 2201 | -30.3 [-63.9, -4.0] | 0/30 | 4 |
| S4b | fusion=rerank_union | 10 | 13.1 | 62.6 | 79.8 | 19.8 | 67.6 | 82.9 | 0.333 | 79.8 | 82.9 | 10.0 | 2242 | -11.1 [-26.3, +5.3] | 3/14 | 211 |
| S4c | fusion=rerank_rrf | 10 | 14.1 | 62.6 | 81.8 | 20.7 | 67.6 | 83.8 | 0.343 | 81.8 | 83.8 | 10.0 | 2222 | -9.1 [-21.2, +6.8] | 3/12 | 129 |
| S5 | table_rows=1 | 10 | 13.1 | 65.7 | 91.9 | 19.8 | 64.9 | 91.0 | 0.356 | 91.9 | 91.0 | 10.0 | 2140 | +1.0 [-3.8, +3.7] | 2/1 | 22 |
| S6 | query_expansion=1 | 10 | 11.1 | 61.6 | 92.9 | 18.0 | 63.1 | 92.8 | 0.335 | 92.9 | 92.8 | 10.0 | 2163 | +2.0 [+0.0, +4.1] | 2/0 | 4 |
| ALL-large | embedder=large,context_in=bm25,neighbours=1,fusion=rerank_union,table_rows=1,query_expansion=1 | 10 | 12.1 | 62.6 | 76.8 | 18.9 | 67.6 | 80.2 | 0.323 | 96.0 | 96.4 | 15.5 | 3321 | +5.1 [-3.5, +11.3] | 6/1 | 788 |
| ALL-base | embedder=base,context_in=bm25,neighbours=1,fusion=rerank_union,table_rows=1,query_expansion=1 | 10 | 12.1 | 62.6 | 76.8 | 18.9 | 67.6 | 80.2 | 0.323 | 96.0 | 96.4 | 15.6 | 3321 | +5.1 [-3.5, +11.3] | 6/1 | 387 |
| ALL-free | embedder=large,context_in=none,neighbours=1,fusion=rerank_union,table_rows=1,query_expansion=1 | 10 | 12.1 | 46.5 | 72.7 | 16.2 | 46.8 | 71.2 | 0.265 | 82.8 | 80.2 | 15.7 | 2805 | -8.1 [-23.1, +11.1] | 6/14 | 216 |

## hit@ctx questions won and lost

- R0 vs R1: hit@ctx -14.1 [-53.6, +4.2], hit@10 -14.1 [-53.6, +4.2], value@ctx -15.3 [-45.2, +0.8]
  - won: q0036, q0134
  - lost: q0009, q0012, q0079, q0115, q0117, q0152, q0164, q0168, q0178, q0195, q0196, q0201, q0228, q0264, q0274, q0285
- S1a vs R1: hit@ctx -5.1 [-16.0, +5.0], hit@10 -5.1 [-16.0, +5.0], value@ctx -3.6 [-12.9, +5.6]
  - won: q0153, q0179
  - lost: q0017, q0063, q0184, q0277, q0285, q0311, q0314
- S1b vs R1: hit@ctx +5.1 [+0.0, +9.9], hit@10 +5.1 [+0.0, +9.9], value@ctx +3.6 [+0.8, +6.5]
  - won: q0036, q0083, q0134, q0153, q0179
  - lost: -
- S2 vs R1: hit@ctx -2.0 [-6.5, +0.0], hit@10 -2.0 [-6.5, +0.0], value@ctx -5.4 [-13.2, -1.5]
  - won: -
  - lost: q0115, q0285
- S3 vs R1: hit@ctx +6.1 [+0.0, +13.3], hit@10 +0.0 [+0.0, +0.0], value@ctx +3.6 [+0.0, +7.9]
  - won: q0036, q0083, q0104, q0112, q0134, q0153
  - lost: -
- S3-ctrl vs R1: hit@ctx +4.0 [+0.0, +8.3], hit@10 +0.0 [+0.0, +0.0], value@ctx +4.5 [+0.9, +9.1]
  - won: q0083, q0153, q0179, q0281
  - lost: -
- S4a vs R1: hit@ctx -30.3 [-63.9, -4.0], hit@10 -30.3 [-63.9, -4.0], value@ctx -27.9 [-51.4, -7.3]
  - won: -
  - lost: q0001, q0019, q0055, q0059, q0076, q0077, q0087, q0093, q0098, q0103, q0106, q0107, q0108, q0115, q0138, q0147, q0176, q0186, q0202, q0203, q0217, q0218, q0220, q0250, q0277, q0285, q0288, q0302, q0310, q0312
- S4b vs R1: hit@ctx -11.1 [-26.3, +5.3], hit@10 -11.1 [-26.3, +5.3], value@ctx -8.1 [-19.4, +5.4]
  - won: q0083, q0153, q0179
  - lost: q0019, q0055, q0076, q0087, q0108, q0186, q0202, q0203, q0217, q0218, q0250, q0277, q0302, q0312
- S4c vs R1: hit@ctx -9.1 [-21.2, +6.8], hit@10 -9.1 [-21.2, +6.8], value@ctx -7.2 [-17.4, +6.8]
  - won: q0083, q0153, q0179
  - lost: q0019, q0055, q0063, q0076, q0087, q0108, q0186, q0202, q0203, q0217, q0218, q0302
- S5 vs R1: hit@ctx +1.0 [-3.8, +3.7], hit@10 +1.0 [-3.8, +3.7], value@ctx +0.0 [-3.8, +2.0]
  - won: q0153, q0281
  - lost: q0285
- S6 vs R1: hit@ctx +2.0 [+0.0, +4.1], hit@10 +2.0 [+0.0, +4.1], value@ctx +1.8 [+0.0, +3.7]
  - won: q0083, q0179
  - lost: -
- ALL-large vs R1: hit@ctx +5.1 [-3.5, +11.3], hit@10 -14.1 [-30.1, +4.7], value@ctx +5.4 [-0.9, +12.3]
  - won: q0083, q0104, q0112, q0120, q0153, q0179
  - lost: q0277
- ALL-base vs R1: hit@ctx +5.1 [-3.5, +11.3], hit@10 -14.1 [-30.1, +4.7], value@ctx +5.4 [-0.9, +12.3]
  - won: q0083, q0104, q0112, q0120, q0153, q0179
  - lost: q0277
- ALL-free vs R1: hit@ctx -8.1 [-23.1, +11.1], hit@10 -18.2 [-39.0, +6.2], value@ctx -10.8 [-22.4, +2.9]
  - won: q0036, q0083, q0104, q0120, q0134, q0153
  - lost: q0077, q0106, q0138, q0164, q0176, q0178, q0180, q0196, q0199, q0202, q0228, q0264, q0277, q0319
- ALL-free vs R0: hit@ctx +6.1 [-17.4, +40.9], hit@10 -4.0 [-33.7, +36.4], value@ctx +4.5 [-11.8, +26.3]
  - won: q0009, q0012, q0079, q0083, q0104, q0115, q0117, q0120, q0152, q0153, q0168, q0195, q0201, q0274, q0285
  - lost: q0077, q0106, q0138, q0176, q0180, q0199, q0202, q0277, q0319

## Notes

- 130 dev questions searched; 125 in the headline (figure-only left out). hit@k, MRR and hit@ctx cover the 99 with a located gold chunk; value@k and value@ctx the 111 answerable ones.
- MRR@10: 1 / rank of the first gold chunk in the top 10, else 0.
- chunks and tokens: means per question; tokens are the BM25 tokens of each chunk's full text.
- Intervals: paired paper-level bootstrap, B = 2000, seed 0, in percentage points.
- 6 dev papers: intervals are wide.
- Any best-of combination picked from this table is tuned on dev and optimistic.
