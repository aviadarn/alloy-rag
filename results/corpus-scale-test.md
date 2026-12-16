# The larger corpus on the test split (retrieval only)

Papers: 169 and 1468.

| row | value@ctx | hit@ctx | chunks | tokens |
| --- | --- | --- | --- | --- |
| hybrid@169 | 77.7 | 75.3 | 10.0 | 2101 |
| hybrid@big | 64.0 | 53.1 | 10.0 | 2053 |
| P2-top20@big | 81.7 | 85.2 | 20.0 | 3718 |
| C20@big | 72.0 | 64.2 | 19.0 | 3839 |
| hybrid-large@169 | 88.6 | 84.0 | 10.0 | 2010 |
| hybrid-large@big | 80.0 | 79.0 | 10.0 | 1988 |
| hybrid+ctx@169 | 93.1 | 92.6 | 10.0 | 2342 |
| hybrid+ctx@big | 82.9 | 72.8 | 10.0 | 2248 |
| P2-top20+ctx@big | 90.3 | 87.7 | 20.0 | 4452 |
| C20+ctx@big | 92.6 | 91.4 | 20.1 | 4580 |
| hybrid-large+ctx@169 | 93.7 | 92.6 | 10.0 | 2281 |
| hybrid-large+ctx@big | 85.1 | 90.1 | 10.0 | 2247 |

| comparison (B - A) | metric | diff [95 % CI] | won/lost | one paper left out | verdict |
| --- | --- | --- | --- | --- | --- |
| C1 contexts in the large corpus | value_ctx | +18.9 [+2.5, +37.8] | 38/5 | +8.1 to +24.3 | clear |
| C1 contexts in the large corpus | hit_ctx | +19.8 [-3.1, +37.0] | 21/5 | +9.3 to +30.4 | (secondary) |
| C2 contexts row, 169 papers to large | value_ctx | -10.3 [-21.2, -2.7] | 0/18 | -13.2 to -5.5 | clear |
| C2 contexts row, 169 papers to large | hit_ctx | -19.8 [-47.6, +0.0] | 0/16 | -29.6 to -10.7 | (secondary) |
| C3 paper-first against the same text | value_ctx | +9.7 [-11.4, +24.1] | 29/12 | +1.5 to +14.5 | (secondary) |
| C3 paper-first against the same text | hit_ctx | +21.0 [+10.5, +40.7] | 19/2 | +15.8 to +24.1 | clear |
| C4 larger embedder in the large corpus | value_ctx | +16.0 [+6.8, +27.5] | 30/2 | +13.1 to +20.6 | clear |
| C4 larger embedder in the large corpus | hit_ctx | +25.9 [+0.0, +43.4] | 21/0 | +21.1 to +31.3 | (secondary) |

Plan: analysis/PREREGISTRATION-corpus-scale-test.md. What it means: analysis/RESULTS-corpus-scale.md.
