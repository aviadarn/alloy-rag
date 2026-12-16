# Paper-first search (exploratory, dev only)

"passes" is the rule as it was written. In the 1,477-paper corpus the gain of P2-top20 over its control is 0.0 points
without one paper (doi_10_3390__e16020870), so no paid run is proposed: see analysis/EXPLORATORY-paper-first.md.

Exploratory, dev only, no contexts (analysis/EXPLORATORY-paper-first.md).

## 169 papers

| row | hit@ctx | value@ctx | chunks | tokens | hit@ctx vs control [95 % CI] | won/lost | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H10 | 76.8 | 75.7 | 10.0 | 1834 | - | - | - |
| P1 | 94.9 | 93.7 | 24.1 | 3855 | +14.1 [-4.9, +57.1] | 17/3 | passes (2 papers) |
| P2 | 99.0 | 99.1 | 48.5 | 8023 | +4.0 [+0.0, +11.3] | 4/0 | fails (2 papers) |
| P2-top20 | 96.0 | 94.6 | 19.5 | 3348 | +15.2 [+0.0, +50.6] | 15/0 | passes (2 papers) |
| C1 | 80.8 | 80.2 | 21.6 | 3961 | - | - | - |
| C2 | 94.9 | 93.7 | 43.4 | 8129 | - | - | - |
| C20 | 80.8 | 80.2 | 18.8 | 3454 | - | - | - |

## 1477 papers

| row | hit@ctx | value@ctx | chunks | tokens | hit@ctx vs control [95 % CI] | won/lost | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H10 | 70.7 | 68.5 | 10.0 | 1834 | - | - | - |
| P1 | 85.9 | 87.4 | 24.0 | 3876 | +4.0 [-6.8, +22.6] | 8/4 | fails (3 papers) |
| P2 | 89.9 | 91.0 | 47.7 | 7890 | +3.0 [-7.4, +20.7] | 6/3 | fails (1 papers) |
| P2-top20 | 88.9 | 87.4 | 19.6 | 3331 | +10.1 [-2.0, +35.8] | 12/2 | passes (3 papers) |
| C1 | 81.8 | 80.2 | 21.0 | 4016 | - | - | - |
| C2 | 86.9 | 83.8 | 42.3 | 8022 | - | - | - |
| C20 | 78.8 | 78.4 | 18.6 | 3480 | - | - | - |

