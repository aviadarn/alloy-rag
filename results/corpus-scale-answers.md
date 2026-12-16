# Answers on the larger corpus, test split

| row | value@ctx | hit@ctx | accuracy | wrong_state_rate | other_paper_rate | wrong_other_paper_rate | citation_ok_rate | false_abstain_rate | abstention_accuracy | errors | cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| published | 93.1 | 92.6 | 91.4 | 0.6 | 0.0 | 0.0 | 100.0 | 8.0 | 100.0 | 0 | $6.79 |
| ctx-10 | 82.9 | 72.8 | 82.3 | 0.6 | 0.7 | 0.7 | 100.0 | 16.0 | 100.0 | 0 | $6.50 |
| ctx-20 | 92.6 | 91.4 | 90.9 | 0.6 | 0.6 | 0.6 | 100.0 | 8.0 | 100.0 | 0 | $12.41 |

## All 175 answerable questions

| comparison (B - A) | A | B | diff [95 % CI] | won/lost | one paper left out | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| A1 20 chunks against 10, 1,468 papers | 82.3 | 90.9 | +8.6 [+1.1, +17.4] | 17/2 | +4.1 to +11.0 | clear |
| A2 10 chunks, 169 papers to 1,468 | 91.4 | 82.3 | -9.1 [-19.8, -1.7] | 2/18 | -11.8 to -4.1 | clear |
| A3 published row to 20 chunks at 1,468 papers | 91.4 | 90.9 | -0.6 [-4.1, +2.1] | 2/3 | -2.2 to +0.0 | not clear |

## Without the 12 with a rival value

| comparison (B - A) | A | B | diff [95 % CI] | won/lost | one paper left out | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| A1 20 chunks against 10, 1,468 papers | 82.2 | 90.8 | +8.6 [+0.0, +17.6] | 16/2 | +3.8 to +10.9 | not clear |
| A2 10 chunks, 169 papers to 1,468 | 90.8 | 82.2 | -8.6 [-19.6, +0.0] | 2/16 | -10.9 to -3.0 | not clear |
| A3 published row to 20 chunks at 1,468 papers | 90.8 | 90.8 | +0.0 [-3.2, +2.7] | 2/2 | -1.6 to +0.8 | not clear |

Plan: analysis/PREREGISTRATION-corpus-scale-answers.md. What it means: analysis/RESULTS-corpus-scale-answers.md.
