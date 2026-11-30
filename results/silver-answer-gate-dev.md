# Silver answer gate: 6 dev gold papers (tuning, not the gate)

**dev (tuning, never decides): accuracy 0.90 (37/41), 0 pending**

A question is kept when its text, blind and judge checks all pass. Each kept question is compared with the
expert rows of its paper: the same alloy, property and test temperature (19.5-27.5 °C counts as room
temperature), and the same process state and statistic when the experts give siblings. Unclear cases (siblings
with several values and none of the same state) count as disagree. The bar of the test gate: accuracy at least
0.95 with at least 60 comparable questions, nothing pending, every paper extracted.

| Count | Questions |
| --- | --- |
| Questions of eligible papers | 131 |
| Removed by the blind check | 8 |
| Removed by the judge check | 60 |
| Removed by the text check | 9 |
| Pending | 0 |
| Kept | 54 |
| Kept, agree | 37 |
| Kept, disagree | 2 |
| Kept, not comparable | 13 |
| Kept, unclear | 2 |

| Reading | Accuracy | 95 % Wilson interval |
| --- | --- | --- |
| Unclear counted as disagree (decides) | 0.90 (37/41) | [0.77, 0.96] |
| Unclear left out (does not decide) | 0.95 (37/39) | - |
| Papers that pass promote's paper rule (1) | 0.85 (11/13) | [0.58, 0.96] |

Papers missing (no finished extraction): none.
Papers not eligible (fewer than 5 answerable questions): none.

## Disagreements and unclear cases

- g0011 (doi_10_1038__ncomms10602, value): disagree
- g0078 (doi_10_3390__e21020122, value): unclear
- g0083 (doi_10_3390__e21020122, value): unclear
- g0100 (doi_10_3390__e21020169, value): disagree
