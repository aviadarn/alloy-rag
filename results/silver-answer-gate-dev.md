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

## Notes added with the write-up (2026-11-30)

- **Without the judge check** (text and blind checks only), 114 questions would be kept, and 69 of the 88 comparable
  ones agree with LitXBench (0.78), with 17 unclear and 2 disagreeing.
- **The judge's 60 rejections:** in 47 it said the value is not reported for exactly this alloy, process and
  condition; in 19 it saw a sibling value a reader could take instead; in 14 it said the wording changes the answer
  (a rejection can give more than one reason).
- **Calls and cost:** 236 Codex calls (122 blind, 114 judge, the 4 calls of a smoke test included), about 28,500
  input tokens each, 0 of them cached; about $60 at $8 per million input and $40 per million output tokens.
