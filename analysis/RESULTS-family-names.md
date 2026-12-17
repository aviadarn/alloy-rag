# Result: reading alloy names with an x helps on new papers that use them

Run once on 2026-12-16 at commit af5311d, after PLAN-family-names.md was committed. Search only, $0, no API call.
Command: `uv run python -m alloy_rag.family_names_test`. The papers and questions are local only, so the run cannot be repeated from the repository alone.

**Both rules hold. With 10 chunks the right passage is found for 96.5 % of the questions instead of 71.1 %, on 12 new papers with a family name in the
title. On the other papers nothing got worse with 10 chunks.** The gain comes from 4 of the 12 papers, so its size is uncertain.

| hit@ctx | Papers | Questions | Without | With | Difference [95 % interval] | Won/lost |
| --- | --- | --- | --- | --- | --- | --- |
| **family, 10 chunks (decides on the gain)** | 12 | 114 | 71.1 | **96.5** | +25.4 [+3.8, +50.9] | 29/0 |
| **plain, the switch cannot act, 10 chunks (decides on harm)** | 12 | 145 | 80.0 | **80.0** | 0.0 [0.0, 0.0] | 0/0 |
| common, 10 chunks | 4 | 50 | 60.0 | 60.0 | 0.0 [0.0, 0.0] | 0/0 |
| family, 20 chunks | 12 | 114 | 86.8 | 97.4 | +10.5 [+1.4, +21.7] | 12/0 |
| plain, the switch cannot act, 20 chunks | 12 | 145 | 87.6 | 85.5 | -2.1 [-5.9, 0.0] | 0/3 |
| common, 20 chunks | 4 | 50 | 60.0 | 60.0 | 0.0 [0.0, 0.0] | 0/0 |

| value@ctx (no vote) | Questions | Without | With | Difference | Won/lost |
| --- | --- | --- | --- | --- | --- |
| family, 10 chunks | 114 | 81.6 | 95.6 | +14.0 [0.0, +33.0] | 16/0 |
| plain, the switch cannot act, 10 chunks | 145 | 80.7 | 80.7 | 0.0 [0.0, 0.0] | 0/0 |
| common, 10 chunks | 50 | 68.0 | 68.0 | 0.0 [0.0, 0.0] | 0/0 |
| family, 20 chunks | 114 | 89.5 | 95.6 | +6.1 [0.0, +15.2] | 7/0 |
| plain, the switch cannot act, 20 chunks | 145 | 89.7 | 87.6 | -2.1 [-5.9, 0.0] | 0/3 |
| common, 20 chunks | 50 | 72.0 | 70.0 | -2.0 [-4.5, 0.0] | 0/1 |

- Rule 1 holds: the interval excludes 0, and the gain is +18.3 to +30.9 points with any one paper left out.
- Rule 2 holds: no question was lost with 10 chunks. The common group gives no warning.
- **value@ctx moves less, and its interval touches 0.** It asks whether the right number is anywhere in the passed text, which is nearer to
  what an answer needs.
- **With 20 chunks the same harm check would have failed**, because its interval reaches below -5. The plan fixed 10 chunks for the rule.

## Against what was expected
The gain is larger than expected (5 to 20 points expected, 25.4 came out). The other two groups are within what was expected.

## Where it comes from (looked at after the result)
- **Four papers improved, eight stayed the same, none got worse.** Seven of the eight had every passage already. The eighth is one of the two papers whose
  names the reader cannot match.
- The 29 wins are 4 different passages, because the questions of a paper often share one table. So this is 4 independent wins, not 29. In the four papers
  the median rank of the passage goes from 11-20 to 1-3.
- Of the 94 questions where the switch can act, all 94 have the passage with it, against 65 without.
- For 13 of the 29 wins the right number was already somewhere else in the passed text.
- The 3 losses with 20 chunks are all in one paper (PMC11205192, 30 alloys in three tables). The passage was at rank 19 or 20 and went to 22.
- The lists do change: all 114 in the family group, 56 of 147 in the plain group, 7 of 50 in the common group.

## What it does not show
- **Papers of this kind only.** These 12 were chosen for the family name in their title. Over all papers the gain is smaller, since few have one: 58 of the
  1,446 papers of the practice corpus have a readable family name in the title.
- **No answers were made.** More found passages should give fewer "not found" answers. That, and the number of wrong answers, was not measured.
- Claude read the values. A person checked 24 of the 114 on the family papers on 2026-12-17, after the test, and all match ([details](RESULTS-family-names-answers.md#check-of-the-values)). Those of the other papers were not checked. The questions were written by the Claude that built the switch.
- Harm: no loss was seen with 10 chunks, but a small true loss cannot be ruled out with 12 papers. In the common group three papers have all passages
  and one (20 questions) has none with or without the switch, so it had little room to show a loss near the cut.
- The rest of the limits are in the plan.

The switch is still off by default.
