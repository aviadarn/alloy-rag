# Results: ask again with 20 chunks only after "not found", on new test papers

Run once on 2026-12-16 after the plan was committed (PREREGISTRATION-retry-not-found.md, commit 2e6e2ba). Nothing failed,
nothing was resumed, and the hard stop was not reached ($13.84 of $20 for everything).

## The result
**The rule holds up.** The gain is clear, and all 25 values that the second try brought are right.

| row | accuracy (177) | value@ctx | hit@ctx | not found | wrong values | made-up answers (20) | cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 chunks | 64.4 | 67.2 | 62.1 | 35.0 | 1 | 0 | $6.95 |
| 10, then 20 after "not found" | 78.5 | 80.8 | 76.8 | 20.9 | 1 | 0 | $12.46 |

| second try minus 10 chunks | n | difference [95 % CI] | won/lost | one paper left out | verdict |
| --- | --- | --- | --- | --- | --- |
| accuracy | 177 | +14.1 [+6.5, +21.5] | 25/0 | +11.8 to +15.0 | clear |
| accuracy without the 9 oxidation questions | 168 | +14.9 [+6.9, +23.0] | 25/0 | +12.5 to +15.8 | clear |
| wrong values (0.6 % in both rows) | 177 | 0.0 | 0/0 | | |
| wrong values without the oxidation questions (0.6 % in both rows) | 168 | 0.0 | 0/0 | | |

The first step answered all 9 oxidation questions right, so none of them was asked twice. 82 of the 197 questions were
asked twice: 62 answerable ones (25 now right, 37 still "not found") and all 20 unanswerable ones, which all stayed
"not found". The first 10 chunks of every second try were those of the first.

A loss was not possible by design (section 5 of the plan). The finding is that the second try brought no wrong value.

## What we expected
| expected | found |
| --- | --- |
| 10 chunks: 75 to 88 % | **64.4 %, lower** |
| gain of 4 to 12 points, clear | **14.1 points, larger**, clear |
| 25 to 60 questions asked twice | **82, more** |
| at most 2 made-up answers, at least 80 % of the new values right | 0, and 100 % (25 of 25) |
| $9 to $12 in all | **$13.84, more** |

This set of questions is harder for the search than the old one (82.3 % with 10 chunks there), so the gain is larger and
the second step is used more often. A part of that comes from how the questions were built: 43 of them name the alloy in
a form that the paper never writes (see below).

## The cost
The second try adds $5.51, which is 79 % more. On the old papers it added 46 %. Always passing 20 chunks would cost about
$12.7 to $13.2 for these questions. That is an estimate from the price of the second calls, not a run. **With this many questions asked twice the rule saves little or nothing against always 20**, and this
test does not say which of the two is more accurate.

## Exploratory, after the result
- Of the 37 questions still not found, the right paper was among the 20 chunks in 35, and the value was missing from the
  passed text in at least 31 of those 35 (in the other 4 the number is there, perhaps by chance). The search finds the
  paper and misses the passage, which is mostly a table.
- Four papers hold 31 of the 37: s41598-019-39570-y (12), matdes.2022.110442 (10), matdes.2025.114434 (5) and
  jallcom.2020.157126 (4).
- matdes.2022.110442 has 0 of 10 right. Its table never came among the 20 chunks. The PDF converter turned the Greek
  letters of that table into Latin ones (r0.2 for the yield strength), which may have hurt the search. Not tested.
- Three of these papers name their alloys in the table by a sample name or by an x. Where the paper does not write the
  alloy as the question does, accuracy is 30.2 % with 10 chunks and 51.2 % with the second try (43 questions). Otherwise
  it is 75.4 % and 87.3 % (134).
- Values in a sentence: 72.0 % to 90.7 % (75 questions). Values in a table: 58.8 % to 69.6 % (102).

## A mistake in the questions
The one wrong value (r0053, the same in both rows) is a fault of the question. The paper gives the yield stress of this
state as 790 MPa twice and as about 780 MPa in another section. The model answered 780. The check before the run missed
it. It stays counted as wrong, as the plan says, and does not touch the comparison.

## A mistake in the plan: where the labels come from
The plan says "the values come from people". That is not shown for all of them. Added after the run:

| Source | Papers | Questions | How its values were read | 10 chunks | second try |
| --- | --- | --- | --- | --- | --- |
| Zenodo 18021833 and MPEA | 12 | 98 | by hand | 72.4 | 88.8 |
| figshare 25912267 | 4 | 21 | by machine, then corrected by hand | 100.0 | 100.0 |
| Zenodo 23199438 and 24634871 | 5 | 58 | not stated | 37.9 | 53.4 |

Every value was read against its paper before the run, by Claude Code, not by a human expert. On the 12 hand-labelled papers
alone the gain is +16.3 points [+7.2, +28.2], clear by the same rule. On the other 9 it is +11.4 [+0.0, +21.1], not clear.

## Limits
21 papers, one run, one answer model. No row that always passes 20 chunks. The disclosures of the plan apply: mixed
PDF and XML text, papers added from further sources after the first count, and a few alloys that other papers also name.
