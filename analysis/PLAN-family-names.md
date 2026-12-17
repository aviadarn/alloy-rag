# Plan: does reading alloy names with an x help on new papers?

Written 2026-12-16, before any search on these questions. Search only, no API call, one run. The switch, its reason and the practice
run are in EXPLORATORY-family-names.md. The switch itself is frozen: `family_names.py` is the file of PR #7, unchanged.

## The papers
All are open-access papers of our own collection, read for the first time for this test. No rank was looked at, and no search was run.

| Group | Papers | Questions | The switch can act on | Role |
| --- | --- | --- | --- | --- |
| family | 12 | 114 | 94 | decides whether the switch helps |
| plain | 12 | 147 | 2 | its 145 questions where the switch cannot act decide on harm |
| common | 4 | 50 | 0 | reported, no vote |

- **family:** every paper of the collection that has a family name in the title and a results table (15), less three without
  enough clean values. Two of the twelve have names that the reader cannot match. They stay in, because without them the gain would look larger.
- **plain:** papers without a family name that the reader finds in the title, read from the top of a random order (seed 0) until 12 had at least 5
  clean values. 62 papers were looked at, and each has a line with its reason in the local reading log.
- **common:** papers met on that way whose alloy is in 10 or more other papers: CoCrFeMnNi (145), AlCoCrFeNi (66) and WTaMoNbV (12).
  This is where the practice plan expected losses. In the plain group at most 20 foreign chunks carry a family token of a question, and for
  11 of its 12 papers at most 3. In three of the four common papers it is 184 to 451.

"Can act" means that a family token of the question is on its passage. It was counted without a search.

Every clean value of a paper is asked, at most 20 for a paper (picked at random, seed 0). Two alloys within 1 at.% count as the same.
The corpus is the one of 1,468 papers less 25 that study an alloy of the family or the plain group, so 1,443 papers and 46,789 chunks.
None of the 25 is a test paper.

## The rows
Hybrid search with bge-small and contexts, with and without the switch. hit@ctx with 10 chunks decides. Reported without a vote: 20 chunks,
value@ctx, and each group split by whether the switch can act.

## The rules, fixed now
1. **Gain**, over all 114 family questions: the paired paper-level interval (B = 2000, seed 0) excludes 0, the sign holds with any one
   paper left out, and the difference is larger than 0.6 points. This is the "clear" of the earlier tests.
2. **No harm**, over the 145 plain questions where the switch cannot act: the lower end of the same interval is above -5 points,
   **and** the switch loses at most 3 questions more than it wins. Wins on the 2 other questions cannot hide a loss.

How strict rule 2 is, from a simulation with 12 papers of these sizes and the interval condition alone: a true loss of 1 % passes in 83 to 88 % of the tries, 5 % in
15 to 22 %, 8 % in 1 to 4 %. So it rules out a large loss, not a small one.

| | No harm holds | No harm fails |
| --- | --- | --- |
| **Gain is clear** | The switch helps on papers with a family name, and no harm above the margin on the others | It helps there, and harm on the others is not ruled out |
| **Gain is not clear** | The test does not show that it helps | The test does not show that it helps, and harm is not ruled out |
| **Clearly worse** | It makes the search worse on papers with a family name | The same, and harm on the others is not ruled out |

If the common group loses more than 3 questions net, the first paragraph of the result says so, and the switch is not suggested for all questions.
Up to 20 questions of a paper share one table, so one passage that slips from rank 10 to 11 can cost many questions and fail rule 2 alone.
That errs on the careful side, so the rule stays. Losses are also reported per paper and per passage, so that a failure can be read
correctly (added 2026-12-16 after a second read, before the run).

Whatever comes out, the switch stays off by default until someone decides otherwise. The result is reported also when it fails.

## Expected, written down first
- family: 55 to 75 % without the switch, and 5 to 20 points more with it. Clear in about two of three cases.
- plain: 0 to 2 questions lost and 0 to 2 won. Rule 2 holds.
- common: 40 to 60 % without the switch, and between 3 lost and 1 won net.

## One run
The run refuses to start when the questions, the list of removed papers, the contexts, the switch or the corpus differ from the hashes
in `family_names_test.py`. It also refuses to run a second time. The same code was run on the 27 practice papers first: all 1,172 lists equal
those of the practice run.

Command: `uv run python -m alloy_rag.family_names_test`. The papers and the questions are local only.

## Limits, known now
- Claude read the values from the papers. No person checked them. A script found the value in its passage for all but 3 of the 311
  questions, and Claude checked those 3 by eye ("HV360" in one word). They matter for value@ctx only.
- The questions were written by the same Claude that built the switch, with its way of working known. The wording is one fixed template.
- The family papers were chosen because their titles have such a name. The gain is for papers of this kind, not for an average question.
- Three kinds of names were seen that the switch cannot read (subscript letters, "Ni1+x", amounts behind a bracket). They were left as they are.
- The line of "10 or more other papers" for the common group was set while the plain papers were read, before any search. The family group had no written line. Its
  most common alloy is in 5 other papers, and alloys in 24 or more were left out.
- No answers are made, so the effect on wrong answers stays unknown.
