# Plan: does reading alloy names with an x also give better answers?

**Written 2026-12-17, frozen by the commit that adds this file.** No test question was asked of the answer model before it, and no search was run on the new ones. Nothing changes after
that commit.

The switch is `family_names.py` of PR #7, unchanged. RESULTS-family-names.md showed that the search finds more passages with it (71.1 to 96.5 % on 12 papers).
No answers were made there.

## What was known when this was written
The search results of the 12 family papers and of the 16 other papers are known, question by question. They already say a lot about the answers:

- In the two earlier runs on the larger corpora every answer was right when the passage was passed (169 of 169). When neither the passage nor the number was
  in the text, none was right (0 of 78). When only the number was there, 6 of 12 were right.
- Without the switch, 81 of the 114 questions have the passage, 14 only the number and 19 neither. With it: 110, 1 and 3.
- So on these 12 papers we expect 71 to 83 % right without the switch, and 96 to 97 % with it.

**On these 12 papers alone the verdict would hang on one paper.** If the model uses every number in the text, the gain is +14.0 [0.0, +33.0] and not clear, because it
comes from 3 papers. If it misses only one of four questions of a fourth paper (PMC12991253), the gain is clear. Both were computed with the test code (`compare_rows`,
B = 2000, seed 0). A paid run should not rest on that. **So this plan adds 10 papers.** The rules below are those of the earlier tests and were not changed to fit.

| Family papers | "Clear" expected in |
| --- | --- |
| 12 | 0 or 100 %, by one paper |
| 12 + 10 new | about 94 % |

The last row draws new papers from the 12 and lets the model use every number. It holds only if new papers behave like the old ones. With 3 gaining papers the interval
touches 0 for 22 papers as well. **So a clear gain needs a fourth paper that gains**, and 94 % is the chance that at least one of the 10 new papers does, if one in four does.

## The papers and questions
| Group | Papers | Questions | Role |
| --- | --- | --- | --- |
| family, known | 12 | 114 | decide on the gain, together with the new ones |
| family, new | 10 | 127 | decide on the gain, together with the known ones |
| no answer | the same 22 | 44 | decide on harm |
| others | those of the last test | those that get other chunks with the switch (37 of 197 in the last test) | decide on harm |

- **New papers.** On 2026-12-17 Europe PMC listed 82 open-access papers with a family name in the title, 27 of them not in our folder. One of the 27 is a practice paper under another
  name. 15 of the others speak of hardness, strength or a similar property in the abstract. All 15 were read. **10 have at least 5 clean values and are all taken.** The other five: one is a
  calculation, one mostly so, one is a nitride coating, one gives hardness only in a figure and one on the Rockwell scale. The reading log says what was left out of each paper.
- The switch can act on 123 of the 127 new questions, as on 94 of the 114 known ones. On 64 of the 127 the passage has the full name of the alloy, so the search may need no help there.
  Both were counted with the contexts and without a search.
- All 115 values from tables were compared with the table by a script, by row and column, with no difference. That checks the copying, not how the process or the test was read.
- Where a paper gives two numbers for the same thing, neither is asked, unless the test differs and the question says so (PMC11606962: the load of the hardness test).
- Clean values, at most 20 for a paper, the question template and the look-alike rule (1 at.%) are those of PLAN-family-names.md.
- **No-answer questions.** The switch lifts the right table for an amount that the table does not have. That is where a wrong value is most likely. Both questions of a paper ask
  for an alloy of its family with an amount that was never made, more than 1 at.% away from each alloy that the paper, the corpus or an earlier question names. (PMC7663523 writes wt.%; its amounts were
  used as written.) The model must say "not found".
  A script picks the amounts farthest from the made ones, and for 3 papers without two free amounts in between the next ones above. For 2 papers they were set by hand. The property is the one the paper is
  asked for most often, except for one paper (PMC7512535) that prints a formula for it.
- **Others.** A question is asked when the two searches pass different chunks. Where they pass the same ones (134 last time), or the same ones in another order (26), it is not asked.
- **Papers that share an alloy.** An alloy in 24 or more other papers is not asked (CoCrFeMnNi, 147), and neither is one of the practice papers (Fe50Mn30Co10Cr10). No alloy of the family groups is asked in two papers.
- **Corpus.** 1,468 papers less 28 that study an alloy of the family or the plain group (25 last time), plus the 10 new ones: 1,450 papers and 47,013 chunks. Two of the three further papers that leave are test
  papers of the first rounds, which are not asked here.
- No search is run on the new questions before the plan is frozen.

## The rows
Hybrid search with bge-small and contexts, 10 chunks, with and without the switch. The published answer step: claude-opus-5-5, effort low, the same prompt, each question once for each row.
The new papers and their contexts join the corpus, and their look-alikes leave it. So both searches run again on all questions, at no cost, at the start of the run, and the numbers of
the known papers can differ a little from those in RESULTS-family-names.md. If both give the
same chunks in the same order, the question is asked once and the answer counts for both.

Reported without a vote:
- the new papers alone, for the search and for the answers;
- the family questions with a second try with 20 chunks after "not found", in both rows. This is the best method so far, and the gain there should be smaller:
  the number is in the top 20 for 89.5 % without the switch and 95.6 % with it;
- value@ctx, hit@ctx and the cost.

## The rules
1. **Gain**, over all family questions: the paired paper-level interval (B = 2000, seed 0) on accuracy excludes 0, the sign holds with any one paper left out, and the difference is larger
   than 0.6 points.
2. **No harm**, all four:
   - at least 80 % of the values that only the switch brings are right (as in the second-try test). These are the questions that get a value with the switch and none without it, over all
     groups. A value for a no-answer question counts as wrong here. If there are no such values, this part holds;
   - on the no-answer questions the switch gives at most 2 made-up values more than the row without it;
   - over all questions asked, it gives at most 3 wrong values more, made-up ones included;
   - on the others it gives at most 3 right answers fewer, the cap of the search test. Without this, a right answer that becomes "not found" would count nowhere.

Only the first tries with 10 chunks count for both rules. A call that fails twice or is refused is not right, and it is neither a value nor "not found".

| | No harm holds | No harm fails |
| --- | --- | --- |
| **Gain is clear** | The answers get better on papers with a family name. Turning the switch on is suggested for 10 chunks | More right answers, but harm is not ruled out. It stays off |
| **Gain is not clear** | The search result stands, better answers are not shown. It stays off | It stays off |
| **Clearly worse** | It stays off | It stays off |

The suggestion is for 10 chunks only. With 20 chunks the last test lost 3 questions of one other paper (PMC11205192), and this plan does not test harm there.

How strict the made-up rule is, with 44 such questions: if the switch makes up a value in 5 % of them it passes in 62 % of the tries, at 10 % in 17 %, at 15 % in 3 %. This assumes none without
the switch. It rules out a common fault, not a rare one. Questions of one paper are alike, so it is a little weaker than that.

## Expected, written down first
- Family, known and new together: 70 to 88 % without the switch, 93 to 98 % with it, and a gain of 8 to 22 points.
- Made-up values: 0 to 2 in each row. Earlier runs had 0 of 35, but with easier questions.
- Others: at most 1 answer changes.

## The cost
From the real prompts of the saved lists. The tokens for each character come from saved answers, and the result is raised by the 3 % by which the retry run was dearer than this estimate.
Prices are those in `answer.py`.

| | 12 papers only | **12 + 10 papers (this plan)** |
| --- | --- | --- |
| Family questions, both rows | $7.86 | $16.61 |
| No-answer questions, both rows | $1.65 | $3.03 |
| Others, both rows | $2.46 | $2.46 |
| Second try | $1.63 | $3.46 |
| Contexts of the 284 new chunks | - | $0.10 |
| Smoke run on practice papers | $0.24 | $0.24 |
| **Total** | **about $14** | **about $26** |

The family questions are asked first, then no answer, then others, and the second tries last, so a stop first cuts the part without a vote.

One answer costs $0.033 with 10 chunks and $0.061 with 20. **Hard stop: $30 for everything.** If it cuts a row short, the row is reported as incomplete and not compared.

## Before the paid run
1. Done: the contexts of the 284 new chunks, in a new file ($0.10). The same model, prompt and settings as before, no empty one. The old context files did not change.
2. Done: the run code, `family_names_answers.py`. On saved answers it gives the published numbers (82.3 to 90.9 and 64.4 to 78.5 %). A rehearsal on practice questions with a fake model
   went through all steps, a stop by the budget and a restart included. The smoke run with the real model on 7 practice questions worked
   ($0.24). None of them needed a second try, so that step ran with the fake model only.
3. Not done: a check of 44 values against the papers by a person. The owner approved the run without it. The result must say that no person checked the values.
4. Commit the plan and the code. The hashes of questions, corpus, contexts and switch are in the code, and the run refuses any others. Then one run.

## Limits, known now
- The 12 known papers have a known search gain, so their part of the answer gain is half expected. The new papers alone are too few for a verdict of their own.
- Claude reads the values and writes the questions, and the same Claude built the switch. The 12 known papers could not be chosen by their answers, since none exist.
- The papers have a family name in the title. The gain is for such papers, not for an average question.
- One answer for each question and row, one answer model.
