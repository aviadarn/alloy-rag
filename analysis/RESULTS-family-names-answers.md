# Result: reading alloy names with an x gives more right answers on papers that use them

Run once on 2026-12-17 at commit b109e1a, after PLAN-family-names-answers.md was committed. 10 chunks, claude-opus-5-5, effort low. $26.35 with contexts and smoke run, by the prices in `answer.py`, of the $30 allowed.
Command: `uv run python -m alloy_rag.family_names_answers run --prereg analysis/PLAN-family-names-answers.md`. The papers and questions are local only, so the run cannot be repeated from the
repository alone.

**Both rules hold. On 22 papers with a family name in the title, 90.9 % of the questions get the right answer instead of 77.2 %. No answer in either row gave a wrong value.**
The gain comes from 7 of the 22 papers, so its size is uncertain: between 3 and 26 points. A person checked 44 of the 241 values that the answers are compared with, and all match ([below](#check-of-the-values)).

| Accuracy, 10 chunks | Papers | Questions | Without | With | Difference [95 % interval] | Won/lost |
| --- | --- | --- | --- | --- | --- | --- |
| **family (decides on the gain)** | 22 | 241 | 77.2 | **90.9** | +13.7 [+3.4, +25.7] | 35/2 |
| the 12 papers of the search test | 12 | 114 | 81.6 | 96.5 | +14.9 [0.0, +33.9] | 17/0 |
| the 10 new papers | 10 | 127 | 73.2 | 85.8 | +12.6 [0.0, +30.7] | 18/2 |
| others, only questions that get other chunks | 10 | 43 | 32.6 | 32.6 | 0.0 [0.0, 0.0] | 0/0 |
| family, second try with 20 chunks after "not found" (no vote) | 22 | 241 | 84.2 | 93.4 | +9.1 [+2.4, +16.5] | 23/1 |

| No harm | Result | Limit | |
| --- | --- | --- | --- |
| Values only the switch brings | 35 of 35 right | at least 80 % | holds |
| More made-up values, 44 questions without an answer | 0 (0 with, 0 without) | at most 2 | holds |
| More wrong values, all 328 questions | 0 (0 with, 0 without) | at most 3 | holds |
| Right answers lost on other papers | 0 | at most 3 | holds |

- Rule 1 holds: the interval excludes 0, and the gain is +10.1 to +15.8 points with any one paper left out.
- Neither half is clear alone: both intervals touch 0. The plan expected that for the 12 known papers, and it is why the 10 new ones were added.
- **The search gains on the new papers too**: the right passage is passed on for 82.7 % of their questions instead of 66.9 % (+15.7 [+2.0, +35.5], 20/0). Over all 22 papers it is 89.2 instead of 68.9 %.
- No call failed or was refused.

By the table of the plan: **the answers get better on papers with a family name, and turning the switch on is suggested for 10 chunks.** It is still off by default.

## Against what was expected
- Without the switch 77.2 % (70 to 88 expected), and a gain of 13.7 points (8 to 22 expected).
- With the switch 90.9 %, **less than the 93 to 98 % expected**. The new papers are harder: 85.8 %.
- Made-up values 0 (0 to 2 expected). Others: no answer changed (at most 1 expected).

## Where it comes from (looked at after the result)
- **Seven papers improved, 14 stayed the same, one got worse.** The 35 wins rest on 8 different passages, because the questions of a paper often share one table.
- All 35 were "not found" without the switch. It never replaced a wrong value, since there was none.
- The 2 losses are in PMC7512535. Without the switch the model read the number in a sentence, which dropped out of the 10 chunks. The table with it was in neither list.
- 22 family questions still have no right answer. All are "not found": 10 in PMC7512535, 5 in PMC7663523, 4 in PMC8160684 and 3 in PMC11944083. For 19 of them the passage is at rank 13 to 30.
- **The model gave a value for 226 of the 241 questions at least once, and each one equals ours.** A value that we copied wrongly would have shown up as a wrong
  answer, unless the model misread the paper in the same way. The other 15 were never answered.
- **The questions without an answer were a real trap.** With the switch the model saw a passage with that property for neighbouring alloys of the same paper in 40 of the 44, without it in 31. It said
  "not found" every time. None of the 733 saved answers gives a value together with "not found", which the scorer would have hidden.
- On the 12 known papers about half of the lists changed a little with the new corpus, but the passage is again found for 71.1 and 96.5 % of the questions, as in the search test.
- A second count with separate code gives the same 186 and 219 right answers, and an interval of +3.7 to +26.4 points with 20,000 draws.

## Check of the values
Done on 2026-12-17, after the test. Nothing was changed because of it.

- **By a person:** the owner of this repository compared 44 of the 241 values, two of each paper, with pictures of the tables and sentences in the publishers' PDFs. The pairs were picked at random before the test, and Claude
  cut out the pictures. **All 44 match.** With none wrong in 44, up to about 7 % of the values could still be wrong (95 %).
- **By Claude, with the same PDFs:** the 44 values and how each alloy was made and tested, and all 57 questions of 5 papers. All numbers match. For the other questions a script found the number in the PDF, on a page
  with the cited table if there is one. That does not check the row.
- **Wording that the papers do not support fully:**
  - PMC8871103 and PMC9919187 never give the temperature of their tensile tests. 9 questions say "at room temperature", which is an assumption.
  - PMC7512535 calls its strain value "plastic-strain limit". 3 questions say "compressive fracture strain".
- **A contradiction inside PMC12991253:** it prints 643.89 HV for the alloy without Nb twice, but two comparisons in its text need about 530 HV. One question uses the printed value.

## What it does not show
- **Papers of this kind only.** They were chosen for the family name in the title. Over all papers the gain is much smaller, since few have one.
- Claude read the values and wrote the questions, the same Claude built the switch, and a Claude model gave the answers. A person checked 44 of the 241 values after the test ([above](#check-of-the-values)).
- **Little room to see harm on the other papers.** Of their 43 questions 29 have no right answer in either row, so only 14 could be lost. None was.
- 0 made-up values in 44 questions rules out a common fault, not a rare one.
- **Harm with 20 chunks is not tested.** The search test lost 3 questions of one other paper there. The second try ran on family questions only. It was later tested on 29 questions of other papers and the 44 without an answer, with no harm found ([result](RESULTS-second-try-harm.md)).
- One answer for each question and list of chunks, one answer model.
