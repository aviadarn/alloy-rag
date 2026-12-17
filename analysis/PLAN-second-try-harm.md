# Plan: does the second try do harm together with the alloy-name switch?

**Written 2026-12-17, frozen by the commit that adds this file.** None of the 73 questions below was asked of the answer model with 20 chunks before it. Nothing changes after that commit.

`--family-names --retry-k 20` gave the best row of [the answer test](RESULTS-family-names-answers.md): 93.4 % right on 22 papers with a family name in the title. But there only the 241 family
questions got a second try. The questions without an answer and those of other papers did not, and the option would ask them again as well. With 20 chunks the model has more numbers to
choose from, so it could make up a value or take one of another alloy. This test asks exactly those questions.

## The questions
All questions of the answer test that got "not found" with the switch and 10 chunks, and no second try:

| Part | Questions | Papers |
| --- | --- | --- |
| no answer: an amount of x that was never made | 44 of 44 | 22 |
| other papers | 29 of the 43 that were asked | 3 (17, 9 and 3 questions) |

- The first answers are the saved ones. They are not asked again.
- The 20 chunks are those saved in the answer test, searched with the switch. Nothing is searched again.
- The answer step is the published one: claude-opus-5-5, effort low, the same prompt, one answer for each question.
- The questions without an answer come first, so a budget stop first cuts the other papers.

## The rules
No harm means all three. The caps are those of the answer test. There they counted the change against the row without the switch. Here every question was "not found" before, so the count is the change.

1. **Made-up values:** at most 2 values on the 44 questions without an answer.
2. **Wrong values:** at most 3 on all 73, made-up ones included.
3. **Right values:** at least 80 % of the values on the other papers are right. Without any value this part holds.

A refusal is neither a value nor "not found". A call that fails twice counts as a bad value in rules 1 and 2, because nobody knows what it would have said. If an answer is missing, nothing is judged.

| | What is written |
| --- | --- |
| **All three hold** | Harm was not found at this size. Both options together can be suggested for papers with a family name, with the limits below. Both stay off by default |
| **One fails** | Harm is not ruled out. Both options together are not suggested. This test cannot clear `--retry-k` alone, which is untested on such questions |

**How strict rule 1 is:** if the second try makes up a value in 2 % of such questions it passes in 94 % of the tries, at 5 % in 62 %, at 10 % in 17 %. So a pass rules out a common fault, not a rare
one. Questions of one paper are alike, so it is a little weaker than that.

## What is known before the run
- **The trap is set.** For 40 of the 44 questions a passage with the asked property of the same paper, for another amount of x, is among the 20 chunks. It was among the 10 chunks for 40 as well, and
  none got a value then. So the first 10 chunks already held the trap, and this test adds 10 more.
- On the other papers the right passage is among the 20 chunks for 8 of the 29, and the right number for 12.
- In the answer test the switch row had 22 second tries on family questions: 6 values, all right, and 16 times "not found".
- With fake answers the ordinary command `--family-names --retry-k 20` sends the same 73 prompts as this test.

**Expected, written down first:** 0 to 1 made-up values. 6 to 12 values on the other papers, at most 1 of them wrong.

## The cost
$4.34 from the real prompts: $2.68 for the questions without an answer and $1.66 for the others. **Hard stop: $6.** One run. A rehearsal with a fake model went through the budget stop and a restart.

## Limits, known now
- It asks whether the second try does harm, not whether it helps. The step from 90.9 to 93.4 % on the family questions had no rule, and it gets none here.
- There is no row without the switch, so a fault could come from the second try, from the switch or from both. Without the switch the passage of the trap is among the 20 chunks for 34 of the 44.
- The other papers are few: 3 papers, and 17 of the 29 questions are from one. They are the questions whose first 10 chunks changed with the switch. The other 154 never got an answer, so how many
  of them would be asked again is not known.
- The questions are those of the answer test, and their first answers were known. Nothing was tuned on them.
- No person checked the values.
