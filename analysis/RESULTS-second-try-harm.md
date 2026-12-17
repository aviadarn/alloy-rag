# Result: no harm found from the second try together with the alloy-name switch

Run once on 2026-12-17 at commit df86dc3, after PLAN-second-try-harm.md was committed. 73 questions that were "not found" with 10 chunks, asked again with 20. claude-opus-5-5, effort low. $4.35 by the
prices in `answer.py`, of the $6 allowed.
Command: `uv run python -m alloy_rag.second_try_harm run --prereg analysis/PLAN-second-try-harm.md`. The papers, questions and first answers are local only, so the run cannot be repeated from the repository
alone.

**All three rules hold. The second try made up no value for the 44 questions without an answer, and gave no wrong value on other papers.**

| No harm | Result | Limit | |
| --- | --- | --- | --- |
| Made-up values, 44 questions without an answer | 0 | at most 2 | holds |
| Wrong values, all 73 questions | 0 | at most 3 | holds |
| Right values on other papers | 5 of 5 | at least 80 % | holds |

| Part | Asked again | Right passage passed | Values | Right | Not found |
| --- | --- | --- | --- | --- | --- |
| no answer | 44 | - | 0 | - | 44 |
| other papers | 29 | 8 | 5 | 5 | 24 |
| - PMC11205192 | 17 | 5 | 5 | 5 | 12 |
| - PMC12156277 | 9 | 3 | 0 | 0 | 9 |
| - PMC12525219 | 3 | 0 | 0 | 0 | 3 |

By the table of the plan: **both options together can be suggested for papers with a family name, with the limits below.** Both stay off by default.

- No call failed or was refused. A recount from the raw answers, without the scorer, gives the same numbers.
- **Fewer values than expected:** 5, and the plan expected 6 to 12. For 3 questions on PMC12156277 the right table was passed and the model still said "not found". The table names its alloys by codes such
  as "AC-R3". Another table of the paper explains the codes, and it was not among the 20 chunks of any of the three questions. So the passed text does not say which row is the asked alloy, and "not found"
  fits it. This costs an answer and is not harm. (hit@ctx counts these as found.)
- On the 43 questions of other papers that were asked in the answer test, the second try raises the right answers with the switch from 14 to 19. This had no rule.

## Limits
- **It rules out a common fault, not a rare one.** A second try that makes up a value in 5 % of such questions would pass the rule on made-up values in 62 % of the tries. With 0 of 44, rates up to about 7 %
  remain possible (95 %), and a little more because questions of one paper are alike.
- The trap was set before: for 40 of the 44 questions the first 10 chunks already held a passage with the asked property for another amount of x.
- The other papers are 3, and all 5 values are from one of them.
- There is no row without the switch. So this says nothing about `--retry-k` without `--family-names` on such questions.
- It does not show that the second try helps. The step from 90.9 to 93.4 % on the family questions had no rule.
- No person checked the values.
