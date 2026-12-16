# Results: answers on the larger corpus, on the test split

Run once on 2026-12-16, at commit 2d1fdfa, as pre-registered in analysis/PREREGISTRATION-corpus-scale-answers.md.
Both rows are complete: 191 questions each, no error, $18.92 plus $0.20 for the dev smoke run (from the token counts
and the list price). All numbers: results/corpus-scale-answers.md.

| Row | Papers | Chunks | value@ctx | Accuracy | "Not found" on an answerable question | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| published | 169 | 10 | 93.1 | 91.4 | 8.0 | $6.79 |
| ctx-10 | 1,468 | 10 | 82.9 | 82.3 | 16.0 | $6.50 |
| ctx-20 | 1,468 | 20 | 92.6 | 90.9 | 8.0 | $12.41 |

## The pre-registered comparisons (accuracy, B minus A)
| | 175 questions: diff [95 % CI] | Won/lost | One paper left out | Verdict | Without the 12 with a rival value | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **A1, primary:** 20 chunks against 10 | +8.6 [+1.1, +17.4] | 17/2 | +4.1 to +11.0 | **clear** | +8.6 [+0.0, +17.6] | not clear |
| A2: 169 papers to 1,468, 10 chunks | -9.1 [-19.8, -1.7] | 2/18 | -11.8 to -4.1 | clear | -8.6 [-19.6, +0.0] | not clear |
| A3: published to 20 chunks at 1,468 | -0.6 [-4.1, +2.1] | 2/3 | -2.2 to +0.0 | not clear | +0.0 [-3.2, +2.7] | not clear |

- **A1 and A2 are clear on all questions and not clear without the 12.** The size is the same (8.6), and the interval
  then ends at 0. As planned, both are reported and neither is preferred. So the effect is likely but sits at the
  edge of what 13 papers can show.
- **A3: with twice the text, the larger corpus answers as well as the published one, within about 4 points.** That
  is not proof of no difference, and it compares unequal amounts of text.
- 10 of the 18 questions A2 loses, and 9 of the 17 that A1 wins, are from one paper (s41598-019-43329-w). Both keep
  their sign without it.

**The expectations.** All held: A1 +5 to +11 and clear, A2 -7 to -13 and clear, A3 -4 to +1 and not clear, no made-up
answer for the 15 unanswerable questions, and at most 2 rival values per row (2 and 1).

## Post hoc: looked at after the result
- **The answer step follows the search.** No row gave a right answer when the value was not in the passed text. When it
  was there, ctx-20 missed only 3 questions. Most failures are "not found" (28 of 31 and 14 of 16), not wrong values.
- **The larger corpus did bring wrong values, few of them.** Two density questions (q0060, q0174) got 1.57 and 1.44
  g/cm3 instead of 1.70 and 1.57. A new paper (PMC13118027) gives these numbers as the density. The gold paper lists
  them too, as the *theoretical* density, next to the experimental one that the question is about. So the gold values
  are right, and the new paper passes on the wrong column. These are 2 of the 12 questions with a rival value. The
  other 10 were answered right in every row.
- **Asking again only after "not found" gives the same accuracy for less.** Taken from the saved answers: use ctx-10,
  and only when it says "not found" use the answer of ctx-20. That gives 90.9, abstains on 15 of 15 unanswerable
  questions, asks 44 of 191 questions twice, and costs $9.47 instead of $12.41. It was put together after the results
  were seen, so it is an idea for a new plan and not a result.

## Limits
- 13 test papers, used in several rounds before. The search results on these questions were known when the plan was
  written.
- The published row is from 2026-11-24. A change behind the same model name cannot be ruled out (A2 and A3).
- The corpus was cleaned with a rule that knows the gold alloys, so it is easier than a real collection of this size.
- The check for rival values was made by one reader and can miss some.
