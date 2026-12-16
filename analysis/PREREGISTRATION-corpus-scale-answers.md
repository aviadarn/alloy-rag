# Pre-registration: answers on the larger corpus, on the test split (one run of two rows)

Written 2026-12-16, after the search-only test run (analysis/RESULTS-corpus-scale.md) and before any answer on the
larger corpus, on dev or test, apart from a 3-question dev smoke run that checks the code.

## 1. The question
In the larger corpus (1,468 papers) the search with contexts finds the value less often than in the published one (169
papers): value@ctx 82.9 against 93.1. With about 20 chunks instead of 10 it was 92.6 (C20 with contexts: 14 to 28 chunks, cut to
the length of another row). The fixed top 20 used here has not been scored before. Does the answer model turn this
into right answers, or do more chunks and more papers also bring more wrong ones?

## 2. The rows
Both use hybrid search with bge-small, section chunks, contexts, and the published answer step (claude-opus-5-5, effort
low, the same prompt). src/alloy_rag/answer.py has not changed since the published run.
- **ctx-10**: the top 10 chunks, 1,468 papers.
- **ctx-20**: the top 20 chunks, 1,468 papers. A fixed 20, not the control list C20 of the search run.
- **published**: test-hybrid-ctx, the top 10 chunks, 169 papers, run on 2026-11-24. It is not run again.

## 3. The comparisons (B minus A, accuracy over the 175 answerable headline questions)
| | A | B |
| --- | --- | --- |
| **A1, primary** | ctx-10 | ctx-20 |
| A2 | published | ctx-10 |
| A3 | published | ctx-20 |

A3 compares unequal amounts of text (20 chunks against 10), so it says whether the larger corpus can be paid for with
more text, not what the corpus size does.

**The rule.** A difference is clear when all three hold:
1. the 95 % interval of the paired paper-level bootstrap (B = 2000, seed 0) excludes 0;
2. the difference keeps its sign whichever single paper is left out;
3. it is larger than the gap of the two identical published runs (0.6 points).

A2 and A3 are secondary, with no correction for several comparisons. Everything else is descriptive: the unanswerable
questions (15), wrong_state_rate, other_paper_rate, wrong_other_paper_rate, citation_ok_rate, false_abstain_rate, cost, and value@ctx
and hit@ctx over all the chunks of a row. The last two say whether a change in accuracy comes from the search.

## 4. Questions with a rival value
A free check looked for other papers of the larger corpus that give a value for the alloy and the property of a test
question. For 12 of the 175 answerable questions another paper gives a different number, and does not say that it is
for another state: q0004, q0006, q0045, q0060, q0148, q0158, q0165, q0174, q0200, q0213, q0304 and q0317. For 5 of them
such a paper was already in the published corpus. No unanswerable question became answerable.

For 5 more questions (q0015, q0038, q0047, q0131, q0273) another paper gives a different number for a state that is
described less exactly than in the question. They stay in both comparisons.

The check looked for different values only. Some new papers quote the gold values themselves. The scorer compares the
value alone, so a right value cited from such a paper counts as right, as in the published rows. other_paper_rate shows
how often an answer cites only other papers.

The headline keeps all 190 questions (175 answerable), so it can be compared with the published rows. The same comparisons without the
12 are reported next to it. If the two disagree on a verdict, both are reported and neither is preferred.
The check was made by one reader from excerpts, with a search by alloy name and property. It can miss a value that is
only in a figure or that stands under a sample name.

## 5. What we expect, written down first
- A1: 20 chunks win by 5 to 11 points, clearly.
- A2: ctx-10 loses 7 to 13 points against the published row, clearly.
- A3: between -4 and +1, not clear.
- At most 1 of the 15 unanswerable questions gets a made-up answer in each row.
- At most 2 of the 12 questions with a rival value are answered with the rival value in each row.

"No clear difference" is a valid result and will be reported as it is.

## 6. Rules and disclosures
- One run of each row, no change of settings after the numbers are seen.
- A hard stop at $25 for the smoke run and both rows together. A row that the stop cuts short is reported as incomplete
  and not compared.
- A crash may be resumed with the same settings and code. Finished questions are not asked again.
- The search results of both corpora on these questions were seen before this was written, so A1 and A2 are not blind:
  the value is known to be in the passed text more often with about 20 chunks.
- The published row ran on 2026-11-24 with the embedding model on the CPU. The search on mps gave the same scores. The
  answer model has the same name, but a change behind that name since then cannot be ruled out.
- This is another use of the same 13 test papers.

The run:

    uv run python -m alloy_rag.corpus_scale_answers run --prereg analysis/PREREGISTRATION-corpus-scale-answers.md
