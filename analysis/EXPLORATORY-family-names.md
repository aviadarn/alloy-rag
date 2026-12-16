# Exploratory plan: read alloy names that are written with an x (practice papers only)

Written 2026-12-16, before any row below was run. Exploratory, search only, no API call.

## Why
In the second-try test (analysis/RESULTS-retry-not-found.md) 37 questions stayed "not found". A free look at them showed:
- The passage with the value is among the 7 best chunks of its own paper for all 37.
- BM25 has it in its top 100 for 9 of the 37, against 138 of the 140 other answerable questions.

Many papers name a whole family of alloys once, such as V10Cr10Fe45CoxNi35−x, and use short labels in the table. The tokenizer
does not know such a name. It cuts this one into "v10cr10fe4", "5", "35" and "coxni", and turns CoxCrFeNiMnAl0.3 into
"coxcrfenimnal". So a question about V10Cr10Fe45Co30Ni5 shares no name with the paper. Of the 1,406 papers that were added
around the test papers, 438 write at least one name with an x.

## The switch
BM25 only. Dense search gets the same text as before.
- **Chunks:** a name with x, y or z as an amount ("Alx", "Ni35−x") gives one family token, in which the changing elements
  have no amount, and one token per element, as a full formula does.
- **Questions:** each full formula also gives the family tokens that it belongs to: each element in turn without its
  amount, and each pair of elements without theirs, the pair with and without its sum. Co30Ni5 fits CoxNi35−x, because
  30 + 5 = 35.
- Names with brackets, such as (CoCrFeNi)100−xMox, are not read. This is a known gap.

It is off by default, so no published number changes.

## The rows
Hybrid search with bge-small and contexts, the top 10 (primary) and the top 20, with and without the switch. Both rows pass the
same number of chunks.

## The questions: 27 practice papers
- 6 dev papers in the corpus of 1,468 papers: 99 questions with a located passage.
- The 21 papers of the second-try test in their corpus of 1,446 papers: 177 questions. They were a test set once, and are
  practice papers from now on.

Check first: without the switch the rows must give the saved numbers, which are hit@ctx 84.8 % on dev and 62.1 % on the 21
papers with 10 chunks, and 76.8 % on the 21 papers after the second try.

## The rule, fixed now
hit@ctx with 10 chunks decides, over all 276 questions. The switch **passes** when it wins more questions than it loses, and
still does so whichever single paper is left out. Nothing else can make it pass.

Reported next to it, without a vote: the same without the two papers that gave the idea (s41598-019-39570-y and
matdes.2022.110442), the paired paper-level bootstrap (B = 2000, seed 0), the top 20, value@ctx, and every question that gets worse.

## Expected, written down first
- It passes: 15 to 30 questions won, up to 8 lost.
- Without the two papers that gave the idea there is little or no gain, between -4 and +5 questions.
- The losses come from alloys of a common family. 53 papers write AlxCoCrFeNi, and all of them now match a question about
  Al0.3CoCrFeNi.

## What this cannot show
The idea comes from these papers, so a pass here is a reason to test it, not a result. A fair test needs new papers. It
also needs answers, because a better search can bring more wrong values.

## Changes to this plan, 2026-12-16, still before any row was run
A second read of the plan and one free check led to these. Where they differ from the text above, they count.

**The check: is the name in the passage at all?** If the table chunk did not carry the family name, the switch could only lift other
chunks of the paper. All 22 misses of the two papers that gave the idea have it in the body of the passage. The other 15 misses
have no family name in their passage (body, heading or context), so the switch cannot find those through the name. In the first
paper all 33 chunks carry the name, in the second all 27, so the other words of the question must pick the table among them.

**The form of the token.** Elements are sorted, an amount that is not written counts as 1, and 0.30 equals 0.3, so AlxCoCrFeNi and
CoCrFeNiAlx give the same token. The papers also write the amount as "(35−x)", with five different minus signs, and as a capital X
(231 papers). All of these are read. A name that runs into a bracketed group is skipped whole, never cut.

**The ends of a family.** V10Cr10Fe45Co35 (no Ni) and CrFeNiMnAl0.3 (no Co) belong to their families with x at its end, and 5 of the
22 misses ask about such alloys. So a name with one changing element also gives the token of the alloy without that element, and a name
with a sum gives both of its ends. A question gives the same kind of token for its own full formula.

**A second condition.** The first rule can pass on the two papers that gave the idea, which would say nothing new. The switch passes only
when both hold, with hit@ctx and 10 chunks:
1. Over all 276 questions it wins more than it loses, and still does so whichever single paper is left out.
2. On the questions outside those two papers it does not lose more than it wins.

**The check of the rows without the switch.** Their lists of chunks must equal the saved lists, question by question, not only the
percentages. (The 76.8 % above belongs to the two-step test, and none of these rows gives it.)

Every lost question is listed with its cause. The switch also removes the broken pieces of names, which changes the length and the word
weights of every chunk, so a loss can come from any question.

# What came out (2026-12-16, after the run)
Run at commit 7b8ca31 and repeated with the same result. The 293 plain lists of the answerable questions equal the saved ones. $0, no API call.
Command: `uv run python -m alloy_rag.family_names_dev`. The papers are local only, so the run cannot be repeated from the
repository alone.

**The switch passes, but nearly all of the gain is in the two papers that gave the idea.**

| hit@ctx | Questions | Without | With | Won/lost |
| --- | --- | --- | --- | --- |
| **All, 10 chunks (decides)** | 276 | 70.3 | **77.5** | 21/1 |
| The two papers that gave the idea, 10 chunks | 34 | 14.7 | 67.6 | 18/0 |
| All other papers, 10 chunks | 242 | 78.1 | 78.9 | 3/1 |
| All, 20 chunks | 276 | 82.2 | 89.1 | 20/1 |
| All other papers, 20 chunks | 242 | 88.8 | 88.8 | 1/1 |

- Condition 1 holds: 21 won and 1 lost, and +2.8 to +8.1 points with any one paper left out. Condition 2 holds: 3 won and 1 lost
  outside the two papers.
- It is not "clear" in the sense of the earlier tests. The interval is +7.2 [+0.0, +17.1] and touches 0, because the gain comes
  from 4 of the 27 papers.
- value@ctx moves the same way: 72.9 to 79.5 with 10 chunks (20 won, 1 lost), 83.3 to 89.6 with 20.
- The amount of text is the same (2,218 tokens against 2,234 with 10 chunks).
- Of the 37 questions that were still "not found", 21 now have the passage among the 20 chunks, against 2 before. The switch does not help the
  papers whose passage has no family name, as expected.

**Both losses are near the cut.** r0076 goes from rank 10 to 11 (10 chunks), r0012 from 20 to 22 (20 chunks). In r0012 a chunk
with the name AlxCoCrFeNi came in, which is the loss the plan expected: 146 chunks carry that family token. The r0076 passage did not
get worse in BM25 (rank 25 to 24), other chunks moved above it.

**Against what was expected:** 15 to 30 won and up to 8 lost (came out 21 and 1), and between -4 and +5 outside the two papers (+2).

## What it says and does not say
- The cause was found correctly, and the switch repairs it: in the two papers the share of questions with the passage goes from 5 to 23 of 34
  with 10 chunks.
- On the other 25 papers it does almost nothing, good or bad. So how much it helps in general depends on how many papers use a family name
  with short labels in the table. Here it was 2 of the 21 papers of the second-try test. That is too few to give a number.
- No answers were made. More found passages should give fewer "not found" answers, but this was not measured, and neither were wrong values.
- A fair test needs new papers, picked without looking at how they write their names.

The switch stays off by default. It can be used only from Python (BM25Retriever takes the two tokenizers), not yet from run_slice.

## Post hoc: could the switch act at all?
Counted after the result. A question is "matched" when one of its family tokens is on its passage.

| Questions | n | Found, 10 chunks | Won/lost | Found, 20 chunks | Won/lost |
| --- | --- | --- | --- | --- | --- |
| Matched, the two papers that gave the idea | 34 | 5 to 23 | 18/0 | 12 to 31 | 19/0 |
| Matched, four other papers | 33 | 25 to 27 | 2/0 | 30 to 31 | 1/0 |
| Not matched | 209 | 164 to 164 | 1/1 | 185 to 184 | 0/1 |

- Where the name matches, nothing was lost. Both wins elsewhere are in one paper that did not give the idea (e16020870, AlxNbTiMoV). That is
  the only independent hint, and it is small.
- The other matched papers had little room: 25 of their 33 questions were found already.
- Taking the broken pieces of names out of the index does no visible harm: one won and one lost in 209.

## More limits
- **A correction.** The plan says that the other 15 misses have no family name in their passage. It is 14. The paper of r0042 has one in its
  title, with a capital X, which the first survey did not look for. That question is still not found.
- Questions without an answer in the papers were not run, so the effect on made-up answers is unknown.
- Both papers that gave the idea have the family name in the title, and the title is part of every chunk. A paper that has the name only in
  its text may gain less. Of the 1,446 papers, 58 have a readable family name in the title, and 413 have one anywhere.
- So about 20 new papers picked at random would hold one or two of this kind, too few for a clear result. A useful test needs papers
  with such a title, and a second group of other papers to check for harm.
- The reader must not be tuned further on these 27 papers.
- retrieval.py is one of the files that a saved run checks before it resumes. An unfinished run from before this change would refuse to
  resume. All published runs are finished.
