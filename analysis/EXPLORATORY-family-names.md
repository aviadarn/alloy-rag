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
