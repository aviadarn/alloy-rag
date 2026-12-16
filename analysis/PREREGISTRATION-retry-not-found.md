# Pre-registration: ask again with 20 chunks only after "not found", on new test papers (one run)

Written 2026-12-16, before any search or answer on the new questions. The code was checked on saved answers of the old
test papers, with made answers (every gold value scores as right, and twice the value does not) and with two dev smoke
runs of 7 questions.

## 1. The question
On the old test papers one rule did as well as always passing 20 chunks, for less: ask with 10 chunks, and ask again
with 20 only when the answer is "not found" (90.9 % for $9.47, against 90.9 % for $12.41 with 20 chunks and 82.3 % for $6.50
with 10). This was read off saved answers after the results were known. Does the gain over 10 chunks hold on papers that
played no part in finding it?

This run has no row that always passes 20 chunks, to keep the cost down. So it says nothing about the second try against
always 20.

## 2. The new test papers
21 papers with 177 answerable questions. The values come from people, from five open sources: Zenodo 18021833 (CC BY 4.0),
MPEA (Borg et al. 2020), Zenodo 23199438, figshare 25912267 and Zenodo 24634871. None of the papers is in the older
question sets.

- Each value was read against its paper: alloy, processing, test condition, and one right answer. Every value is written
  in the passage of the paper that the scorer treats as its source (102 in a table, 75 in a sentence).
- 31 values that the paper marks as approximate are scored with the 2 % tolerance, the others with 0.5 %.
- 43 answerable and 3 unanswerable questions, on 15 alloys of 5 papers, name the alloy by a formula that the paper does not write in this
  form, because the paper writes it with an x or as a sample name. This makes the search harder, in both rows.
- 20 unanswerable questions: one per paper, for 20 of the papers. 14 change a temperature or a treatment, 6 ask for
  a property. The paper's whole text was searched: the changed temperature
  or the property does not occur in it for this alloy.
- The wording was written by the model of the older sets, with the same checks, plus one: the words that keep one right
  answer (the test direction, dynamic or compressive, measured, the period of the oxidation) must be in the question.

**Nine questions, all from one paper, ask for an oxidation rate constant**, a kind of value that no earlier question
asked for. All comparisons are reported with and without them.

## 3. The corpus
The larger corpus of 1,468 papers, without 43 papers that study an alloy of the new questions (5 mentions or more, every
element within 1 at.%; 41 found by the collision check, 2 by a second one that reads more spellings). One of the 43 was a
copy of a new test paper, which is now in the corpus once. With the 21 new papers it has 1,446 papers and 47,072 chunks. The old test
papers stay in it as distractors.

| frozen file | sha256 |
| --- | --- |
| questions.jsonl | 704e9935b846dde5e56ed9697ea5ad91710816dda93db57351dc4a662370b13e |
| contexts-retry.jsonl | f41c2b9a8d6ac43142450f5e8cd7772ef874c1a73c2badea945fcb2a426701fb |
| all papers (names and text) | b19efbe969a38272103cc9f4d67648f3cf21e5e29c20ed3985595e30aff123c4 |

The run checks all three and does not start with anything else.

## 4. The rows
Both use hybrid search with bge-small, section chunks, contexts, and the published answer step (claude-opus-5-5, effort
low, the same prompt).
- **10 chunks**: every question, once.
- **second try**: the same answers, and a second call with the top 20 chunks for each question whose answer was "not found".
  The second answer replaces the first. The cost is that of both calls. A failed call is not "not found" and is not asked again.

## 5. The comparison
**Primary: accuracy over the 177 answerable questions, second try minus 10 chunks.** It is clear when all three hold:
1. the 95 % interval of the paired paper-level bootstrap (B = 2000, seed 0) excludes 0;
2. the difference keeps its sign whichever single paper is left out;
3. it is larger than 0.6 points, the gap of two identical published runs.

**This difference cannot be negative.** A second try only replaces "not found", which is never right for an answerable
question. So a clear gain alone does not show that the rule is good. What the rule can do is bring wrong values. Therefore
the rule **holds up** only when the gain is clear **and** at least 80 % of the values that the second try brings are right,
counting wrong values for answerable questions and made-up values for unanswerable ones against it. If the second try
brings no value at all, the gain is 0 and the rule does not hold up.

Descriptive: what became of every question asked twice, wrong values in each row, made-up answers to the 20 unanswerable
questions, value@ctx and hit@ctx, the cost of both rows, and the number of second tries whose first 10 chunks differ from the
first try (it should be 0).

## 6. What we expect, written down first
- 10 chunks: 75 to 88 % accuracy. Second try: 4 to 12 points more, clearly. At this size a gain like the old one is called
  clear in about 9 of 10 simulated tries, so "not clear" would not refute the idea.
- 25 to 60 of the 197 questions are asked twice.
- At most 2 unanswerable questions get a made-up answer, and at least 80 % of the values of the second try are right.

## 7. Rules and disclosures
- One run, no change of settings after the numbers are seen. A crash may be resumed with the same settings and code;
  finished questions are not asked again.
- A hard stop at $20 for contexts, wording, smoke run and both steps together ($1.38 is spent). We expect $9 to $12. If
  nearly every question is asked twice the stop can cut the second step short. Then it is reported as incomplete and not
  compared.
- Papers were added from further sources after the number from the first ones was known to be too small, and before any
  search or answer on them. 22 papers with 186 questions had passed. One paper (7 questions) was then dropped because the
  scorer cannot read its unit, and 2 values because the paper gives two numbers or never states the value.
- The papers come from publisher PDFs and from open XML, converted with two tools. The distractors are all from XML. We did
  not test whether a search can tell the new papers apart by their format. Both rows see the same text.
- Two new papers study Al0.3CoCrFeNi, in different states.
- Other papers of the corpus give values for some of the alloys in states that are described less exactly or differ from
  the question: r0014 to r0016, r0028, r0029, r0041 to r0046, r0056 to r0061 and r0139 to r0146. No other paper was found
  with a different value for the same state. One reader checked this from excerpts; a value that is only in a figure or
  under a sample name can be missed.
- Some papers of the corpus quote the right values of another paper, such as those of (FeCoNiCr)94Ti2Al4. The scorer compares
  the value alone, so a right value cited from such a paper counts as right, as in the earlier runs.
- Two new papers name the alloy of another new paper 5 times or more, against the rule for distractors, and stay because
  they are test papers: jallcom.2020.154707 names Al0.3CoCrFeNi and msea.2020.140551 names Al0.5Co1.5CrFeNi1.5.
- The answer model has the name it had in the earlier runs. A change behind that name cannot be ruled out.

The run:

    uv run python -m alloy_rag.retry_not_found run --prereg analysis/PREREGISTRATION-retry-not-found.md
    uv run python -m alloy_rag.retry_not_found report
