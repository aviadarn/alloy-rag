# Pre-registration: retrieval v2 "best" on the test2 split (silver labels, one run per row)

Written 2026-11-26, before any answer run on test2.

The test2 split holds questions on new papers whose ground truth was written by Claude Opus 5.5 and checked blind by
GPT-6.2-Astra. It is not expert ground truth. Every test2 number is silver, and it is reported apart from the
LitXBench numbers. The pipeline is described in data/README.md ("Silver papers and the test2 split").

## The system
run_slice --retriever v2 --v2 "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1" --contexts <data-v2 contexts file> --chunking section --device mps
k = 10
split = test2
The answer step is the same as in the main rows: claude-opus-5-5, effort low. The data folder is data-v2, and its
contexts file is the one that `contextualize` wrote for the data-v2 corpus.

## How it was chosen
These are the same settings as in analysis/PREREGISTRATION-v2-test.md. They were chosen on the LitXBench dev split,
and nothing about them was tuned on test2. No retrieval number on test2 has been looked at.

## The comparison
test2-v2-best (B) minus test2-hybrid-ctx (A) on the same headline questions of test2. Paired paper-level bootstrap,
B = 2000, seed 0. Primary metric: accuracy. The headline questions are the questions that are not figure-only;
accuracy counts the answerable ones. The unanswerable ones are scored apart, as abstention accuracy.

A/A guard: the hybrid + contexts row is run twice on test2 (test2-hybrid-ctx and test2-hybrid-ctx-aa). Their gap in
accuracy is the noise floor.

The verdict rule is the one in analysis/PREREGISTRATION.md. A difference is "clear" only if its 95 % interval
excludes 0 and its size is larger than the A/A gap. Secondary and descriptive only: hit@10, value@10,
wrong_state_rate, abstention_accuracy, citation_ok_rate, cost, and tokens per question.

## The rows
Each row is one run on test2, with `--k 10`:
1. Closed book (`--retriever none`).
2. Hybrid + contexts (`--retriever hybrid --contexts <data-v2 contexts file>`), run twice for the A/A guard.
3. v2-best, the system above.
4. Whole paper (`--retriever whole_paper`), a reference row.

## What we expect, written down first
test2 has about 20 papers, so its intervals should be narrower than on the 13 LitXBench test papers, but a small
gain may still not be clear. "No clear difference" is a valid result and will be reported as it is. The closed-book
row is a gate: if it answers many test2 questions, the questions can be answered from memory, and that is reported.
`score` warns when the closed-book row is right on more than 15 % of the test2 headline questions.

## Rules
- One run for each row. The only repeat is the second hybrid + contexts run, which is the A/A guard.
- No change of settings after any test2 answer number is seen.
- A technical failure (API error, crash) may be resumed with the same run id, the same settings and the same code.
  Nothing else is resumed.
- Any change of code, of the data-v2 files or of the contexts file after this commit voids the comparison, and must
  be reported if it happens. `run_slice` refuses such a resume.
- The data-v2 corpus is not rebuilt after the contexts are written: `promote` is not run again.

## Disclosures
- **Silver labels.** The gold values were written by a model, not by experts. The checked questions agree with an
  independent reader, but two models can agree on the same wrong value.
- **The labeller is also the answerer.** The silver labels were extracted by Claude Opus 5.5, the same model that
  answers in every row. When it misreads a value the same way as labeller and as answerer, the wrong answer is
  scored right, so shared misreadings would raise the absolute test2 accuracy of every row. The paired comparison
  is less affected, because both of its rows share this bias.
- **The blind check favours clear questions.** The check keeps only questions that GPT-6.2-Astra could answer from
  the whole paper. test2 leans towards clear questions, so it is probably easier than LitXBench test. It measures
  retrieval and reading on fair questions, not on hard-to-read ones.
- **The extractor may have seen LitXBench.** LitXBench was published in April 2026. If Claude Opus 5.5 saw its
  annotations in training, the calibration (results/silver-calibration.md) overstates how well the extractor does on
  new papers.
- **The extractor was tuned once, on dev gold papers.** Calibration v1 stopped at a lenient precision of 0.37
  (results/silver-calibration-v1.md). The v2 prompt rules, worked examples and property names come from the 6 dev
  gold papers only, and the v2 gate is the 13 test gold papers. While finding out why v1 failed, the controller also
  looked at the rows of 3 test gold papers (doi_10_1155__2019__2157592, doi_10_1038__s41467_019_08460_2 and
  doi_10_3390__met9030351) and at the per-paper totals of all 19. No v2 rule comes from what was seen only there.
- **Test results of other splits were already seen.** The LitXBench test results of all rows, v2-best included, were
  seen before this was written (analysis/RESULTS.md). The settings were chosen on dev only.
- **The corpus differs from the LitXBench one.** data-v2 holds the 19 gold papers, the promoted silver papers, and
  the distractors that no promoted paper removed. Up to 30 of the 150 distractors can be gone, so search among the
  papers is slightly easier than in the LitXBench test, and the numbers are not directly comparable.
- **Hybrid + contexts uses bge-small on CPU, and v2 uses bge-large on mps.** The device is part of the system
  difference, as in the LitXBench test.
- Neighbour chunks send about 50 % more text to the answer model, so the cost per question of v2 is higher.

## Frozen data
Filled in by the controller before this file is committed for the runs: test2 papers, questions, and the sha256 of data/silver/test2_questions.jsonl and of data-v2/questions.jsonl.
