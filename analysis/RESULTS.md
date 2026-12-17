# Results and research notes

This document tells the whole project in the order it was done: the setup, the dev runs, the pre-registered test
run, the retrieval v2 experiment, a check of the questions, two tries to add more test papers with LLM-written
labels (called **silver** labels, as opposed to the experts' gold ones), and one try with the MPEA dataset's human
labels. All numbers come from the files in [`results/`](../results/). Percentages are rounded to one decimal place;
intervals are 95 % paired or unpaired paper-level cluster bootstraps (B = 2000, seed 0) unless the line says
otherwise. The answer runs finished on 2026-11-25, and the silver work of sections 8 to 10 ran from 2026-11-27 to
2026-11-30, with one exploratory look back at section 10 on 2026-12-03. The MPEA try of section 9 ran on 2026-12-07.
Sections 15 and 16, the larger corpus and the second try on new papers, were added on 2026-12-16. Section 17,
alloy names written with an x, was added on 2026-12-17.

## 1. Summary

**The question.** How well does a RAG system answer questions built from expert annotations of alloy papers, where
does it break, and which changes really help?

**The steps, in order.**

| Step | What was done | What came out |
| --- | --- | --- |
| Setup (section 2) | 19 LitXBench gold papers and 150 distractors in one corpus; 321 questions from 403 expert rows, split by paper into dev (6) and test (13) | One corpus of 5,121 chunks, the questions and a scorer |
| Dev runs (section 3) | Every system row on the 6 dev papers | Hybrid search and chunk contexts looked best |
| Test run (section 4) | The analysis was pre-registered, then the rows ran on the 13 test papers | Contexts 91.4 %; no pre-registered comparison is a clear accuracy win |
| Dev against test (section 5) | What dev suggested, set against what test showed | Four dev findings did not carry over |
| Retrieval v2 (section 6) | A free retrieval-only sweep on dev, then one pre-registered test run | +1.7 points, no clear difference |
| Question check (section 7) | GPT-6.2-Astra checked 50 random questions against their papers | All 50 gold values hold; 3 questions may allow a second reading |
| Silver papers (section 8) | Before labelling new papers, an LLM labels the 19 gold papers as a gate | Precision 0.37 (all 19 papers), then 0.69 on the 13 test papers (0.66 on all 19), against a bar of 0.80: stopped |
| An independent annotation (section 9) | MPEA, a hand-curated dataset, against the same LitXBench rows | 0.70 of MPEA's rows have a matching LitXBench row, mostly missing for coverage; where both annotate the same alloy and property, 108 of 114 values agree. The extractor: 0.87 by the same rule |
| Human labels for new papers (section 9) | MPEA's own rows for papers outside LitXBench, through free checks only | 11 papers have a free full text; 2 papers and 14 questions survive the free checks (corrected; first counted as 5 and 47), against a bar of 10 and 100 set in advance: stopped, $0 |
| Answer gate (section 10) | Text, blind and judge checks of the silver answers, on the 6 dev gold papers | 54 of 131 questions kept; 37 of the 41 comparable ones agree with LitXBench (0.90); about $10 of GPT checks per paper: stopped before the test papers |
| Which check worked (section 10, after the stop) | Each check scored as a confidence signal by its AUC, on all 91 comparable dev questions | One judge flag, "a sibling value a reader could take", carries the signal (AUC 0.87); the blind check carries none (0.51). Found after the run, so it decides nothing |

**What came out.**
- **Search is the bottleneck.** Given the right chunk, the answer model is right on 93.8-100 % of questions.
  Most failures of every search row are "gave up, the gold chunk was not retrieved".
- **Chunk contexts are the largest gain.** Hybrid search with an LLM-written context per chunk scores 91.4 % on
  test, against 74.3 % without (+17.1 points [+0.0, +38.1]). The accuracy interval touches 0, so the
  pre-registered verdict is "no clear difference". The retrieval gain, a secondary metric over the 81 questions
  whose gold chunk could be located (hit@10 +17.3 points [+2.6, +48.6]), clears 0.
- **No pre-registered comparison is a clear accuracy win.** Hybrid vs BM25, section vs fixed chunks, contexts vs
  none, and v2 vs contexts all have intervals that reach 0.
- **Dev results did not always carry over.** Fixed windows, the dense weight of 3 and the v2 combination all
  looked better on 6 dev papers than they turned out on 13 test papers.
- **The whole gold paper sets a ceiling.** Given the right paper in full, the model scores 96.6 % for $2.08 with
  prompt caching. That row is told which paper to read, so it is a ceiling for the answer step, not an alternative
  to searching 169 papers.
- **A larger test set with silver labels was not built.** On the 13 test gold papers, 69 % of the rows Claude Opus
  5.5 wrote matched a LitXBench row, against a bar of 80 % set in advance. An independent hand-curated dataset (MPEA)
  matches 70 % of its rows on a looser rule, mostly because LitXBench annotates other values; where both annotate the
  same alloy and property, 108 of 114 values agree, and by the same rule the extractor matches 87 %. So the bar
  measured agreement with one annotation set's coverage and conventions as much as correctness. A second gate that
  checks each answer against the paper kept 54 of 131 dev questions, 37 of the 41 comparable ones agreed with
  LitXBench, and the checks cost about $10 per paper, so it stopped before the test papers (section 10). Human
  labels for new papers, MPEA's own rows, stopped at a free check: most MPEA papers are paywalled, and about half of
  its values on the free ones are not written in the text (section 9).

## 2. Setup

### Data
- **Gold papers:** the 19 papers of LitXBench, with 403 expert-annotated measurements (alloy, process history,
  test conditions, property, value, unit, source pointer). Source types: table 164, none 113, quote 102,
  section 12, figure 12.
- **Distractors:** 150 open-access alloy papers from Europe PMC (450 candidates; 33 dropped because they study a
  gold alloy, 4 too short). They use the same text format as the gold papers, checked by a format-leak table
  (data/README.md).
- **Corpus:** 169 papers, 5,121 section chunks (at most 400 tokens; a table stays whole with its caption), 489
  tables.

### Questions
- 321 questions from the 403 rows. 311 rows can become a question (a material-level row with one exact or
  approximate number); 19 of them were dropped because another row would give the same question, which leaves 292
  answerable questions, plus 29 unanswerable ones (15 property swaps, 14 temperature shifts).
- Split by paper with a fixed seed: **dev** 6 papers, 130 questions (116 answerable, 14 unanswerable, 5
  figure-only); **test** 13 papers, 191 questions (176 answerable, 15 unanswerable, 1 figure-only).
- Claude Opus 5.5 reworded every question from a template ($1.15). Automatic checks keep the exact alloy and
  process in the wording and refuse any wording that states the answer.
- Figure-only questions (the value is only in a plot) are scored apart and kept out of the headline.

### System
- **Retrievers:** BM25 (own implementation, Lucene IDF, a tokenizer that keeps chemical formulas whole), dense
  (BAAI/bge-small-en-v1.5 with the BGE query prefix), hybrid (reciprocal rank fusion, k_rrf = 60, depth 100).
- **Contexts:** one sentence per chunk by Claude Haiku 5.5, written once for the whole corpus ($1.96), placed
  between the chunk header and its body in both indexes.
- **Answer step:** Claude Opus 5.5, effort low, k = 10, structured output: `value`, `unit`, `cited_chunk_ids`,
  `not_found`. Cited ids that were not retrieved are dropped.
- **Agent row:** a manual tool loop; Opus calls `search` (hybrid, k = 5) at most 5 times and must finish with
  `submit_answer`.

### Metrics
- **Accuracy** (primary): the share of answerable questions where the value matches the gold value after unit
  conversion, within ±0.5 % (EXACT) or ±2 % (APPROX), and the system did not abstain. Unanswerable questions are
  not part of it; abstention_accuracy scores them.
- **hit@k:** a located gold chunk is in the top k. Measured only for questions whose gold chunk could be located
  in the section chunks: 99 of 111 answerable dev questions, 81 of 175 on test.
- **value@k:** a top-k chunk from the gold paper writes the gold value. Covers every answerable question, but can
  count a coincidental number.
- **wrong_state_rate:** the answer equals a sibling value (same alloy and property, another processing state).
- **abstention_accuracy:** the share of unanswerable questions where the system abstained.
- **citation_ok_rate:** a cited chunk writes the answered value.

## 3. Dev runs (6 papers, 125 headline questions)

Every row ran first on the 6 dev papers. These runs chose what to test; none of them is a final result.

| Row | Accuracy [95 % CI] | hit@10 | value@10 | wrong_state | Abstention | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Closed book | 4.5 % [0.0, 13.8] | - | - | 1.8 % | 85.7 % | $0.55 |
| BM25 | 44.1 % [22.1, 73.3] | 43.4 % | 49.5 % | 0.0 % | 100 % | $4.16 |
| Dense | 62.2 % [42.0, 83.1] | 69.7 % | 70.3 % | 6.3 % | 100 % | $3.78 |
| Hybrid | 74.8 % [42.8, 94.3] | 76.8 % | 75.7 % | 0.9 % | 100 % | $3.89 |
| Hybrid, dense weight 3 | 73.0 % [55.1, 85.6] | 77.8 % | 76.6 % | 3.6 % | 100 % | $3.87 |
| Hybrid, fixed windows | 54.1 % [25.0, 81.8] | n/a | 61.3 % | 0.0 % | 100 % | $4.03 |
| Hybrid + contexts | 89.2 % [81.5, 96.6] | 90.9 % | 91.0 % | 0.9 % | 100 % | $4.47 |
| Agent | 91.9 % [78.8, 98.6] | n/a | 82.9 % | 0.0 % | 85.7 % | $5.21 |
| v2-best (tuned on dev, section 6) | 96.4 % [90.8, 99.3] | 96.0 % | 94.6 % | 0.0 % | 100 % | $6.21 |
| Oracle (99 questions) | 100 % (99/99) | - | - | 0.0 % | - | $0.71 |
| Whole paper | 99.1 % [97.8, 100.0] | - | - | 0.0 % | 100 % | $1.11 |

What dev suggested, before any test run:
- Hybrid cut dense's wrong-state answers from 6.3 % to 0.9 %.
- Contexts gave +14.4 points.
- Fixed windows cost about 21 points.
- Dense weight 3 helped one table and was expected to overfit.

## 4. The pre-registered test run (13 papers, 190 headline questions)

Before the first test run, the metric, three comparisons and the verdict rule were committed in
analysis/PREREGISTRATION.md. Then the rows ran on the 13 test papers.

### Results

| Row | Accuracy [95 % CI] | hit@10 | value@10 | wrong_state | Abstention | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Closed book | 9.7 % [0.0, 21.3] | - | - | 1.1 % | 100 % | $0.87 |
| BM25 | 76.6 % [56.3, 92.8] | 81.5 % | 79.4 % | 0.0 % | 100 % | $6.30 |
| Dense | 61.1 % [41.4, 79.7] | 45.7 % | 64.0 % | 0.6 % | 100 % | $5.78 |
| Hybrid | 74.3 % [49.7, 94.0] | 75.3 % | 77.7 % | 1.7 % | 100 % | $6.17 |
| Hybrid (A/A repeat) | 74.9 % [50.4, 94.4] | 75.3 % | 77.7 % | 1.1 % | 100 % | $6.17 |
| Hybrid, dense weight 3 | 68.6 % [46.2, 87.7] | 64.2 % | 72.6 % | 1.1 % | 100 % | $6.04 |
| Hybrid, fixed windows | 79.4 % [61.5, 90.5] | n/a | 81.7 % | 1.1 % | 100 % | $6.13 |
| Hybrid + contexts | 91.4 % [76.8, 97.4] | 92.6 % | 93.1 % | 0.6 % | 100 % | $6.79 |
| Agent | 93.1 % [83.3, 98.1] | n/a | 93.1 % | 1.1 % | 86.7 % | $7.28 |
| v2-best (section 6) | 93.1 % [80.0, 98.5] | 95.1 % | 94.9 % | 0.6 % | 93.3 % | $9.53 |
| Oracle (81 questions) | 93.8 % [71.9, 100.0] | - | - | 0.0 % | - | $0.52 |
| Whole paper | 96.6 % [85.4, 100.0] | - | - | 0.6 % | 93.3 % | $2.08 |

No run had an API error or a refusal.

**Hybrid + contexts by source type (test):**

| Source type | Questions | Accuracy | hit@10 |
| --- | --- | --- | --- |
| table | 64 | 100.0 % | 98.4 % |
| none (no source pointer) | 77 | 92.2 % | - |
| quote | 31 | 77.4 % | 68.8 % |
| section | 3 | 33.3 % | 100.0 % |

Values quoted in running text are the hardest: their chunks are prose, and the question's wording rarely matches
the sentence.

### Pre-registered verdicts

The rule (analysis/PREREGISTRATION.md): a difference is clear only if its 95 % paired interval excludes 0 and the
difference is larger than the A/A gap. The A/A gap is 0.6 points on accuracy (74.3 % and 74.9 %).

| Comparison (B - A, accuracy) | Difference | 95 % CI | Verdict | Leave one paper out |
| --- | --- | --- | --- | --- |
| Hybrid vs BM25 | -2.3 | [-10.5, +7.2] | no clear difference | -4.1 to +2.2 |
| Hybrid + contexts vs hybrid | +17.1 | [+0.0, +38.1] | no clear difference | +3.7 to +22.1 |
| Hybrid (section) vs fixed windows | -5.1 | [-29.6, +20.5] | no clear difference | -13.1 to +9.6 |

- **Contexts:** better on 4 papers, tied on 8, worse on 1. With one paper left out, the verdict becomes clear in 1
  of 13 cases. Its hit@10 gain, +17.3 points [+2.6, +48.6], is a clear difference.
- **Hybrid vs BM25:** on dev, hybrid was 30.7 points ahead of BM25; on test, BM25 alone was 2.3 points ahead. The
  dev gap did not carry over (section 5).
- **Section vs fixed:** the 21-point dev gap reversed in sign on test, inside a very wide interval.

The pre-registration disclosed that, with 13 papers, percentile cluster-bootstrap intervals cover about 91 % for a
nominal 95 %.

### Exploratory comparisons

| Comparison (B - A, accuracy) | Difference | 95 % CI | Note |
| --- | --- | --- | --- |
| Hybrid weight 3 vs hybrid | -5.7 | [-10.7, -2.0] | clear difference: worse on 5 papers, better on none |
| Agent vs hybrid | +18.9 | [+2.8, +40.6] | clear difference: better on 7 papers, worse on none |
| Agent vs hybrid + contexts | +1.7 | [-1.5, +8.8] | no clear difference |
| v2-best vs hybrid + contexts | +1.7 | [+0.0, +5.8] | its own pre-registration; see section 6 |

The agent matches contexts without needing them, but it answered 2 of the 15 unanswerable questions with a value
(abstention 86.7 %), and it costs 7 % more.

### Error analysis

Each failed headline question gets exactly one type, from an ordered rule list (src/alloy_rag/errors.py).

| Type | Hybrid | Hybrid + contexts | Agent | v2-best |
| --- | --- | --- | --- | --- |
| gave up, gold not retrieved | 37 | 13 | 5 | 10 |
| gave up, gold retrieved | 2 | 1 | 2 | 1 |
| wrong state | 3 | 1 | 2 | 1 |
| near miss (within 5 %, outside tolerance) | 3 | 0 | 1 | 0 |
| unit problem | 0 | 0 | 2 | 0 |
| made-up answer (unanswerable) | 0 | 0 | 2 | 1 |
| **all failures** | **45** | **15** | **14** | **13** |

- From hybrid to hybrid + contexts, 34 questions changed type: 25 moved from "gave up, not retrieved" to correct,
  2 from "gave up, retrieved" to correct, 2 from wrong state to correct, 3 from near miss to correct, and 2
  correct answers became failures.
- Answers from another paper were rare: only fixed windows and dense weight 3 gave one each on test, although 46
  test and dev questions have an alloy that 11 distractor papers also study.
- The answer step is careful: it abstains instead of guessing when the gold chunk is missing. That keeps
  wrong-state and made-up answers near zero, but it turns every search miss into a failure.

## 5. What did not carry over from dev to test

| Finding on dev (6 papers) | On test (13 papers) |
| --- | --- |
| BM25 44.1 %, far below hybrid 74.8 % | BM25 76.6 %, slightly above hybrid 74.3 % |
| Fixed windows 20.7 points below section chunks | 5.1 points above, no clear difference |
| Dense weight 3 within 2 points of hybrid | 5.7 points worse, a clear difference |
| v2-best 7.2 points above hybrid + contexts | 1.7 points above, no clear difference |

The dev papers differ from the test papers more than the dev intervals suggested. A single dev paper with many
table questions can swing a row by 20 points. This is the main reason the test analysis was fixed in advance, and
why every dev-only finding in this repository is labelled exploratory.

## 6. Retrieval v2 (exploratory)

### Motivation
A survey of recent RAG practice (late November 2026) suggested six changes: a stronger embedder before more LLM
enrichment, contexts mainly for keyword search, neighbour-window expansion, a different fusion or a reranker, table
row entries, and query expansion. On dev, accuracy was close to hit@10 for the two rows checked (hybrid 74.8 % /
76.8 %; contexts 89.2 % / 90.9 %), so each change was first measured with retrieval-only metrics, at no API cost.
(This does not hold for every row: on test, dense has hit@10 45.7 % and accuracy 61.1 %.)

### Retrieval-only sweep on dev
The grid was committed before any number (analysis/EXPLORATORY-retrieval-v2.md). Every S row is the hybrid +
contexts baseline (R1) plus one switch. hit@ctx is hit@k over every chunk passed to the answer model (the top k,
plus any neighbours); won/lost counts the questions that one row finds and the other does not, against R1. The sweep
ran on the Apple GPU (mps); R0 and R1, recomputed on the CPU, give exactly the paid rows.

| Row | Change | hit@1 | hit@10 | hit@ctx | Chunks | Tokens | Won/lost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | no contexts | 14.1 | 76.8 | 76.8 | 10.0 | 1,834 | 2/16 |
| R1 | baseline | 10.1 | 90.9 | 90.9 | 10.0 | 2,169 | - |
| S1a | bge-base | 7.1 | 85.9 | 85.9 | 10.0 | 2,139 | 2/7 |
| S1b | bge-large | 12.1 | 96.0 | 96.0 | 10.0 | 2,163 | 5/0 |
| S2 | contexts in BM25 only | 16.2 | 88.9 | 88.9 | 10.0 | 2,185 | 0/2 |
| S3 | neighbours (±1 around the top 5) | 10.1 | 90.9 | 97.0 | 15.6 | 3,253 | 6/0 |
| S3-ctrl | k = 20 instead | 10.1 | 90.9 | 94.9 | 20.0 | 4,225 | 4/0 |
| S4a | fixed slots (interleave) | 2.0 | 60.6 | 60.6 | 10.0 | 2,201 | 0/30 |
| S4b | rerank the union of both top-30 lists | 13.1 | 79.8 | 79.8 | 10.0 | 2,242 | 3/14 |
| S4c | rerank the RRF top 30 | 14.1 | 81.8 | 81.8 | 10.0 | 2,222 | 3/12 |
| S5 | one index entry per table row | 13.1 | 91.9 | 91.9 | 10.0 | 2,140 | 2/1 |
| S6 | abbreviation and alias expansion | 11.1 | 92.9 | 92.9 | 10.0 | 2,163 | 2/0 |
| ALL-large | all on, bge-large, rerank union | 12.1 | 76.8 | 96.0 | 15.5 | 3,321 | 6/1 |
| ALL-base | all on, bge-base, rerank union | 12.1 | 76.8 | 96.0 | 15.6 | 3,321 | 6/1 |
| ALL-free | all on, no paid contexts | 12.1 | 72.7 | 82.8 | 15.7 | 2,805 | 6/14 |

Observations:
- **The reranker loses tables.** 13 of S4b's 14 losses are table questions. bge-reranker-base raises hit@1 a
  little but pushes table chunks out of the top 10.
- **"Contexts mainly for BM25" did not hold.** Contexts help the dense index too (S2 is worse).
- **Bigger is not monotone.** bge-base is worse than bge-small; bge-large is better.
- **Neighbours beat simply retrieving more.** S3 reaches a higher hit@ctx than k = 20 with 23 % fewer tokens.
- **The free switches do not replace contexts.** ALL-free is 8.1 points below R1.
- **ALL-base and ALL-large tie.** With the reranker on, it picks the top 10 from both lists; the two embedders give
  different lists for 49 of the 130 questions, but the same hits.

### The best-of row
BEST = bge-large + neighbours + query expansion: the switches that won with no question lost. Chosen on dev, so
its dev numbers are optimistic.

| Dev | hit@1 | hit@5 | hit@10 | hit@ctx | Won/lost | Answer accuracy | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 (hybrid + contexts) | 10.1 | 54.5 | 90.9 | 90.9 | - | 89.2 % | $4.47 |
| BEST | 17.2 | 79.8 | 96.0 | 98.0 | 8/1 | 96.4 % | $6.21 |

### One pre-registered test run
The settings, the comparison and the expectation ("a clear difference is unlikely with 13 papers") were committed
before any paid v2 run (analysis/PREREGISTRATION-v2-test.md), and run_slice refuses a v2 test run that does not
match that file. The run covered all 191 questions, with no limit.¹

¹ It ran at commit b457751, which is bad2d61 in this repository: the history was rewritten before publishing to
replace the author email and drop a folder of planning notes. Every other file is byte-identical (the src/ tree is
0b1f03a in both).

| Test | Accuracy | hit@10 | value@10 | Abstention | Failures | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Hybrid + contexts | 91.4 % | 92.6 % | 93.1 % | 100 % | 15 | $6.79 |
| v2-best | 93.1 % | 95.1 % | 94.9 % | 93.3 % | 13 | $9.53 |

**Verdict:** +1.7 points [+0.0, +5.8], no clear difference. Better on 2 papers, tied on 11, worse on none; with
one paper left out, +0.6 to +2.2 points. v2 finds more gold chunks and gives up less often, but it made up one
answer to an unanswerable question, and it costs 40 % more because neighbours add about 50 % more text.

### Sentence entries for values quoted in prose (dev only)
Values quoted in running text stay the weakest type (v2-best: 83.9 % on the 31 test ones); this test number is
why the idea was tried, so it is a choice informed by test, and it was measured on dev only. A seventh switch, S7,
also indexes each prose sentence that holds a number, with the sentence before it, as a small entry; a hit on the
entry counts as a hit on its chunk, as for table rows. Its grid and its rule were written down first
([analysis/EXPLORATORY-sentences.md](EXPLORATORY-sentences.md)); a BM25-only variant, S7b, was added after the first
numbers and is marked as chosen on dev. The numbers are in
[results/sentences-sweep-dev.md](../results/sentences-sweep-dev.md).

| Dev, retrieval only | hit@5 | hit@10 | hit@ctx | Won/lost on hit@ctx |
| --- | --- | --- | --- | --- |
| R1 (hybrid + contexts) | 54.5 | 90.9 | 90.9 | - |
| S7 (R1 + sentence entries) | 40.4 | 63.6 | 63.6 | 1/28 against R1 |
| S7b (R1 + entries in BM25 only) | 43.4 | 84.8 | 84.8 | 1/7 against R1 |
| BEST | 79.8 | 96.0 | 98.0 | - |
| BEST-S7 | 59.6 | 89.9 | 98.0 | 1/1 against BEST |
| BEST-S7b | 64.6 | 94.9 | 98.0 | 1/1 against BEST |

**Verdict: not run on test.** Each row wins one quote question and loses table questions: the many small entries
push the gold chunk down (with S7b, lower for 43 questions and higher for 4 against BEST). The rows on BEST meet the
written rule (1 won, 1 lost) only because neighbours bring the chunks back into the list, so the net gain is zero and
a test run (about $10) was not worth it. The switch stays in the code, off by default.

## 7. Checking the questions (50 random questions)

The question builder drew 50 random answerable questions for a hand check (`questions_review.csv`, rebuilt
locally by `build_questions`). Each was
checked by **GPT-6.2-Astra** (OpenAI, reasoning effort max), a model family independent of the Claude model that
worded the questions. GPT got the question, its gold row and the whole gold paper, and was asked three things:
- Does the paper report the gold value for exactly this alloy, process and condition?
- Would a careful reader reach the gold value and not a sibling value?
- Is anything wrongly worded?

It ran read-only, with one fresh session per question; the 50 checks used 1.57 million tokens. The verdicts are in
[`results/question-check-gpt-6.2-astra.csv`](../results/question-check-gpt-6.2-astra.csv).

| Outcome | Questions |
| --- | --- |
| Gold value found in the paper | **50 of 50** (no wrong gold value, none missing from the text) |
| No problem at all | 19 |
| Wording or encoding issue that does not change the answer | 28 |
| Could change the answer | 3 |

**The 28 issues that do not change the answer:**
- **12: "23 °C" where the paper says only "room temperature"**, sometimes also without the strain rate. The
  structured conditions store room temperature as 23 °C. One of them, q0288, sits in a table row labelled
  −23 °C and needs a human look.
- **9: a process step encoded differently from the paper.**
  - In 4 questions on one paper, a 1,400 °C mold temperature is recorded as the induction-melting temperature.
  - In 3, a minimum time held molten is recorded as the arc-melting time.
  - In 2, the preparation of a steel substrate is listed as part of a coating powder's history.
- **5: the paper's own tables label the alloy inconsistently** (Cu3 in one table, Cu5 in the other), so the
  process attribution is uncertain but the value is unique.
- **2: corrosion questions that omit the test solution and the reference electrode.**

**The 3 that could change the answer:**
- **q0022** (figure-only, so outside the headline): the question does not say "crack initiation", and the paper
  also reports a higher toughness after crack growth.
- **q0267:** the question does not say which grain-size mean. The paper gives an EBSD mean (39.5 μm, the gold
  value) and ASTM means of 127 and 90 μm. Five test rows answered 127 μm and were scored wrong: hybrid, its A/A
  repeat, dense weight 3, fixed windows and the agent. The contexts, v2-best, oracle and whole-paper rows answered
  39.5 μm. The scoring stays as pre-registered. If 127 also counted, the contexts gain over hybrid would be about
  0.6 points smaller (one of 175 answerable questions) and the agent's lead over contexts 0.6 points larger. No
  pre-registered verdict would change.
- **q0078:** the denominator of a boundary fraction (CSL boundaries or all grain boundaries) is not stated.

**What this means.** The gold values hold up. Most flags are about how the structured fields read when this project
prints them in a question (room temperature written as 23 °C, process steps written as a chain); the wording step was
required to keep those fields, and none of the flags changes a gold value. About 3 in 50 questions (6 %, Wilson 95 %
interval 2-16 %) may allow a second reading. That is a small ceiling below 100 % and would not change any verdict. Four
items are worth a human expert's look: q0288, q0267, q0078 and q0022. This is an LLM check, not an expert review.

## 8. Growing the test set with silver papers

**Why.** 13 test papers give wide intervals, and LitXBench 0.1.3 has no more annotated papers. The plan was a second
test split, test2, made of open-access alloy papers outside LitXBench. Claude Opus 5.5 would write their ground truth in
LitXBench's format (silver labels), and GPT-6.2-Astra would check every question blind. The code is in
`src/alloy_rag/silver/`, the steps are in [data/README.md](../data/README.md), and the test2 analysis was pre-registered
in [PREREGISTRATION-test2.md](PREREGISTRATION-test2.md).

**The quality gate.** Before any new paper, the extractor annotates the 19 gold papers, and its rows are compared with
the experts' rows. A row matches when the alloy, the property, the value (within the scorer's tolerance), the test
temperature, the process chain and the statistic all agree, because a silver question prints all of them. Precision
decides, because an unmatched row could become a question with a wrong label (section 9 shows that most unmatched rows
are values LitXBench does not annotate, not wrong ones). Recall only sets how many questions there are. The bar, set
before the first run, is a lenient precision of at least 0.80. The lenient match treats a field that one side leaves
empty as matching; for example, LitXBench leaves the test temperature empty in 241 of its 403 rows, and an empty test
temperature matches room temperature. The full rules are in
[results/silver-calibration.md](../results/silver-calibration.md).

Before the gate, 263 candidate papers were fetched from Europe PMC, and Claude Haiku 5.5 scored their quality
against a rubric drawn from the gold papers: 143 passed. No candidate paper was extracted.

**Two tries, both stopped.**

| Try | Papers that decide | Lenient precision | Lenient recall | Strict precision | Cost |
| --- | --- | --- | --- | --- | --- |
| v1 | all 19 | 0.37 (153/413) | 0.49 (153/311) | 0.21 (86/413) | $5.59 |
| v2 | 13 test | **0.69** (135/197) | 0.70 (135/193) | 0.48 (95/197) | $4.97 |

- **v1 read the numbers but not the conventions.** Of its 260 unmatched rows, only 1 differed in its value alone
  and 2 in the test temperature alone. The others used a property that the experts did not label for that alloy
  (88), wrote the process chain differently (87), or gave a composition that no expert row has (82).
- **v2 was taught the experts' conventions from the 6 dev papers only:** three dev papers as worked examples (v1
  had used two test papers), three process rules (milling powders together is mechanical alloying, the melt
  temperature goes on the melting step, and the steps that made the starting powder come first), and a closed list
  of 41 property names. Because the rules come from dev, only the 13 test papers decide.
- **Like for like, over all 19 papers,** precision rose from 0.37 to 0.66 (209/318) and recall from 0.49 to 0.67:

| Unmatched rows, all 19 papers | v1 | v2 |
| --- | --- | --- |
| Property the experts did not label | 88 | 24 |
| Process chain written differently | 87 | 34 |
| Composition no expert row has | 82 | 47 |
| Value or test temperature alone | 3 | 4 |

**What still misses on the 13 test papers (62 rows):** property 24, composition 19, process 19, and no row on its
value alone. The papers are mostly all or nothing: 3 match fully, 6 match nothing, and the other 4 lie between 0.75
and 0.87. In the 3 zero papers whose rows I looked at (see the disclosures), one convention touched all of a
paper's rows, such as measured instead of nominal compositions; the numbers were not the problem. On the dev
papers, one coatings paper misses all 28 of its rows: LitXBench gives its compositions in atomic percent,
converted from the paper's weight percent, and the extractor kept weight percent.

**Verdict: stop.** test2 was not built, so the corpus and every number in sections 3 to 7 stay as they were. A
third try would tune on the 13 papers that decide, and lowering the bar after seeing 0.69 would move the goalposts.

**Disclosures.** While diagnosing v1, I looked at the rows of 3 test papers (2157592, s41467_019_08460_2,
met9030351); no v2 rule comes from what was seen only there. Claude Opus 5.5 may have seen LitXBench's annotations
in training, which would make both tries look better than they would on new papers. The 13 test papers were
seen twice (v1 and v2), so they are test papers, not untouched ones. The silver run cost $10.84 ($0.28 + $10.56,
section 12).

## 9. How strict was the bar: an independent annotation

The stop left one question open: was 0.80 a fair bar? The MPEA dataset (Borg et al. 2020, Scientific Data 7, 430,
Apache-2.0) is a hand-curated table of 1,545 rows from 265 papers, built as a property database, and 18 of the 19
gold papers are among them. So those 18 papers have a second, independent human annotation.
[mpea_vs_litxbench.py](mpea_vs_litxbench.py) compares MPEA and the v2 extractor with the LitXBench experts by one
rule: the same alloy, property, value (the scorer's tolerance) and test temperature, where 19.5-27.5 °C counts as
room temperature. The process is ignored, because MPEA writes it only as CAST, WROUGHT, ANNEAL, POWDER or OTHER, and
only MPEA's properties are compared: strength, fracture strain, Vickers hardness, density, Young's modulus and grain
size. The output is in [results/silver-human-vs-human.txt](../results/silver-human-vs-human.txt).

| Against the LitXBench experts | Precision, 12 test papers | Recall, 12 test papers | Precision, all 18 papers |
| --- | --- | --- | --- |
| MPEA (an independent annotation) | 0.70 (108/155) | 0.70 (112/161) | 0.65 (159/246) |
| Silver extractor v2 | **0.87** (149/172) | 0.94 (151/161) | 0.88 (220/249) |

- **Most of MPEA's unmatched rows are coverage, not disagreement.** Of its 47 unmatched test rows, 41 are an alloy
  or a property that LitXBench does not annotate for that paper (or an alloy written another way), and 6 are a
  different value. Where both datasets annotate the same alloy and property, they agree on 108 of 114 values (0.95).
  With a 5 % value tolerance, MPEA's test precision is 0.71.
- **By the same rule, the extractor matches 0.87, and every value where both annotate the same alloy and
  property.** Its 23 unmatched test rows are 21 values that LitXBench does not annotate and 2 alloys. The gap
  between this 0.87 and the gate's 0.69 is what this rule leaves out: the process chain, the properties outside
  MPEA's list, and the one test paper that MPEA does not cover.
- **So the 0.80 bar measured agreement with one annotation set's coverage and conventions, as much as correctness.**
  An independent dataset built for another purpose also scores under 0.80 on this measure. This does not turn the
  stop into a pass: the bar was set in advance, and test2 stays unbuilt. It changes what a next try should measure:
  whether each question's answer is right as worded.
- **Limits.** The extractor was taught LitXBench's property list and conventions from the dev papers and may have
  seen LitXBench's annotations in training; MPEA had neither. MPEA has its own scope (a property database, with
  values read off plots), so its differences are of scope and convention as much as of value. And this rule ignores
  the process, which a silver question prints.

### Human labels for new papers: MPEA's own rows (stopped before any paid step)

MPEA annotates 247 papers outside LitXBench, so its own rows could label a test set of new papers by hand. The stop
rule was set before the count: at least 10 papers and 100 answerable questions after every free check, or stop
before any paid step. The full funnel is in
[results/mpea-test-split-funnel.md](../results/mpea-test-split-funnel.md).

- **Free full text is rare.** Europe PMC, the source of the distractors, has open full text for none of the 247 new
  papers. By OpenAlex, 71 % of MPEA's papers are closed, mostly Elsevier, and a personal Elsevier key does not reach
  ScienceDirect's full text. 19 papers were candidates once alloys shared with LitXBench or with each other were
  removed, and 11 of them could be obtained, from the publisher, OSTI, university repositories or arXiv.
- **About half of MPEA's values are not in the text.** On the 11 papers, 73 of 152 MPEA values fail the text
  check, and 67 of them are absent even after a unit change, so they were most likely read off figures. After the
  one-property rule, the ambiguity drop, the text check and the minimum of 5 questions per paper, 5 papers and 47
  questions remain, against the bar of 10 and 100. The work stopped there, at $0.
- **Correction, 2026-12-16: 47 was too high.** The text check passes a number that stands anywhere in the paper, such as a
  line number. Read one by one, at most 21 of the 47 hold up, and **2 papers and 14 questions** are left. The decision
  to stop does not change.
- **What it means.** A test set with human labels for this field cannot grow much from open text alone: the papers
  are mostly paywalled, and a property database like MPEA records many values that only a figure shows.

## 10. Checking answers instead of conventions (stopped after the dev papers)

**Why.** Section 9 showed that the calibration gate measured agreement with LitXBench's coverage and conventions as
much as correctness. So a second gate was built to measure what a test question needs: whether its answer is right
as worded. I chose this approach on 2026-11-30, to run with no person in the loop.

**The checks.** Each silver question passes three checks, in order, and a failed check decides at once:
1. **Text check (free):** the gold value is written as a number in the paper's own text.
2. **Blind check:** GPT-6.2-Astra, given the paper but not the answer, gives the same value.
3. **Judge check:** a second GPT-6.2-Astra session, given the paper, the question and the answer, confirms the value
   for exactly this alloy, process and condition, sees no sibling value a reader could take instead, and finds no
   wording that changes the answer.

**The gate.** The kept answers of the gold papers are compared with LitXBench's rows (same alloy, property, test
temperature and state). The bar, to be applied once on the 13 test gold papers, was at least 0.95 of the comparable kept
answers in agreement (the level of section 9: where MPEA and LitXBench annotate the same alloy and property, they agree
on 108 of 114 values), with at least 60 comparable. The 6 dev gold papers ran first, as tuning. The code is in
`src/alloy_rag/silver/` (`textcheck.py`, `judge.py`, `kept.py`, `gate.py`, `autorun.py`), and the dev report is in
[results/silver-answer-gate-dev.md](../results/silver-answer-gate-dev.md).

**Dev result (6 papers, tuning only).**

| | Questions |
| --- | --- |
| Built and worded | 131 |
| Removed by the text check | 9 |
| Removed by the blind check | 8 |
| Removed by the judge check | 60 |
| **Kept** | **54 (41 %)** |
| Kept and comparable with an expert row | 41 |
| Of those, agreeing with LitXBench | **37 (0.90, Wilson 95 % interval 0.77-0.96)** |

- **On dev, the judge is what lifts the agreement.** Without it, 114 questions would be kept and 0.78 of the
  comparable ones (69 of 88) would agree; most of the difference is questions whose paper gives several values for
  the alloy. This is a dev tuning number, and its interval reaches 0.78.
- **The judge also removes correct answers.** In 47 of its 60 rejections it said the value is not reported for
  exactly this alloy, process and condition. Its notes point mostly to the project's own conventions, such as "23 °C"
  written for a paper's "room temperature" or a melting time that the paper gives per melt, not to wrong values.
- **The yield is low.** 41 % of the questions survive, and only 1 of the 6 papers would keep 80 % of its questions,
  the share a paper needs to join test2, so few new papers would reach it.

**Cost.** Every GPT call reads the whole paper, about 28,500 tokens. The calls ran through the Codex CLI, logged in
with an OpenAI API key, and OpenAI cached none of it (0 cached tokens, also with one fixed working folder). The dev
checks cost about $60 (236 calls, estimated at $8 per million input and $40 per million output tokens; the real price
may be half), or about $10 per paper. Extracting a paper with Claude Opus 5.5 costs about $0.26, so checking cost
about 40 times as much as labelling. The 13 test papers would have needed about 380 calls (about $95), and the
candidate papers about 940 (about $250), against the $150 OpenAI budget set for the whole run.

**Verdict: stopped before the test papers.** The dev accuracy is under the bar, the yield is low, and the test gate
alone would pass the cap. No test paper was checked, so the bar was never applied, test2 stays unbuilt, and the 13
test papers stay unseen by this gate.

### After the stop: which check carried the signal (exploratory, dev only)

**Why.** The gate used its three checks as one yes/no filter. On 2026-12-03, after the stop, I scored each check and
each of the judge's three flags as a confidence signal instead, the way work on black-box confidence scores its
signals: by the AUC of separating the answers that agree with LitXBench from the ones that do not (0.5 is a coin
flip). Every dev question was compared with the experts here, kept or dropped, by the gate's own rule: 91 of the 131
are comparable (71 agree, 17 unclear, 3 disagree). The script is
[answer_gate_signals.py](answer_gate_signals.py), and the full tables are in
[results/silver-answer-gate-signals-dev.md](../results/silver-answer-gate-signals-dev.md). It made no API call.

| Signal (unclear and disagree count as wrong) | Passes, of 91 | AUC [95 % interval over questions] |
| --- | --- | --- |
| Text check | 91 | 0.50 (it passed every comparable question) |
| Blind check | 88 | 0.51 [0.47, 0.57] |
| Judge check | 41 | 0.66 [0.55, 0.76] |
| Judge flag: reported exactly for this alloy, process and condition | 54 | **0.37** [0.27, 0.48] |
| Judge flag: no sibling value a reader could take | 71 | **0.87** [0.77, 0.96] |
| Judge flag: the wording does not change the answer | 85 | 0.49 [0.44, 0.55] |

- **One flag carries the signal, and another works against it.** The sibling flag alone ranks right answers above
  wrong ones 87 % of the time. The "reported exactly" flag ranks them the wrong way round: it rejected 31 answers
  that agree with the experts, mostly over the project's own conventions (section 10).
- **A rule with the sibling flag only** (text and blind checks, plus that flag) would have kept 95 of the 131
  questions, with 0.94 of the 71 comparable ones agreeing, against 54 questions and 0.90 for the gate.
- **The checks catch ambiguous questions, not wrong values.** Where the experts give one clear value, the extractor
  agrees with it on 71 of 74 questions (0.96) before any check. The sibling flag and the "unclear" verdict both mark a
  paper that gives several values for the alloy, so the 0.87 is partly the same thing measured twice. Against the 3
  real disagreements alone, no signal can be told apart from a coin flip (the intervals run from about 0.2 to 0.99).
- **Cross-model agreement gave nothing here.** The blind GPT reads the same paper and copies the same number, so its
  agreement says nothing about which state the number belongs to.
- **Status.** Chosen after the stop, on 91 questions from 6 papers, with intervals over questions that understate the
  uncertainty. It decides nothing; a gate with the sibling flag only would need its own pre-registered test run.

## 11. What it all means

- **For this system, search is the limit.** With the gold chunk in hand, the answer step is right on 93.8-100 % of
  questions, and most failures of every search row are "gave up, the gold chunk was not retrieved". One sentence
  of context per chunk, written once for $1.96, gave the largest gain measured.
- **For the evaluation, a small sample misleads, so the test was decided in advance.** Four dev findings did not
  carry over to test (section 5). The pre-registration, the A/A run and the paper-level intervals kept the test
  claims honest; with 13 papers, no comparison reached a clear accuracy verdict.
- **For labels, measure the labeller against the annotations, and know what the annotations cover.** Where the
  extractor and LitXBench annotate the same value, they agree as often as two human annotation sets do. The gate
  measured agreement with one annotation set's coverage and conventions (which composition, which property name, how
  a process chain is written). It did its job of keeping unchecked labels out of the scores, but a fair gate for
  silver labels checks each answer against the paper.
- **Checking an answer costs more than writing it.** On dev, the answer gate's GPT checks raised the agreement of
  the kept answers from 0.78 to 0.90, but kept only 41 % of the questions and cost about 40 times the labelling
  (section 10).
  A check that reads the whole paper per question needs a cached prompt to be affordable.
- **Score each check, not only the filter.** Scored one by one after the stop, the checks mostly caught ambiguous
  questions rather than wrong values: one judge flag carried the signal (AUC 0.87), another worked against it (0.37),
  and the blind re-answer carried none (0.51), because it copies the same number from the same text (section 10).

## 12. Cost

| Item | Cost |
| --- | --- |
| Question wording (Claude Opus 5.5, 321 questions) | $1.15 |
| Chunk contexts (Claude Haiku 5.5, 5,121 chunks) | $1.96 |
| Dev answer runs (10 rows, including the agent and its smoke test) | $32.18 |
| Test answer runs (11 rows) | $54.13 |
| v2 dev and test answer runs | $15.74 |
| Silver quality score (Claude Haiku 5.5) | $0.28 |
| Silver calibration v1 and v2 (Claude Opus 5.5, 19 gold papers each) | $10.56 |
| Answer gate: wording the dev gold-paper questions (Claude Opus 5.5) | $0.52 |
| **Total (Anthropic API)** | **$116.52** |
| Answer gate: dev GPT checks (OpenAI API through the Codex CLI, estimated from the token counts) | about $60 |

The retrieval-only sweep, the comparison with MPEA, the MPEA funnel and every test of the code cost nothing.

## 13. Limitations

- **Small sample.** 19 gold papers: 6 for dev and 13 for test. Intervals are wide, and section 5 shows how far a
  dev result can move.
- **Partial gold location.** hit@k exists only where the gold chunk can be located (81 of 175 answerable test
  questions). value@k covers everything, but it can count a coincidental number.
- **No second test set for the main results.** The silver test2 split stopped at its quality gate (section 8), and the
  answer gate stopped after the dev papers (section 10). MPEA's own labels for new papers stopped at a free check (section
  9). So every test number of sections 4 to 15 rests on the 13 LitXBench test papers. Only sections 16 and 17 were
  tested on other papers, with weaker labels.
- **One domain.** High-entropy alloys from one benchmark.
- **One answer model.** Claude Opus 5.5 at effort low; other models may abstain less and guess more.
- **Interval coverage.** With 13 clusters, the bootstrap covers about 91 % for a nominal 95 %.
- **The question check is an LLM's.** It is independent of the wording model, but it is not an expert review.
- **One test question has two valid readings.** q0267 accepts only one of two grain sizes the paper reports for
  the same treatment, which costs some rows about 0.6 points (section 7).

## 14. What I would try next

- **Quote questions (83.9 % with v2-best).** Sentence entries did not help (section 6), because they push tables
  down; re-ranking prose chunks only, with tables passed through, is the next idea to try.
- **The agent with v2 retrieval.** Plus an explicit "abstain unless a chunk states the value" check, to stop the
  made-up answers.
- **A table-aware reranker.** Or rerank only text chunks and pass tables through (the quote-question idea above).
- **A larger corpus.** Done since: section 15.
- **The table inside the right paper.** In section 16 most questions that stay "not found" have the right paper among the
  chunks and not the right table. A second search inside the papers already found is the next idea to try.
- **A cheaper, better-taught answer gate.** Run the checks through an API that caches the paper text (one paper,
  many questions), and tell the judge this project's question conventions ("23 °C" means room temperature); then the
  answer gate of section 10 could run on the test papers for a fraction of its cost. On dev, the judge's sibling flag
  alone did better than the whole judge, so a pre-registered test of that simpler gate is the first run to try.

## 15. A corpus about 9 times larger

Added 2026-12-16, after the sections above. 1,468 papers instead of 169, the same questions, 47,500 chunks with
contexts. Each part has its own note:

| Part | What came out | Note |
| --- | --- | --- |
| Corpus size, dev, search only | Hybrid hit@10 76.8 to 70.7; most misses have the right paper and the wrong chunk | [plan and results](EXPLORATORY-corpus-scale.md) |
| Paper-first search, dev | The main row failed its rule; one table decides the other | [plan and results](EXPLORATORY-paper-first.md) |
| Search on test, pre-registered | Contexts still help: value@ctx 64.0 to 82.9, +18.9 [+2.5, +37.8], clear | [plan](PREREGISTRATION-corpus-scale-test.md), [results](RESULTS-corpus-scale.md) |
| Answers on test, pre-registered | 82.3 with 10 chunks, 90.9 with 20, against 91.4 in the 169-paper corpus | [plan](PREREGISTRATION-corpus-scale-answers.md), [results](RESULTS-corpus-scale-answers.md) |

Cost: $18.49 for the contexts and $19.12 for the answers.

A free check for the answer run also looked at the 169-paper corpus. For 5 of the 175 answerable test questions a second
paper there gives another value for the same alloy and property. The hybrid + contexts row answered all 5 with the gold
value.

## 16. A second try after "not found", on new papers

Added 2026-12-16. On the saved answers of section 15, asking again with 20 chunks only after "not found" did as well as
always passing 20 (90.9 %) for less ($9.47 against $12.41). That was seen after the results were known. So the rule was
pre-registered and run once on 21 papers outside LitXBench: 177 answerable and 20 unanswerable questions, 1,446 papers.

| | 10 chunks | 10, then 20 after "not found" |
| --- | --- | --- |
| Accuracy | 64.4 | 78.5 |
| Right, of the answers given | 99.1 (114 of 115) | 99.3 (139 of 140) |
| value@ctx | 67.2 | 80.8 |
| Made-up answers (20 unanswerable) | 0 | 0 |
| Cost | $6.95 | $12.46 |

- **Clear: +14.1 points [+6.5, +21.5]**, and +14.9 without the 9 questions on oxidation. All 25 values that the second
  try brought are right.
- **No claim against always passing 20 chunks.** That row was not run. With 82 of 197 questions asked twice, the rule saves
  little or nothing.
- **The labels are weaker than LitXBench's.** 98 questions on 12 papers come from datasets made by hand, 21 on 4 papers
  from one that was extracted by machine and then corrected by hand, and 58 on 5 papers from two that do not say. On the 12
  hand-labelled papers alone the result is 72.4 to 88.8, +16.3 [+7.2, +28.2].
- **It is an option, off by default:** `run_slice --retry-k 20` (added 2026-12-17). With the saved answers it gives the same
  82 second tries, 78.5 % and $12.46.

Cost: $13.84 with contexts, wording and smoke runs. [Plan](PREREGISTRATION-retry-not-found.md),
[results](RESULTS-retry-not-found.md).

## 17. Alloy names written with an x

Added 2026-12-17. Many papers write AlxCoCrFeNi once and then use short labels, so a question about Al0.3CoCrFeNi shares no
name with them. `family_names.py` makes BM25 read such names. It was built on 27 practice papers (the 6 dev papers and the 21
of section 16) and then tested in two steps, each with a plan committed before: the search on 12 new papers with such a name
in the title, and the answers on those 12 and 10 more.

| 10 chunks | Papers | Questions | Without | With | Difference |
| --- | --- | --- | --- | --- | --- |
| Search test, hit@ctx | 12 | 114 | 71.1 | 96.5 | +25.4 [+3.8, +50.9] |
| **Answer test, accuracy** | 22 | 241 | 77.2 | **90.9** | +13.7 [+3.4, +25.7] |
| Answer test, accuracy with a second try | 22 | 241 | 84.2 | 93.4 | +9.1 [+2.4, +16.5] |

- **Both tests are clear, and every harm rule held.** No wrong value in either row, none made up for 44 questions without an
  answer, and no answer changed on 43 questions of other papers (29 of them have no right answer in either row).
- The gain comes from 7 of the 22 papers. Neither the 12 known nor the 10 new papers are clear alone.
- Accuracy with the switch is below the 93 to 98 % that the plan expected.
- A person checked 44 of the 241 values, two of each paper, against the publishers' PDFs, and all match. The model gave a value
  for 226 of the 241 questions, and each one equals ours.
- **It is an option, off by default:** `run_slice --family-names`, for hybrid search with contexts and 10 chunks. With 20 chunks
  for every question the search test lost 3 of 145 questions of other papers.
- **Together with the second try no harm was found.** The last row gave a second try to questions with an answer only. Asked
  again with 20 chunks, the 44 questions without an answer got no value, and 29 of other papers got 5, all right. With 0 of 44
  a rate of made-up values up to about 7 % is still possible ([plan](PLAN-second-try-harm.md),
  [results](RESULTS-second-try-harm.md)).

Cost: the search test $0, the answer test $26.35 with contexts and smoke run, the harm test $4.35. [Search plan](PLAN-family-names.md) and
[results](RESULTS-family-names.md), [answer plan](PLAN-family-names-answers.md) and [results](RESULTS-family-names-answers.md).
