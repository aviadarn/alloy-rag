# alloy-rag: measuring a RAG system on materials-science papers

A question-answering system over high-entropy-alloy papers, and an evaluation that says how well it works, where
it breaks, and which of its gains are real. The questions come from expert annotations (LitXBench), not from an
LLM, and every test accuracy has a paper-level confidence interval. Two later tests use other papers: 21 with labels
from five open datasets, and 22 whose values Claude read.

**In one line:** search is the bottleneck. Given the right passage, the model answers 93.8-100 % of questions
correctly. A short LLM-written context sentence per chunk raised test accuracy from 74 % to 91 %, the largest gain
measured, although by the pre-registered rule it is not a clear one (its interval touches 0). With about 9 times more
papers to search, accuracy fell from 91 % to 82 %, and passing 20 chunks instead of 10 brought it back to 91 %. On 21 new
papers, asking again with 20 chunks only after "not found" raised accuracy from 64 % to 79 %, a clear gain. On 22 papers
that write alloy names with an x, such as AlxCoCrFeNi, teaching the search to read such names raised it from 77 % to
91 %, also a clear gain.

The whole project in the order it was done, with every number: [analysis/RESULTS.md](analysis/RESULTS.md).

## What I did, step by step

1. **Built the benchmark.** 19 expert-annotated LitXBench papers and 150 open-access distractors became one
   corpus, and the 403 expert rows became 321 questions, split by paper into dev (6 papers) and test (13 papers).
2. **Ran the system rows on dev.** BM25, dense, hybrid, chunk contexts, fixed windows, a dense weight of 3, an
   agent, and the reference rows (closed book, oracle, whole paper).
3. **Pre-registered the test analysis, then ran test.** Contexts scored 91.4 %, and no pre-registered comparison
   was a clear accuracy win.
4. **Checked what carried over.** Four dev findings did not hold on test.
5. **Tried retrieval v2.** A free sweep of six retrieval ideas on dev, then one pre-registered test run: +1.7
   points, no clear difference.
6. **Checked the questions.** GPT-6.2-Astra confirmed the gold value of 50 of 50 random questions.
7. **Tried to grow the test set.** Before labelling new papers, an LLM labelled the 19 gold papers as a gate. On
   the 13 test papers, 69 % of its rows matched LitXBench's, under a bar of 80 % set in advance, so no new paper was
   labelled.
8. **Asked how strict that bar was.** An independent hand-curated dataset (MPEA) matches 70 % of the same rows,
   mostly because the two annotate different values; where both annotate the same value, they agree 95 % of the time.
9. **Tried a second gate that checks each answer.** GPT checked the answers on the 6 dev papers: 54 of 131 questions
   survived, 37 of the 41 that could be compared agreed with LitXBench (0.90), and the checks cost about $10 per
   paper, so it stopped before the test papers.
10. **Tried human labels for new papers.** MPEA's own rows for 247 papers outside LitXBench: most are paywalled,
    and about half of MPEA's values on the free ones are not written in the text, so 2 papers and 14 questions
    survived the free checks, against a bar of 10 and 100 (corrected; the first count was 5 and 47). Stopped at $0.
11. **Searched a corpus about 9 times larger.** 1,468 papers instead of 169, with two pre-registered test runs, one of
    the search and one of the answers.
12. **Tested a second try on new papers.** Ask with 10 chunks, and again with 20 only after "not found". One
    pre-registered run on 21 papers outside LitXBench: 64.4 % to 78.5 %, a clear gain without a new wrong value.
13. **Taught the search to read alloy names with an x.** Built on 27 practice papers, then tested twice with plans committed
    before: the search on 12 new papers, and the answers on those 12 and 10 more. 77.2 % to 90.9 %, a clear gain without
    a wrong value.

## Results on the test split

190 questions from 13 papers, searched among 169 papers (19 gold + 150 distractors). Every system choice was made
on dev, and the analysis was pre-registered before the first test run
([analysis/PREREGISTRATION.md](analysis/PREREGISTRATION.md)). Answer model: Claude Opus 5.5, effort low, k = 10.

| System | Accuracy [95 % CI] | hit@10 | value@10 | Cost |
| --- | --- | --- | --- | --- |
| Closed book (no search) | 9.7 % [0.0, 21.3] | - | - | $0.87 |
| BM25 | 76.6 % [56.3, 92.8] | 81.5 % | 79.4 % | $6.30 |
| Dense (bge-small) | 61.1 % [41.4, 79.7] | 45.7 % | 64.0 % | $5.78 |
| Hybrid (BM25 + dense, RRF) | 74.3 % [49.7, 94.0] | 75.3 % | 77.7 % | $6.17 |
| Hybrid, run again (A/A) | 74.9 % [50.4, 94.4] | 75.3 % | 77.7 % | $6.17 |
| Hybrid, fixed 300-token windows | 79.4 % [61.5, 90.5] | n/a ¹ | 81.7 % | $6.13 |
| **Hybrid + chunk contexts** | **91.4 %** [76.8, 97.4] | 92.6 % | 93.1 % | $6.79 |
| Agent (Opus searches up to 5 times) ² | 93.1 % [83.3, 98.1] | 54.3 % ³ | 93.1 % | $7.28 |
| v2: bge-large + neighbours + query expansion ² | 93.1 % [80.0, 98.5] | 95.1 % | 94.9 % | $9.53 |
| Reference: whole gold paper in the prompt | 96.6 % [85.4, 100.0] | - | - | $2.08 |
| Reference: oracle (gold chunk given, 81 questions) | 93.8 % [71.9, 100.0] | - | - | $0.52 |

- **Accuracy:** the answer matches the expert value after unit conversion, within ±0.5 % (EXACT) or ±2 %
  (APPROX). It is measured over the 175 answerable questions. The 15 unanswerable ones are scored apart, as
  abstention accuracy: there, the right answer is "not found".
- **hit@10:** the located gold chunk is in the top 10. It covers the 81 test questions whose gold chunk could be
  located. **value@10:** a top-10 chunk from the gold paper writes the gold value. It covers all 175 answerable
  questions.
- **95 % CI:** paper-level cluster bootstrap, B = 2000. Thirteen papers give wide intervals.
- **A/A:** the same row run twice, to see how much a rerun alone moves the numbers.
- **RRF:** reciprocal rank fusion, which merges the BM25 and dense rankings into one.
- ¹ Fixed windows rarely contain a whole located chunk, so hit@10 is not comparable; use value@10.
- ² Exploratory rows, added after the main pre-registration. The v2 row has its own pre-registration (below).
- ³ The agent's hit@10 reads the first 10 chunks of all its searches together, so it is not comparable.

## What I learned

1. **Search is the bottleneck, not reading.** With the right chunk in hand (oracle), the model answers 93.8-100 %
   correctly. In the hybrid + contexts row, 13 of the 15 failures are "the model gave up because the gold chunk was
   never retrieved". It never made up a value.
2. **Chunk contexts are the biggest single gain.** One short sentence per chunk, written once by Claude Haiku 5.5
   for $1.96, lifts accuracy from 74.3 % to 91.4 % and hit@10 by 17 points. It fixed 25 questions that hybrid
   search missed. By the pre-registered rule the accuracy gain is not clear (its interval touches 0); the hit@10
   gain, a secondary metric, clears 0.
3. **The fusion weight overfits easily.** Dense weight 3 looked fine on dev and is clearly worse on test
   (-5.7 points [-10.7, -2.0]).
4. **On dev, a reranker hurt tables.** bge-reranker-base cut hit@10 by 9-11 points on dev, and 13 of its 14 losses
   were table questions: a cross-encoder trained on web prose pushes tables down. It was not run on test.
5. **The whole gold paper is a ceiling, not a rival to search.** Given the right paper in full, the model scores
   96.6 % for $2.08, thanks to prompt caching. That row is told which paper to read, so the search rows measure how
   well a system finds it among 169 papers.
6. **Four dev findings did not hold on test.** For example, fixed windows cost 21 points on dev but did not differ on
   test, and v2 gained 7 points on dev but 1.7 on test. With 6 dev papers, a single paper can move a result, which
   is why the test analysis was pre-registered.
7. **Measure a labeller against the annotations, and know what they cover.** LLM-written labels matched 69 % of
   LitXBench's rows on the 13 test papers, under a bar of 80 %. An independent hand-curated dataset (MPEA) matches
   70 % on a looser rule, mostly because the two annotate different values; where both annotate the same alloy and
   property, they agree on 108 of 114 values, and on that rule the LLM matches 87 %. So the bar measured agreement
   with one annotation set's coverage and conventions as much as correctness. (The LLM was taught LitXBench's
   property list on the dev papers and may have seen its annotations in training.)
8. **Checking an answer can cost more than writing it.** On dev, a second gate that had GPT check every answer
   raised the agreement of the kept answers with LitXBench from 0.78 to 0.90, but kept only 41 % of the questions
   and cost about 40 times as much as the labelling, because each check read the whole paper and nothing was
   cached.

## Pre-registered verdicts

A difference is "clear" only if its 95 % interval excludes 0 and it is larger than the A/A gap (0.6 points).

| Comparison (accuracy, test) | B - A | 95 % CI | Verdict |
| --- | --- | --- | --- |
| Hybrid vs BM25 | -2.3 | [-10.5, +7.2] | no clear difference |
| Hybrid + contexts vs hybrid | +17.1 | [+0.0, +38.1] | no clear difference (the interval touches 0; the secondary hit@10, +17.3, clears 0) |
| Section chunks vs fixed windows | -5.1 | [-29.6, +20.5] | no clear difference |
| v2 vs hybrid + contexts (separate pre-registration) | +1.7 | [+0.0, +5.8] | no clear difference |

None of the four is a clear win in accuracy. The contexts result is the strongest: it stays positive whichever
single paper is left out (+3.7 to +22.1 points), and its retrieval gain clears 0.

## The v2 experiment

After the main test runs, I tried six retrieval ideas from recent RAG practice, each as an on/off switch, measured
first with retrieval-only metrics on dev (no API cost). hit@ctx is hit@k over every chunk the answer model would
see, neighbours included:

| Switch (dev, retrieval only) | hit@ctx | vs hybrid + contexts, 90.9 % (questions won/lost) |
| --- | --- | --- |
| bge-large instead of bge-small | 96.0 % | +5.1 (5/0) |
| Neighbour chunks (±1 around the top 5) | 97.0 % | +6.1 (6/0) |
| Control: simply k = 20 | 94.9 % | +4.0 (4/0) |
| Abbreviation and alias query expansion | 92.9 % | +2.0 (2/0) |
| One extra index entry per table row | 91.9 % | +1.0 (2/1) |
| Contexts in BM25 only | 88.9 % | -2.0 (0/2) |
| bge-base instead of bge-small | 85.9 % | -5.1 (2/7) |
| Cross-encoder rerank | 79.8-81.8 % | -9 to -11 |
| Fixed slots per retriever | 60.6 % | -30.3 (0/30) |

The three switches that won without a loss were combined, pre-registered
([analysis/PREREGISTRATION-v2-test.md](analysis/PREREGISTRATION-v2-test.md)) and run once on test. Result: +1.7
points [+0.0, +5.8], no clear difference, as the pre-registration expected. It finds more gold chunks (hit@10
95.1 % against 92.6 %) and fails 13 questions instead of 15. But it costs 40 % more, and it made up one answer to
an unanswerable question, which the baseline never did. A later switch that indexed each sentence holding a number,
to help values quoted in running text, won one such question on dev but pushed tables down, so it was not run on
test ([details](analysis/RESULTS.md#sentence-entries-for-values-quoted-in-prose-dev-only)).

## A corpus about 9 times larger

The same 190 test questions, searched among 1,468 papers (the 169 above plus 1,299 open-access papers from Europe PMC).
The new chunks got contexts from the same model and prompt ($18.49). Hybrid search with contexts, the same answer step:

| Papers | Chunks passed on | value@ctx | Accuracy [95 % CI] | Cost |
| --- | --- | --- | --- | --- |
| 169 (the row above) | 10 | 93.1 % | 91.4 % [76.8, 97.4] | $6.79 |
| 1,468 | 10 | 82.9 % | 82.3 % [65.4, 92.4] | $6.50 |
| 1,468 | 20 | 92.6 % | **90.9 %** [74.5, 97.2] | $12.41 |

value@ctx is value@k over every chunk the answer model sees. The rule for "clear" is stricter here: the interval
excludes 0, **and** the difference keeps its sign whichever single paper is left out.

| Comparison | B - A | 95 % CI | Verdict |
| --- | --- | --- | --- |
| **Search, primary:** contexts vs none, 1,468 papers (value@ctx 64.0 % to 82.9 %) | +18.9 | [+2.5, +37.8] | clear |
| **Answers, primary:** 20 chunks vs 10, 1,468 papers | +8.6 | [+1.1, +17.4] | clear ¹ |
| Answers: 169 papers vs 1,468, 10 chunks | -9.1 | [-19.8, -1.7] | clear ¹ |
| Answers: 169 papers with 10 chunks vs 1,468 with 20 | -0.6 | [-4.1, +2.1] | no clear difference |

- ¹ **At the edge.** For 12 questions another paper gives a different value for the same alloy and property. Without
  them both differences are still 8.6 points, but their intervals then touch 0, so neither is clear.
- **More papers mostly cause "not found", not wrong values.** With 20 chunks, 14 of the 16 failures are "not found", and
  no row made up an answer to an unanswerable question.
- **A new paper did mislead the model on two questions.** It gives the theoretical density of two alloys as their
  density, and the model repeated it.
- The last comparison gives the larger corpus twice the text, so it shows what more text buys, not what size does.

The larger corpus leaves out papers that name a gold alloy 5 times or more, so it is easier than a real collection of
that size. Details: [search](analysis/RESULTS-corpus-scale.md) and [answers](analysis/RESULTS-corpus-scale-answers.md),
with their pre-registrations ([search](analysis/PREREGISTRATION-corpus-scale-test.md),
[answers](analysis/PREREGISTRATION-corpus-scale-answers.md)).

## A second try after "not found", on new papers

Most failures are "not found", and more chunks help. The rule tested here asks with 10 chunks, and asks again with 20 only
when the answer is "not found". The idea came from the saved answers of the 13 test papers, so it was tested once on **21
papers that played no part in finding it**: 177 answerable and 20 unanswerable questions, searched among 1,446 papers.

| | 10 chunks | 10, then 20 after "not found" |
| --- | --- | --- |
| Accuracy [95 % CI] | 64.4 % [47.1, 82.5] | **78.5 %** [64.4, 92.3] |
| Right, of the answers given | 99.1 % | 99.3 % |
| value@ctx | 67.2 % | 80.8 % |
| "Not found" although the paper has the answer | 35.0 % | 20.9 % |
| Made-up answers to the 20 unanswerable questions | 0 | 0 |
| Cost | $6.95 | $12.46 |

- **The gain is clear:** +14.1 points [+6.5, +21.5], by the stricter rule of the section above. Accuracy cannot fall here,
  because a second try only replaces "not found". So the plan also asked that at least 80 % of the new values be right.
  All 25 are.
- **It saves little or nothing against always passing 20 chunks** on these papers, because 82 of the 197 questions needed
  the second try. Always passing 20 would cost about $13, by an estimate. It was not run, so nothing is claimed against it.
- **These numbers cannot be compared with the tables above.** The papers and the questions differ, and 43 questions name
  the alloy in a form that its paper never writes.
- **The labels are weaker than LitXBench's.** They come from five open datasets. Two are made by hand (12 papers, 98
  questions), one is extracted by machine and then corrected by hand (4 papers, 21 questions), and two do not say (5
  papers, 58 questions). Claude Code read each value against its paper; no human expert did. On the 12 hand-labelled
  papers alone the gain is +16.3 points [+7.2, +28.2].
- **What still fails:** of the 37 questions left, the search finds the right paper for 35 and mostly misses the right
  table in it.

**To use it:** `--retry-k 20` with `--llm`. It is off by default, so the rows of the other tables stay as published. It was tested with
hybrid search, contexts and `--k 10`. Details: [plan](analysis/PREREGISTRATION-retry-not-found.md) and
[results](analysis/RESULTS-retry-not-found.md).

## Alloy names written with an x

Many papers name a family of alloys once, such as AlxCoCrFeNi, and then use short labels. A question about Al0.3CoCrFeNi
then shares no name with the paper. `--family-names` makes the BM25 half of the hybrid search read such names
([family_names.py](src/alloy_rag/family_names.py)). It was built on 27 practice papers and then tested on papers with such a
name in the title, with 10 chunks:

| | Papers | Questions | Without | With | Difference [95 % CI] |
| --- | --- | --- | --- | --- | --- |
| **Accuracy (decides on the gain)** | 22 | 241 | 77.2 % | **90.9 %** | +13.7 [+3.4, +25.7], clear |
| hit@ctx, the right passage is passed on (reported only) | 22 | 241 | 68.9 % | 89.2 % | +20.3 [+8.5, +35.2], clear |
| Accuracy with a second try after "not found" (reported only) | 22 | 241 | 84.2 % | 93.4 % | +9.1 [+2.4, +16.5] |
| Accuracy on other papers, where the passed chunks change (a harm rule: at most 3 right answers lost) | 10 | 43 | 32.6 % | 32.6 % | 0.0 |

- **No harm seen.** No answer gave a wrong value in either row, and none made up a value for 44 questions about alloys that
  were never made. On the other papers no answer changed, but 29 of those 43 questions have no right answer in either row.
- **The size of the gain is uncertain.** It comes from 7 of the 22 papers; 14 stayed the same and one lost 2 answers.
- **It is a gain for such papers only.** Few papers have such a name in the title: 58 of the 1,446 in the practice corpus.
- **A person checked 44 of the 241 values, and all match.** Claude read the values and wrote the questions. The owner of
  this repository then compared two values of each paper, picked at random, with pictures of the tables and sentences in
  the publishers' PDFs. With none wrong in 44, up to about 7 % could still be. Only Claude compared how the alloys were
  made and tested. The model gave a value for 226 of the 241 questions, and each one equals the one read before.

**When to use it:** with `--retriever hybrid`, `--contexts` and `--k 10`, the only setting that was tested for answers.
It is off by default, so every row above stays as published. With 20 chunks for every question the search lost 3 of 145
questions on other papers. Details: [plan](analysis/PLAN-family-names-answers.md) and
[results](analysis/RESULTS-family-names-answers.md) of the answer test, [results](analysis/RESULTS-family-names.md) of
the search test.

**Together with `--retry-k 20`** it gives the 93.4 % row. There only these 241 questions got a second try, so a further
test asked the other 73 that were "not found" again: 44 without an answer and 29 of other papers. **No harm was found:**
no made-up value, and all 5 new values were right (all from one paper). So both can be used together on papers with such
names. This rules out a common fault, not a rare one: making up a value in up to 7 % of such questions is still
possible. [Plan](analysis/PLAN-second-try-harm.md) and [results](analysis/RESULTS-second-try-harm.md).

## Growing the test set (stopped)

13 test papers give wide intervals, and LitXBench has no more papers. So the plan was a second test split (test2) of
new open-access papers with LLM-written labels, called **silver** labels. Before labelling any new paper, Claude
Opus 5.5 labelled the 19 gold papers, and at least 80 % of its rows had to match LitXBench's. Two tries stopped
(precision 0.37 over all 19 papers, then 0.69 on the 13 test papers), so test2 was not built. The MPEA dataset, which
annotates 18 of the 19 gold papers by hand for another purpose, then showed how strict that bar was:

| Against LitXBench's rows | What must agree | Match |
| --- | --- | --- |
| Silver extractor, 13 test papers (the gate) | Alloy, property, value, test temperature, process chain, statistic | 69 % (bar 80 %) |
| MPEA, an independent annotation, 12 test papers | Alloy, property, value and test temperature only | 70 % |
| Silver extractor, the same 12 test papers | Alloy, property, value and test temperature only | 87 % |

Most of MPEA's unmatched rows are values that LitXBench does not annotate; where both annotate the same alloy and
property, they agree on 108 of 114 values. So the bar measured agreement with one annotation set's coverage and
conventions as much as correctness. The stop stands, because the bar was set in advance. A second gate then checked
each answer against the paper instead: on the 6 dev papers it kept 54 of 131 questions, 37 of the 41 comparable ones
agreed with LitXBench (0.90, under its bar of 0.95), and the checks cost about $10 per paper, so it stopped before
the test papers ([details](analysis/RESULTS.md#8-growing-the-test-set-with-silver-papers),
[the answer gate](analysis/RESULTS.md#10-checking-answers-instead-of-conventions-stopped-after-the-dev-papers)).
Scored one by one after the stop, the checks mostly caught ambiguous questions, not wrong values: the judge's "sibling
value" flag carried the signal (AUC 0.87), and the blind re-answer carried none (0.51)
([after the stop](analysis/RESULTS.md#after-the-stop-which-check-carried-the-signal-exploratory-dev-only)).

Last, MPEA's own rows were tried as human labels for new papers. Of its 247 papers outside LitXBench, 71 % are
closed and none has an open full text on Europe PMC; 11 candidates could be obtained for free. On those, about half
of MPEA's values are not written in the text (most likely read off figures). An automatic check left 5 papers and 47
questions, and reading them one by one left 2 papers and 14 questions, against a bar of 10 papers and 100 questions set
in advance. It stopped there, at $0 ([the funnel](results/mpea-test-split-funnel.md)).

Later, four other open datasets and one MPEA paper gave the 21 papers of the section above.

## How it works

```
LitXBench (19 papers, 403 expert rows) ──► 321 questions (292 answerable, 29 unanswerable)
Europe PMC (150 open-access distractors) ─┐            split by paper: dev 6 papers / test 13 papers
19 gold papers ───────────────────────────┴─► 169 papers ─► 5,121 section chunks (tables kept whole)
                                                              │  + header [Paper | Section]
                                                              │  + one-sentence context (Claude Haiku 5.5)
question ─► BM25 + dense (bge) ─► RRF fusion ─► top 10 ─► Claude Opus 5.5 ─► {value, unit, cited chunk ids, not_found}
                                                                             ─► scorer (units, tolerance, states)
```

- **Questions.** Each comes from one expert-annotated measurement: an alloy, its full process history, the test
  conditions, a property, a value and a unit. Claude Opus 5.5 rewrote them into natural questions; automatic
  checks make sure each still names the exact alloy and process and never states the answer. The 29 unanswerable
  questions swap the property or shift the test temperature, so a correct system must abstain.
- **Distractors.** 150 open-access alloy papers from Europe PMC, converted to the same text format as the gold
  papers. A collision rule drops distractors that study a gold alloy, so the gold answer is almost always the only
  one: a later check found another value in a second paper for 5 of the 175 answerable test questions, and the hybrid +
  contexts row answered all 5 with the gold value.
- **Chunking.** Section-aware chunks of at most 400 tokens; a table stays whole with its caption.
- **Retrieval.** BM25 written from scratch with a tokenizer that keeps chemical formulas whole, dense retrieval
  with bge-small, and reciprocal rank fusion.
- **Answer.** Claude Opus 5.5 with structured output: one value with the paper's unit, the cited chunk ids, or
  `not_found`. Citations to chunks that were not retrieved are dropped.
- **Scorer.** Unit conversion (including reference electrodes for corrosion potentials), the tolerance by
  qualifier, and flags for the field's typical errors: `wrong_state` (a value of the same alloy in another
  processing state), answers taken from another paper, unit errors, and citations that do not hold the value.

## How the evaluation guards against fooling myself

- **Pre-registration.** The test analysis (metric, three comparisons, verdict rule) was committed before the first
  test run. The v2 test run has its own pre-registration, and a code guard refuses a test run whose settings do
  not match the committed file.
- **A/A run.** The hybrid row ran twice on test. Its accuracy gap (0.6 points) is the noise of one rerun, and a
  "clear" difference must be larger.
- **Paper-level intervals.** Questions from one paper are not independent, so the bootstrap resamples papers.
  With 13 papers, a simulation gave about 91 % coverage for a nominal 95 % interval; this is disclosed, not
  corrected.
- **Closed-book gate.** Without search the model scores 9.7 %, so the questions are not answerable from memory.
- **Reference rows.** The oracle (gold chunk given) and the whole paper set the ceiling for the answer step.
- **Error analysis.** Every failure gets exactly one type from an ordered rule list (`errors`), and `inspect`
  shows where the gold chunk ranked in BM25, dense and the fused list.
- **Question check.** 50 random questions were checked against their whole papers by GPT-6.2-Astra (OpenAI, max
  reasoning), a model family independent of the one that worded them. All 50 gold values were confirmed. 28 had
  wording issues that do not change the answer (most often "23 °C" printed for "room temperature"), and 3 could allow
  a second reading. Details in [analysis/RESULTS.md](analysis/RESULTS.md#7-checking-the-questions-50-random-questions).
- **A gate before any LLM label.** LLM-written labels had to match LitXBench on the gold papers before any new
  paper could be labelled, and the gate itself was then measured against an independent annotation (MPEA).

## Limitations

- 19 gold papers and 321 questions: intervals are wide, and dev results did not always carry over to test.
- The questions come from one benchmark of high-entropy alloys; other materials and paper styles may behave
  differently.
- hit@k needs a located gold chunk, which exists for 81 of 175 answerable test questions; value@k covers all of
  them but can count a coincidental number.
- The answer model is one model at one setting (Claude Opus 5.5, effort low).
- The question check used a strong LLM, not a human expert.
- Three tries to add more test papers stopped at their gates: two with LLM-written labels and one with MPEA's
  human labels. So every test number except those of the second try and of the names with an x rests on 13 papers, and
  those papers have now been used in several rounds.
- The second try was tested once, on 21 other papers with weaker labels than LitXBench's, and the names with an x on 22
  others, where a person checked 44 of the 241 values. Those papers are now used, too.

## Reproduce

Python 3.12+ and [uv](https://docs.astral.sh/uv/). Paper text is not in the repository: it is rebuilt from
LitXBench and Europe PMC.

```bash
uv sync
uv run alloy-rag build-data --distractors 150            # gold papers, ground truth, distractor corpus
uv run python -m alloy_rag.build_questions --seed 0      # questions (add --llm to reword them, about $1)
uv run python -m alloy_rag.contextualize --data data     # chunk contexts with Claude Haiku 5.5, about $2
uv run python -m alloy_rag.run_slice --data data --split test --retriever hybrid --llm \
    --contexts data/cache/contexts/<file>.jsonl --run-id test-hybrid-ctx
uv run python -m alloy_rag.score --run runs/test-hybrid-ctx --data data
uv run pytest -q                                          # 1547 tests, no network
```

The larger corpus (about $38 in all, hours of downloads and embeddings; the search database keeps growing, so a new
build will not hold exactly the same papers):

```bash
uv run python -m alloy_rag.corpus_scale build --big data-big                       # download and convert the papers
uv run python analysis/count_prompt_tokens.py --out data-big/token_counts.json     # free; finds the 9 papers left out
uv run python -m alloy_rag.big_contexts --big data-big --published data/cache/contexts/<file>.jsonl \
    --token-counts data-big/token_counts.json --out data-big/contexts.jsonl --budget-usd 20
uv run python -m alloy_rag.corpus_scale_test --prereg analysis/PREREGISTRATION-corpus-scale-test.md
uv run python -m alloy_rag.corpus_scale_answers run --prereg analysis/PREREGISTRATION-corpus-scale-answers.md
```

Every command, flag and cost is documented in [data/README.md](data/README.md), including the silver pipeline. The
numeric outputs behind this page are in [results/](results/).

## Repository map

| Path | What it holds |
| --- | --- |
| `src/alloy_rag/` | Data build, questions, chunking, retrieval (v1 and v2), answer step, agent, scorer, bootstrap, errors, inspect, sweep |
| `src/alloy_rag/silver/` | The silver pipeline: candidate pool, quality score, extraction, questions, the text, blind and judge checks, promote, the calibration and the answer gates, and the automated run. Both gates stopped it, so it produced no test2 files |
| `tests/` | 1547 tests with fake clients and fake encoders; no network |
| `analysis/` | The results notes, the pre-registrations, the exploratory plans (v2, sentence entries, the larger corpus, paper-first search and alloy names), the MPEA comparison script, and the answer-gate signals script |
| `results/` | Score tables, paired comparisons, A/A, error counts, sweep tables and the silver calibration reports (numbers only, no paper text) |
| `data/` | The data README, the ground-truth table, the distractor list and the LitXBench licence; paper text is rebuilt locally |
| `data/SCHEMA.md` | Every data and run file, field by field: what it holds, why it has this shape, and a real example |

## Credits

The gold papers and measurement annotations come from **LitXBench** (Chong & Colindres 2026, arXiv 2604.07649, MIT
licence). This project is independent and is not affiliated with or endorsed by Radical AI. Distractor papers are
open-access full texts from Europe PMC, each under its own licence (listed in `data/distractors.csv`). The second
human team in the comparison is the **MPEA dataset** (Borg et al. 2020, Scientific Data 7, 430, Apache-2.0),
downloaded locally and not committed.

I designed the evaluation and made the main decisions; the code was written with Claude Code as a pair programmer,
with a review on every change.

## License

The code and docs are under the MIT licence ([LICENSE](LICENSE)). The LitXBench annotations keep their own MIT
licence ([data/LICENSE-litxbench.txt](data/LICENSE-litxbench.txt)), and each distractor paper keeps its own licence.
