# Exploratory plan: does search hold up in a larger corpus? (dev only)

Written 2026-12-15, before any number of this curve existed. Every row is exploratory and dev-only. Nothing is
computed on the test split, and there is no API call.

## Why
Every result so far searches 169 papers (19 gold + 150 distractors). Search is the part that fails, so the fair
question is how much harder it gets with about 10 times more papers.

## The corpus (`data-big/`, local only)
- Candidates: the 450 of `data/distractors.csv`, then every other open paper that the same query finds today (the
  `strict` pool), then every other one that the query finds without its hardness / yield strength / tensile clause
  (the `broad` pool). On 2026-12-15 the two searches matched 1,068 and 1,663 papers.
- Text source: the published 150 distractors keep their cached Europe PMC text. Europe PMC answered too slowly on
  2026-12-15 (11 to 34 seconds per paper, some 503 errors), so the added papers come from NCBI's bulk copy of the
  same open-access articles (`pmc-oa-opendata`), and from Europe PMC when they are not there. On the 192 papers with
  both copies, 91 convert to the same text. The others differ in about 1 % of the words: the bulk copy adds
  displayed equations, has no `Keywords:` line and places some figure captions elsewhere.
- The same conversion, length rule and collision rule (a gold alloy named at least 5 times) as `build-data`.
- The 150 distractors of the published runs are in every corpus, with the same text.

## The curve
- Sizes in papers, gold included: 169 (the published corpus), 500, 1,000 and all.
- At 500 and 1,000 the added papers are a random draw from the two pools together, in 5 seeded shuffles (seeds 0 to
  4). The 500 papers of a seed are part of its 1,000.
- One more point, `strict`: the 169 papers plus the whole strict pool. The broad pool holds papers on other subjects,
  such as catalysis, which may be easier to tell apart, so this point shows how much of the curve comes from them.

## The rows
BM25, dense (bge-small), hybrid (the two fused), and hybrid-large (bge-large in place of bge-small). k = 10, section
chunks, device mps. **No chunk contexts anywhere**: they exist for the first 169 papers only, so using them would
mark the gold chunks. Whether contexts keep their gain in the large corpus is not answered here.

## Metrics
hit@10 and value@10 as in sweep_metrics.py (99 and 111 dev questions). Also hit@100, which shows whether a missed
gold chunk is still within reach of a reranker, and the share of questions with any chunk of the gold paper in the
top 10. Each full-corpus and strict point is compared with the 169-paper point by the paired paper-level bootstrap
(B = 2000, seed 0).

## Check before any point is read
The 169-paper hybrid must give the published dev numbers: hit@10 76.8 % and value@10 75.7 %. If not, stop.

A second check, on the text source: the 169-paper corpus is built once more with the bulk text for its 150 distractors.
Its hybrid hit@10 must be within 2 questions of 99 of the published text's. If not, the added papers are not comparable
and are fetched from Europe PMC instead.

## Expected, written down first
Hybrid falls by 5 to 15 points of hit@10 from 169 papers to all. Dense falls more than BM25, because the questions
name an exact alloy formula, which BM25 matches as one token.

## What it decides
Nothing by itself. It is shown before any money is spent on contexts for the new papers, and a test run needs its own
pre-registration.

## Result (2026-12-15)
The build kept 1,458 of 1,662 candidates: 150 published, 757 more from the strict query and 551 from the broad one.
162 were dropped as collisions, 24 as too short, 10 as corrections and 8 as the gold papers themselves; no fetch
failed. With the 19 gold papers that is 1,477 papers and 49,291 chunks, against 169 and 5,121.

Both checks passed. The 169-paper hybrid gives 76.8 % and 75.7 %. With the bulk text for its 150 distractors, no dev
question changes its hit@10 in any of the three rows.

| hit@10 on dev | 169 papers | 500 (5 draws) | 1,000 (5 draws) | 1,477 | Change, 169 to 1,477 [95 % CI] |
| --- | --- | --- | --- | --- | --- |
| BM25 | 43.4 | 41.4 | 38.6 | 37.4 | -6.1 [-9.3, +0.0] |
| Dense (bge-small) | 69.7 | 57.0 | 51.1 | 48.5 | -21.2 [-33.3, -5.6] |
| Hybrid | 76.8 | 72.7 | 71.7 | 70.7 | -6.1 [-14.3, +0.0] |
| Hybrid-large (bge-large) | 78.8 | 77.2 | 77.2 | 77.8 | -1.0 [-4.8, +0.0] |

Hybrid-large has no published 169-paper number without contexts, so only the other three rows were checked.

- **Verdicts** (an interval that excludes 0 is clear): dense hit@10 falls clearly. Hybrid and BM25 hit@10 do not, as
  their intervals touch 0. Hybrid value@10 falls clearly, from 75.7 % to 68.5 % (-7.2 [-13.9, -0.9]).
- **Deeper in the list:** hybrid hit@100 falls from 96.0 % to 92.9 %, so a reranker over the top 100 could still reach
  most missed chunks. The gold paper is in the top 10 for 99.1 % of the answerable questions before and 96.4 % after.
- BM25, dense and the hybrid win no question in the full corpus. The hybrid loses 6 of 99. Hybrid-large wins 1 and
  loses 2, and its value@10 goes from 75.7 % to 74.8 %.
- The strict pool alone gives the same hit@10 as the full corpus in all four rows, so the 551 broad papers changed
  no hit@10. They moved other metrics slightly (hybrid: gold paper in the top 10, 97.3 % to 96.4 %).
- Both expectations held: hybrid fell by 5 to 15 points, and dense fell more than BM25.

### After the run (not planned; analysis/corpus_scale_checks.py)
- **Right paper, wrong chunk.** In the full corpus the hybrid misses 29 of the 99 located gold chunks, and for 25 of
  them the gold paper is in the top 10 with other chunks. 17 of the 29 ask about one paper's tables, which the
  169-paper hybrid misses too. The gold paper has the most chunks in the top 10 for 97 of the 111 answerable
  questions, and is one of the two papers with the most for 101.
- **What was lost.** 4 of the 6 lost questions ask about Q235, a common steel, as the uncoated substrate. Of the 32
  chunks that are new in their top 10, 13 come from papers that name Q235. So a part of the loss is other papers on
  the same material, not the size of the corpus as such.

- **One paper left out at a time** (169 to 1,477 papers, hit@10): dense falls by 11.9 to 24.4 points whichever paper
  is left out. Hybrid falls by 1.4 to 9.0: without the paper with the Q235 questions it loses 1.4 points. The hybrid
  also misses all 17 questions about one table at both sizes, so its curve can only move on the other 82.

- **The larger embedder holds up better, through one paper.** In the full corpus hybrid-large finds 77.8 % against
  70.7 % for the hybrid (8 won, 1 lost). Without the paper with the Q235 questions the two are equal (0.0 points). It
  finds none of the 17 questions about the one table either.

### Limits
- The collision rule removed the 162 papers that name a gold alloy at least 5 times, because such a paper could give a
  second right answer. A real collection keeps them, so it is harder than this one.
- Papers that name a gold alloy 1 to 4 times stay. 92 of the 130 dev questions now have an alloy that a kept
  distractor names, against 36 with the published 150 (CrCoNi in 76 papers, Q235 in 33). Before any paid answer run
  on this corpus, those papers must be checked for a second valid answer.
- 6 dev papers are few: one paper decides most of each number.
- The added candidates have no licence recorded (the light search records lack it). It must be filled in from the
  papers' XML before the list is published.
