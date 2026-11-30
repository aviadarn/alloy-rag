# Exploratory plan: retrieval v2 (dev only)

Written on 2026-11-24, before any v2 number exists. The git commit that adds this file, alone, is the timestamp.

## Why

On dev, answer accuracy follows hit@10 almost exactly: hybrid has 74.8 % accuracy and 76.8 % hit@10, and hybrid with
contexts has 89.2 % and 90.9 %. hit@1 is only 10 to 17 %. So search can be improved, and measured, without any call to
the answer model. This plan tries six ideas from recent retrieval research, each one alone and all together.

## Rules

- Every v2 row is **exploratory and dev-only**. No v2 number is a headline claim.
- v2 never runs on the test split. `run_slice --retriever v2` and the sweep both refuse `--split test`. The test
  split stays frozen by analysis/PREREGISTRATION.md.
- The three ALL rows below are fixed here, before any result. They are not chosen from the results.
- Any later "best-of" combination is chosen by looking at dev numbers. It must be labelled
  **"tuned on dev, optimistic"** wherever it is reported.
- A winner can reach the test split only through a new pre-registered run, written down before that run.

## The six switches

Each switch has a default, and the defaults together are today's hybrid row with contexts (dev-hybrid-ctx).

| switch | values | default | what it changes |
|---|---|---|---|
| `embedder` | `small`, `base`, `large` | `small` | the dense model: BAAI/bge-{size}-en-v1.5, all with the same BGE query prefix |
| `context_in` | `both`, `bm25`, `none` | `both` | which index sees the LLM-written chunk context: both, BM25 only, or neither |
| `neighbours` | `0`, `1` | `0` | with 1, the chunk just before and just after each of the top 5 results is added (at most k + 10 chunks) |
| `fusion` | `rrf`, `slots`, `rerank_union`, `rerank_rrf` | `rrf` | how BM25 and dense are merged (see below) |
| `table_rows` | `0`, `1` | `0` | with 1, each data row of a table is also indexed as its own small entry; a hit on a row counts for its table |
| `query_expansion` | `0`, `1` | `0` | with 1, BM25 gets the question plus fixed materials-science abbreviations and alloy spellings |

Fusion values:

- `rrf`: reciprocal rank fusion as today (depth 100, k_rrf 60, weights 1 and 1).
- `slots`: BM25 #1, dense #1, BM25 #2, dense #2, and so on, skipping a chunk already taken, until k chunks.
- `rerank_union`: the union of the BM25 top 30 and the dense top 30, re-scored by bge-reranker-base.
- `rerank_rrf`: the RRF top 30, re-scored by bge-reranker-base (today's hybrid_rerank), for comparison.

The reranker and the answer model always see the full chunk text: header, context (when loaded) and body.

## The grid

k = 10 and section chunks for every row, except S3-ctrl. R0 and R1 are the two paid rows, and every S row is R1 plus
one switch.

| row | settings |
|---|---|
| R0 | context_in=none (today's dev-hybrid) |
| R1 | defaults (today's dev-hybrid-ctx) |
| S1a | embedder=base |
| S1b | embedder=large |
| S2 | context_in=bm25 |
| S3 | neighbours=1 |
| S3-ctrl | defaults with k = 20: as many chunks as S3 can give, with no neighbour rule |
| S4a | fusion=slots |
| S4b | fusion=rerank_union |
| S4c | fusion=rerank_rrf |
| S5 | table_rows=1 |
| S6 | query_expansion=1 |
| ALL-large | embedder=large, context_in=bm25, neighbours=1, fusion=rerank_union, table_rows=1, query_expansion=1 |
| ALL-base | ALL-large with embedder=base |
| ALL-free | ALL-large with context_in=none (no paid contexts at all) |

## Metrics

All of them are retrieval metrics, computed with the scorer's own rules: the gold chunks come from
`locate_gold_chunks`, hit@k uses the scorer's hit rule, and value@k uses its `_value_in_chunks`. Every dev question
is searched, but the metrics cover only the headline questions, exactly as the scorer does: figure-only questions
are left out, hit@k needs a located gold chunk, and value@k needs an answerable question.

- hit@1, hit@5, hit@10 and value@1, value@5, value@10.
- MRR of the first gold chunk, at depth 10 (a question with no gold chunk in the top 10 scores 0).
- hit@ctx and value@ctx: the same checks over the whole returned list. They differ from @10 only for S3, S3-ctrl
  and the ALL rows, which return more than 10 chunks.
- The mean number of chunks returned, and the mean number of index tokens (BM25 tokens of each chunk's full text),
  per question. They show how much more text a row hands to the answer model.
- Against R1 (and, for ALL-free, also against R0): the questions that hit@ctx wins and loses, by qid, and the
  paired paper-level bootstrap of the difference (B = 2000, seed 0).

Dev has only 6 papers, so the intervals are wide. A difference whose interval excludes 0 is still only a lead to test
in a new pre-registered run.

## Reproduction check

Before any new row is trusted, R0 and R1 must reproduce the retrieved chunk ids of the paid runs dev-hybrid and
dev-hybrid-ctx exactly, question by question, on the CPU with bge-small, and their hit@10 must be 0.7677 and 0.9091.

## Addendum (2026-11-30)
Every row of this plan stayed on dev. Afterwards, the best-of row (BEST) ran once on test under its own
pre-registration, analysis/PREREGISTRATION-v2-test.md, which is why "v2 never runs on the test split" above held
only for this plan's exploratory rows.
