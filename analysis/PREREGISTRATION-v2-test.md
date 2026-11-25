# Pre-registration: retrieval v2 "best" on the test split (one run)

Written 2026-11-25, before any paid v2 answer run on dev or test.

## The system
run_slice --retriever v2 --v2 "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1" --contexts /Users/aviad/Documents/alloy-rag/data/cache/contexts/claude-haiku-5-5-eb895bc560dee699.jsonl --chunking section --device mps
k = 10
The answer step is the same as in the main rows: claude-opus-5-5, effort low.

## How it was chosen
From the retrieval-only dev sweep (runs/sweep-dev; plan in analysis/EXPLORATORY-retrieval-v2.md). It keeps the three
switches that improved hit@ctx on dev without losing a single question: bge-large, neighbour chunks, and query
expansion. It leaves out the rerankers, fixed slots, contexts in BM25 only, and table-row chunks. The choice was made
on dev, so dev numbers for this system are optimistic.

## The comparison
test-v2-best (B) minus test-hybrid-ctx (A) on the same 190 headline questions. Paired paper-level bootstrap,
B = 2000, seed 0. A/A guard: test-hybrid vs test-hybrid-aa (gap 0.6 pp on accuracy). Primary metric: accuracy. The
verdict rule is the one in analysis/PREREGISTRATION.md. Secondary and descriptive only: hit@10, value@10,
wrong_state_rate, abstention_accuracy, citation_ok_rate, cost, and tokens per question.

## What we expect, written down first
The test ceiling is tight: test-hybrid-ctx scored 91.4 %, the whole-paper row 96.6 %. With 13 test papers, a clear
difference in accuracy is unlikely. "No clear difference" is a valid result and will be reported as it is.

## Rules
- One run. No second test run, and no change of settings after the test numbers are seen.
- A technical failure (API error, crash) may be resumed with the same settings and code.
- Any code change after this commit voids the comparison, and must be reported if it happens.

## Disclosures
- The test results of the other rows were already seen when this was written; they were run on 2026-11-24.
  The v2 settings were chosen from dev numbers only.
- test-hybrid-ctx used bge-small on CPU; v2 uses bge-large on mps.
- Neighbour chunks send about 50 % more text to the answer model, so the cost per question is higher.
