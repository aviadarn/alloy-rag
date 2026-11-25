# Pre-registration of the test-set analysis

Written on 2026-11-24, before any run on the test split. The git commit that adds this file is the timestamp.

## What has been looked at so far

- Dev split only: 6 papers and 130 questions. Search-only runs, plus paid answer runs for closed-book, BM25, dense and hybrid.
- No test-split question has been sent to any answer model.

## Primary metric

**Accuracy** on answerable, non-figure-only test questions. Accuracy means the answer value matches the expert value after unit conversion: within ±0.5% for EXACT gold values and ±2% for APPROXIMATE ones.

## Primary comparisons

These are the only headline verdicts. Each uses a paired, paper-level cluster bootstrap with B = 2000, a 95% percentile interval and an A/A noise guard.

1. **hybrid vs BM25**: does hybrid search help?
2. **contextual hybrid vs hybrid**: does an LLM-written chunk context, written by claude-haiku-5-5, help?
3. **section-aware vs fixed-window chunking**, both with hybrid search: does keeping tables whole help?

A comparison is called a "clear difference" only if its interval excludes 0 **and** the size of the difference is larger than the A/A gap for accuracy.

## Exploratory (no headline claims)

- Weighted hybrid with dense weight 3. This weight was chosen on dev, where its gain came from one table, so overfitting is expected.
- Dense on its own, and closed-book (the memorization check).
- Reference rows: the oracle (the located gold chunk is given directly) and the whole paper in the prompt.
- All secondary metrics: hit@k, value@k, wrong_state_rate, citation_ok_rate and abstention_accuracy.

## Fixed settings

- Answer model: claude-opus-5-5, effort low, k = 10. Section chunks are at most 400 tokens, and every chunk carries a title and section header.
- One A/A pair: the hybrid row run twice on test.

## Known limitation

With 13 test papers, percentile cluster-bootstrap intervals run narrow. A simulation with dev-like paper sizes gave about 91% coverage for a nominal 95% interval. This is disclosed rather than corrected.
