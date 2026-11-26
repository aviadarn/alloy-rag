"""The silver pipeline: new gold-style papers whose ground truth is written by Claude and then checked.

The labels come from a model, not from experts, so they are called "silver", and the questions made from them form
their own split, `test2`, whose numbers are always kept apart from the LitXBench numbers.

The pipeline has five steps. Each step is its own command, writes its own file under `data-v2/silver/`, and skips
the papers it has already finished when it runs again.

1. `score` keeps only good candidate papers. Free rules come first (length, at least one table, not a review, no
   alloy that a gold paper already studies), then Claude Haiku scores each paper from 0 to 10, and a candidate must
   score at least as well as the weakest of the 19 gold papers.
2. `extract` asks Claude Opus to write the paper's ground truth in the small JSON format of `schema.py`. The model
   calls a validator tool, fixes every error it reports, and then submits. It runs on the 19 gold papers first, and
   the candidates are only run when its precision on them is at least 0.80.
3. `questions` turns the silver ground truth into questions with the same code as the old questions, and puts them
   in the `test2` split.
4. `check` asks GPT-6.2-Astra, through the Codex CLI, to answer each question from the paper alone, without seeing
   the silver value. A question passes when that independent answer matches the silver value (or is "not found"
   for an unanswerable question), and a paper passes when at least 80 % of its questions pass.
5. `promote` adds the papers that passed to a new copy of the corpus in `data-v2`, built again from the untouched
   `data/` folder every time it runs, and drops distractors that mention a new silver alloy too often.
"""
