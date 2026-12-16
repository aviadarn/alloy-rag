# Result files

The numeric outputs behind README.md and analysis/RESULTS.md, copied from the local `runs/` folders, which are not
committed because they hold the full answer records. These files hold numbers, question ids and short notes only, and
no paper text.

| Files | What they are |
| --- | --- |
| `test-compare.txt`, `dev-compare.txt`, `dev7-compare.txt`, `dev-agent-compare.txt` | Side-by-side tables of every row, with paper-level 95 % intervals (`score --compare --ci`) |
| `test-aa.txt` | The A/A noise check: the hybrid row run twice on test |
| `paired-*-vs-*.txt` | Paired comparisons, B minus A (`score --paired`, with `--aa` and leave-one-paper-out on test) |
| `<run>-score.txt` | One run's full metrics, by split and by source type (`score --run`) |
| `<run>-errors.txt`, `errors-compare-hybrid-ctx.txt` | Failure types per run, and how questions moved between types (`errors`) |
| `v2-sweep-dev.md`, `v2-sweep-dev-best.md` | The retrieval-only v2 sweeps on dev (`sweep`) |
| `question-check-gpt-6.2-astra.csv` | GPT-6.2-Astra's verdict on 50 random questions |
| `silver-calibration.md`, `silver-calibration-v1.md` | How well the silver extractor matches the LitXBench experts on the 19 gold papers (`silver.calibrate`): precision and recall, lenient and strict, the misses by field, and the failed papers. `silver-calibration.md` is v2, decided on the 13 test gold papers; `silver-calibration-v1.md` is the first try, decided on all 19. Both stopped the pipeline. Numbers and paper ids only |
| `silver-human-vs-human.txt` | The MPEA human team and the silver extractor v2, each against the LitXBench experts, on the 18 gold papers that MPEA also covers (`analysis/mpea_vs_litxbench.py`). Numbers and paper ids only |
| `sentences-sweep-dev.md` | The dev sweep of sentence entries (S7 and the BM25-only S7b), with the quote-question counts and the verdict (`sweep --grid sentences`) |
| `silver-answer-gate-dev.md` | The answer gate on the 6 dev gold papers (`silver.gate --report`): the questions each check removed, the kept ones, and how they compare with the experts. Numbers, qids and paper ids only |
| `silver-answer-gate-signals-dev.md` | Exploratory, chosen after the dev gate stopped: every dev gate question, kept or dropped, compared with the experts, and each check and judge flag scored as a confidence signal by its AUC, with four keep rules (`analysis/answer_gate_signals.py`). Numbers and qids only |
| `mpea-test-split-funnel.md` | MPEA's own rows as human labels for new papers: where the full text is free, which 11 papers could be obtained, and how many questions survive the free checks (2 papers and 14 questions after a correction, first counted as 5 and 47, against a bar of 10 and 100: stopped before any paid step). Numbers, DOIs and notes only |
| `test2-*.txt` | The same kinds of files as above, for the **silver** test2 split (`score --compare`, `--aa`, `--paired`). Every printout carries the silver note: test2 labels are LLM-written and checked blind, and are reported apart from the LitXBench numbers. Not produced: both gates stopped the pipeline before test2 existed |

The larger corpus (1,468 papers): `corpus-scale-dev.md` (search against corpus size, dev), `paper-first-dev.md`
(paper-first search, dev), `corpus-scale-test.md` (the pre-registered search run on test) and `corpus-scale-answers.md`
(the pre-registered answer run on test). In the last one, `ctx-10` and `ctx-20` are the rows with 10 and 20 chunks.

The pre-registered comparisons of the 169-paper corpus are `paired-test-bm25-vs-test-hybrid.txt`,
`paired-test-hybrid-vs-test-hybrid-ctx.txt`, `paired-test-hybrid-fixed-vs-test-hybrid.txt`, and, under its own
pre-registration, `paired-test-hybrid-ctx-vs-test-v2-best.txt`.
