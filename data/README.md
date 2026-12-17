# Data for the alloy RAG evaluation

This folder holds the ground truth and the distractor list for a retrieval evaluation over high-entropy-alloy papers.
The paper text itself is **not committed**. `data/papers/` and `data/raw/` are gitignored. Rebuild them with
`uv run alloy-rag build-data --distractors 150`.

Every field of every data and run file, with the reason for its shape and a real example, is in [SCHEMA.md](SCHEMA.md).

## Credit and independence

The gold papers and the measurement annotations come from **LitXBench** (Chong & Colindres 2026, arXiv 2604.07649,
MIT licence), used through the `litxbench` package. `ground_truth.csv` is derived from LitXBench, so its licence
notice is kept in [`LICENSE-litxbench.txt`](LICENSE-litxbench.txt). This project is not affiliated with or endorsed
by Radical AI. Distractor papers are open-access full texts from Europe PMC. Each keeps its own licence, listed in
`distractors.csv`.

## Rebuilding

`build-data` exports the 19 gold papers, writes `ground_truth.csv`, and builds the distractor set.

- **The candidate list is fixed.** When `distractors.csv` exists, `build-data` walks its candidates again, in the
  same order, and never searches. XML that is missing from the cache (`data/raw/europepmc/`) is fetched. The
  conversion, the length rule and the collision rule are applied again, so a change to a rule can change the
  statuses, but a fresh clone gets the same corpus. A live search would not: most kept papers are from 2025 and
  2026, so the results drift as new papers appear.
- `--refresh-search` runs a new live Europe PMC search (3 times `--distractors` candidates, or `--max-results`)
  and replaces the list. Cached XML is reused.
- When fewer papers than `--distractors` are kept, `build-data` prints a warning on stderr.

A rebuild from the committed list with a warm cache takes about 5 seconds and gives a byte-identical
`distractors.csv`.

## Files

### `ground_truth.csv` (403 rows, one per annotated measurement)

| Column | Meaning |
| --- | --- |
| `paper_id` | LitXBench paper id. Also the file name `data/papers/gold/<paper_id>.md`. |
| `material_id` | Material id inside the paper, such as `<paper_id>#m0`. |
| `material_name` | Name given in the paper, often empty. |
| `composition` | Composition as a formula string. |
| `composition_key` | Normalized composition (element fractions), the same key `find_composition_keys` produces. Used to detect collisions. |
| `process` | Short text description of the processing route. |
| `process_events_json` | JSON list of the full processing history, including the steps of input materials. |
| `level` | Where the value sits: the material itself or a named configuration. |
| `config_name` | Name of the configuration, when `level` is a configuration. |
| `property` | Measured property name. |
| `value_raw` | Value as annotated, text. |
| `value_num` | Numeric value, empty when not numeric. |
| `qualifier` | Qualifier such as a comparison sign or condition. |
| `unit` | Unit of the value. |
| `source` | The annotator's pointer into the paper. |
| `source_type` | `quote`, `section`, `table`, `figure` or `none`, derived from `source`. |
| `test_temperature` | Test temperature the value was measured at (for example 77 for 77 K), empty when the paper gives none. |
| `test_temperature_unit` | Unit of `test_temperature`, parseable by `litxbench.core.units.ureg`. |
| `statistic` | Which statistic the value is (`mean`, `upper`, `lower`, `percentile`), empty when not stated. |
| `measurement_group` | LitXBench group name and/or percentile (`p60`), joined with `;`. Together with the three columns above, it tells apart several values of one property for one material. |

### `distractors.csv` (one row per Europe PMC candidate, 450 rows)

| Column | Meaning |
| --- | --- |
| `pmcid`, `doi`, `title`, `year`, `journal`, `license` | Europe PMC metadata. Titles are plain text (no `<sub>` markup). |
| `status` | Outcome, see below. |
| `n_words` | Word count of the converted text, 0 when it was never converted. |
| `gold_mentions_max` | Mentions of the most frequent gold alloy in the paper, by formula or by name (see the collision rule). |
| `error` | For `dropped_fetch_error` only: exception class and short message (at most 120 characters). Empty otherwise. |

Statuses: `kept`, `dropped_gold_doi` (is a gold paper), `dropped_correction` (erratum, retraction and similar),
`dropped_no_fulltext` (404), `dropped_fetch_error`, `dropped_too_short` (converted text under 1,500 words, so a
letter or an abstract rather than a full paper), `dropped_collision`, `dropped_duplicate`, and `not_needed` (the
target was already reached). The CSV has no paper text.

### `LICENSE-litxbench.txt`

The MIT licence of LitXBench, copied from the installed `litxbench` 0.1.3 package.

## Shared text format

Gold papers (OCR with LaTeX) and distractors (JATS XML) are both converted to the same plain markdown by
`alloy_rag.data.text_format`: `##` headings for the top two section levels (deeper section titles become a plain
line ending in a period), pipe tables, `Table N.` and `Figure N.` caption lines, numeric citations such as `[12]`,
no LaTeX, XML or HTML entities, no reference list. The aim is that nothing in the format tells a retriever which
paper is gold.

- **Distractors** keep the title, the main abstract (not graphical abstracts, highlights or teasers), the body, and
  the `<floats-group>`. The abstract is one paragraph that starts with `Abstract: `, with no heading, like the gold
  papers that write it inline. Many Europe PMC papers keep their tables and figures in the floats-group, after the
  body. Each of those floats is written right after the first body paragraph that cites it with an `<xref>`, so the
  tables sit inside their sections, as in the gold papers. Without this, 205 of the 435 distractor tables (47%)
  came after the last `Conclusions` heading, where gold has none, and a chunk header such as
  `[Section: Conclusions]` would have given the distractors away. A float that no paragraph cites goes at the end.
  A table or figure inside a paragraph becomes its own block after the paragraph. `Footnotes` sections (publisher
  notes) are dropped, because gold papers never have one.
- **Back matter**: body sections whose title starts with Conflicts of Interest, Author Contributions, Data
  Availability, Funding, Informed Consent, Institutional Review Board, Contributor Information, Acknowledg...,
  Declaration of Competing Interest or Supplementary Material are dropped from the distractors, and the matching
  inline lines (`Funding: ...`) are dropped from the gold papers, so neither side has them.
- **Gold papers** lose the publisher front matter that distractors never have: `Received`/`Accepted`/`Published`
  date lines, `Keywords`, `Academic Editor`, `Citation`, `Copyright` and `Correspondence` lines, and every email
  address. Escaped LaTeX braces stay braces (`{111}`), and no backslash is left.

## Collision rule

A distractor must not be about an alloy that the ground truth asks about. Dropping every paper that mentions a gold
alloy once removes too much, because famous alloys such as CoCrFeNi appear in almost every introduction. So a paper
is dropped as `dropped_collision` only when one gold alloy occurs **at least 5 times** in its text
(`--collision-min-mentions`). Such a paper studies that alloy instead of citing it.

A mention is a formula with the same composition key (so `CoCrFeNiMo0.2` and `Co-Cr-Fe-Ni-Mo0.2` match), or, for
the two gold alloys that their papers name in words, a match of the name pattern in
`alloy_rag.data.aliases.ALIAS_PATTERNS`: `Q235` (also the grades `Q235A` to `Q235D`) and `Inconel 718` (also `IN718`,
`IN 718`, `alloy 718`). The two WC composites and "sample C3" get no pattern, because other papers use those words
for other materials. The name patterns caught 9 papers that the formula check had kept, among them one that reports
the hardness of commercial Q235 steel.

Sensitivity, over the 187 candidates whose text was fetched (the list has 450):

| Threshold (mentions) | Would be dropped |
| --- | --- |
| 1 | 91 |
| 3 | 46 |
| 5 (used) | 33 |

**Gold alloys below the threshold stay in.** 56 of the 150 kept distractors mention a gold alloy 1 to 4 times
(33 papers once, 10 twice, 5 three times, 8 four times). So a gold alloy is not unique to its paper: 112 of the 321
questions have an alloy that at least one kept distractor mentions. Each question records this in its
`distractor_alloy_mentions` field (see below). The "answered from another paper" metric measures whether these
mentions mislead the answer step: on test, only fixed windows and dense weight 3 answered one question each from
another paper (analysis/RESULTS.md, section 4).

## Numbers from the build

- 19 gold papers, 403 ground-truth rows: table 164, none 113, quote 102, section 12, figure 12.
- Distractors: 450 candidates, **150 kept**, 33 dropped as collision, 4 dropped as too short, 0 fetch errors,
  263 not needed. Kept papers by year: 73 from 2026, 58 from 2025, 17 from 2024, 2 from 2023.
- Quote located rate: 0.353. Only 36 of the 102 `quote` rows have a source string that appears word for word
  (after collapsing whitespace) in the gold text. Most of the others are the annotator's own wording, so treat
  `quote` sources as hints, not as exact spans.

Format-leak check, gold against kept distractors:

| Statistic | Gold | Distractors |
| --- | --- | --- |
| words per paper | 4694.3 | 6520.7 |
| table line fraction | 0.1928 | 0.2564 |
| tables per paper | 2.84 | 2.90 |
| heading line fraction | 0.0826 | 0.1363 |
| LaTeX residue per 10k words | 0.0000 | 0.0000 |
| caption lines per paper | 13.05 | 16.20 |
| numeric citations per 10k words | 52.02 | 59.93 |
| empty brackets per 10k words | 0.00 | 0.00 |

LaTeX residue and empty brackets are zero in both corpora. Tables per paper and citation density are close. The
previous converter skipped the floats-group (1.34 tables per paper instead of 2.90) and left 56 empty `[]` brackets
per 10k words where it dropped the citation numbers. The heading share is 1.65 times higher in the
distractors (it was 1.9). The cause is that JATS marks up every section, so distractors have 12.7 headings per
paper against 9.4 for gold, spread over fewer lines (93 non-empty lines per paper against 114). Dropping the
`Abstract` heading and the back-matter sections lowered it. Nothing else was tuned to hide this.

Table position: 3 of the 435 distractor tables (0.7%) come after the last heading, and none of them after a
`Conclusion` heading (before: 205, 47%). In gold 1 of 54 tables does. `## Abstract` is in 0 of 150 distractors
(before: 73).

## Questions

`uv run python -m alloy_rag.build_questions --seed 0` turns the ground truth into test questions. It writes four
files to `data/`:

| File | Content |
| --- | --- |
| `questions.jsonl` | One question per line, with its gold value, unit, source, sibling values (same alloy and property, other state), split, and `distractor_alloy_mentions`. |
| `questions_dropped.csv` | Ground-truth rows that could not become a fair question, with the reason. |
| `questions_review.csv` | 50 random answerable questions, with empty `ok` and `note` columns for a hand check. |
| `questions_meta.json` | The seed, the dev papers and all counts. |

Without `--llm` nothing goes over the network and no client is created. The questions keep their template
wording, except those with a saved wording in `questions_wording_progress.jsonl` whose template is unchanged: an
offline rebuild reuses those paid wordings and prints how many were reused and how many stayed template. With `--llm`, Claude
Opus 5.5 rewords every question, and automatic checks make sure the new wording still names the exact alloy and
process and never states the answer. This needs an API key (`ANTHROPIC_API_KEY`, or `ant auth login`) and cost
$1.15 for the 321 questions. It also writes `questions_cost.json`, and it saves each finished question to
`questions_wording_progress.jsonl` (gitignored), so a rerun after a crash only pays for the rest. A wrong key, a
missing permission or a spending cap stops the run. `--limit N` words only the first N questions, as a cheap smoke
test.

`distractor_alloy_mentions` is the number of kept distractor papers that mention the question's alloy, by formula or
by name pattern. It is counted from `data/papers/distractors/*.md`, so it is `null` until `build-data` has run.

Counts with seed 0 (321 questions, all worded by the LLM, about $1.15 in total for the 321 calls):

| Split | Answerable | Unanswerable | Figure only |
| --- | --- | --- | --- |
| dev (6 papers) | 116 | 14 | 5 |
| test (13 papers) | 176 | 15 | 1 |

- 321 questions in all. 19 rows were dropped as ambiguous (another row would get the same question).
- Unanswerable kinds: 15 property swaps, 14 temperature shifts.
- Alloy names: 269 use the paper's own spelling of the formula, 49 a hand-written name, 3 the computed formula.
- Distractor papers that mention the question's alloy: 0 for 209 questions, 1 for 19, 2 for 8, 3 for 19, 4 for 6,
  9 for 14, 11 for 46. The most mentioned alloys are CrCoNi, AlCoCrFeNi2.1 and Inconel 718 (11 papers each), then
  HfNbTaTiZr and Q235 steel (9 each).

## Silver papers and the test2 split

With 13 test papers, the intervals are wide. LitXBench has no more alloy papers, so this pipeline would make new
test papers. Their ground truth is written by Claude Opus 5.5 and checked blind by GPT-6.2-Astra, not by experts. Such
labels are called **silver**. The questions on the new papers form a third split, `test2`, and **every test2
number is silver**: it is reported apart from the LitXBench numbers, and every score printout carries a note that
says so.

**Status (2026-11-30): the calibration gate stopped twice and was replaced by the answer gate.** Both calibration
runs were under the 0.80 bar (lenient precision 0.37 over all 19 gold papers, then 0.69 on the 13 test gold
papers), and an independent hand-curated dataset (MPEA) matches 0.70 of the same rows on a looser rule, mostly
because the two annotate different values ([analysis/RESULTS.md](../analysis/RESULTS.md#8-growing-the-test-set-with-silver-papers),
sections 8 and 9). The answer gate below replaced it, ran on the 6 dev gold papers only, and stopped before the
test papers: 54 of 131 questions were kept, 37 of the 41 comparable ones agreed with LitXBench, and the GPT checks
cost about $10 per paper ([analysis/RESULTS.md](../analysis/RESULTS.md#10-checking-answers-instead-of-conventions-stopped-after-the-dev-papers),
section 10). No candidate paper was extracted.

### The answer gate (replaces the calibration gate)

```
uv run python -m alloy_rag.silver.gate --data DATA --split dev|test --build --llm --budget-usd 3
uv run python -m alloy_rag.silver.gate --data DATA --split dev|test --check --openai-budget-usd N [--workers 5]
uv run python -m alloy_rag.silver.gate --data DATA --split dev|test --report --out results/silver-answer-gate.md
```

The gate asks whether the questions that survive the checks have the experts' answers. It builds the silver
questions of the gold papers from their v2 extraction (already paid for), words them as candidate questions are
worded, and runs the three checks of every question:
1. **Text check (free):** the gold value is written as a number in the paper's own text. "1,250", "~1.5" and "−23"
   count; a value read off a plot or converted into a unit the paper does not use fails.
2. **Blind check:** step 4 below, unchanged.
3. **Judge check:** a second GPT-6.2-Astra session gets the paper, the question and the gold answer, and says
   whether the paper reports this value for exactly this alloy, process and condition, whether a reader could reach
   a sibling value instead, and whether the wording changes the answer. An unanswerable question passes when the
   judge finds no value.

A question is **kept** when all three pass; a failed check decides at once, and a check that is still needed but has
no finished line keeps the question pending. Each kept question is then compared with the expert rows of its paper:
the same alloy, property and test temperature (19.5-27.5 °C counts as room temperature), and the same process state
and statistic, tried exactly first and then leniently. When the expert rows of that state, or of the alloy when no row
has the state, have several values, the case is unclear and counts as wrong. A question that the model has not worded
yet is pending, never checked and never counted. Every GPT call records its token usage on its line, and `--check`
prints the totals. **The Codex calls are billed to the OpenAI API key Codex is logged in with**, so `--check` and
`autorun` need `--openai-budget-usd`: no question starts once the recorded cost of all silver Codex calls (the gate's
and the candidates') has reached it, priced with `check.USD_PER_MILLION` ($8 input, $0.40 cached input, $40 output
per million tokens, which may be twice the real price). The questions of one paper run one after another, one paper
per worker, so that OpenAI could reuse a cached copy of the paper text; in practice Codex sent nothing cacheable (0
cached tokens on the dev gate). **The bar of the test gate:** at least 0.95 of the comparable kept answers agree
(where MPEA and LitXBench annotate the same alloy and property, they agree on 108 of 114 values), at least 60 are comparable, nothing is
pending and every test paper has a finished extraction. The 6 dev gold papers run first and never decide. The gate's
files live in `DATA/silver/gate/`, with their own qids (`g0001` and up), and `--report --split test` writes
`DATA/silver/answer_gate.json`, the only file that lets `extract --candidates` run.

### The automated run after the gate

```
uv run python -m alloy_rag.silver.autorun --data DATA --base BASE --openai-budget-usd N
```

It loops over the steps below with no person in the loop, under caps: candidate extraction $20 (batches of 15),
candidate wording $5, test2 answer runs $35. After each batch it builds and words the questions, runs the three
checks (again until no Codex error is left, at most 5 rounds) and promotes. A candidate with two API errors stops
the run, and so does a test2 run that started but did not finish. A row starts only when the money spent plus its
projected cost (its LitXBench test cost, scaled by the number of test2 questions) stays within the cap. It stops extracting at 20 promoted papers;
when the cap is reached or no candidate is left first, it goes on with at least 10 papers and stops with fewer. Then
it writes the contexts, stops once so that the Frozen data section of the test2 pre-registration can be filled in and
committed (it prints the hashes), and on the next run makes the five pre-registered test2 runs and the scores.

The pipeline has five steps, one command each, and a step 0 that fetches the papers. Run every command from the
repository root. `BASE` stands for the built `data/` folder (with its papers), which is never changed. `DATA` stands
for a copy of it, such as `../alloy-rag/data-v2`, a folder outside this
repository. Make it once, as a copy of `BASE`: `cp -Rp BASE DATA`.
Each step writes its own files under `DATA/silver/`, appends one JSON line per finished paper, and skips the
finished papers when it runs again.

**The resume rule of every paid step.** A reply that was received is final, and it is never paid for again. Only a
call that got no reply (a retryable API error, a dropped connection) is tried again on a rerun. A reply that cannot
be read is tried once more, then kept as final. Every paid step needs `--budget-usd`, stops before the next item
once the cost recorded in its own file has reached it, and prints its cost. The budget is checked between items, so
a run can end above `--budget-usd` by up to the cost of one item. For `extract` that item is a whole paper, and one
Opus paper can cost up to about $11 in the worst case (12 turns of 32,000 output tokens each).

### Step 0: the pool (free)

```
uv run python -m alloy_rag.silver.pool --data DATA
```

The pool is the 263 papers that `build-data` did not need (the `not_needed` rows of `distractors.csv`). Each one is
fetched from Europe PMC and saved as markdown. A paper that is a duplicate, a gold paper or a correction is
not fetched. Add `--refresh-search` (and `--max-results 600`) to add papers from a new search when the pool is
used up.

### Step 1: `score`, the quality of a candidate (Claude Haiku 5.5)

```
uv run python -m alloy_rag.silver.score --data DATA --budget-usd 5 [--limit N]
```

Free rules come first, in this order: at least 1,500 words; at least one table; a title with no review word
("review", "overview", "perspective" and so on); and no gold or silver alloy that the paper writes 5 or more
times. A paper that fails a rule costs nothing. The others get a rubric of 5 criteria, 0 to 2 each (the authors make
and test alloys; the alloys are high-entropy; numeric values for named alloys; processing with temperatures and
times; values in tables or text). The same rubric runs on the 19 gold papers, and **the threshold is the lowest gold
total**. Worked example: with gold totals from 7 to 10, a candidate with 7 passes and one with 6 does not.

### Step 2: `extract`, the ground truth (Claude Opus 5.5)

```
uv run python -m alloy_rag.silver.extract --data DATA --gold --budget-usd 35
uv run python -m alloy_rag.silver.calibrate --data DATA --out results/silver-calibration.md
uv run python -m alloy_rag.silver.extract --data DATA --candidates --dry-run
uv run python -m alloy_rag.silver.extract --data DATA --candidates --max-new 30 --budget-usd 60
```

The model reads one whole paper and writes its measurements in a small JSON format (`silver/schema.py`). It has two
tools, `validate` and `submit`, which run our own checks and send back every error with the path of the wrong
field. It may call `validate` 6 times and has 12 turns. Opus 5.5 runs with adaptive thinking at effort `medium`.
Each request streams, with `max_tokens` 32000, because one turn holds the thinking and the whole annotation. A
cut-off reply is paid for and final. A unit is written as names joined by `*`, `/` and spaces, with at most one
short power (`** 3`, `** -1`) and no leading number or superscript, so `gram / centimeter ** 3` is accepted and
`1/s` is not. The prompt holds two worked examples from LitXBench's own annotations. They are the first two of
`e21050448`, `e21020122` and `coatings9010016`: dev gold papers whose expert annotations pass the validator with no
error. A gold paper is never its own example: for `e21050448`, the examples are the other two.

**What the extractor was taught, and from where (calibration v2).** Calibration v1 (2026-11-27) stopped at a lenient
precision of 0.37 over all 19 gold papers (the comparable v2 number is the "All 19 papers" row of the report, not
the gate): the extractor read most values right, but wrote the process, the composition and the property names
differently from the experts. v2 keeps the v1 rules and adds these, which come from the 6 dev gold papers only
(`GOLD_DEV_PAPER_IDS` in `splits.py`, the dev split of the old build):
- Milling elemental powders together to make the alloy is `MechanicalAlloying`, not `PlanetaryMilling` (`e21020122`).
- The melt temperature goes on the melting step, not the casting step, and an ingot that solidifies where it was
  melted is `AsCast` (`e21020169`).
- When the paper says how the starting powder was made, such as `VacuumFurnace` then `GasAtomization`, those steps
  come first (`e21050448`).
- A material's value may only use a name of `MATERIAL_PROPERTIES` (`silver/schema.py`): LitXBench's 32 alloy-level
  names, plus the 9 other names the experts use in the dev papers, such as `grain_size` and `corrosion_potential`.
  `validate` refuses any other name, so a volume fraction, a phase size or a lattice parameter is left out, and a
  value with no listed name of the same property, such as a Rockwell hardness, is left out instead of renamed.

The v1 extraction and its report are kept, in `DATA/silver/calibration-v1/` and `results/silver-calibration-v1.md`.

**Calibration came first and decided whether candidates may run (the answer gate above has replaced it).** The extractor runs on all 19 gold papers, and
its rows are compared with the experts' rows (only rows that can become questions: one exact or approximate value
for a whole material). Two rows match when the paper, the composition, the property and the value (the scorer's
tolerance, after unit conversion) agree, and so do the test temperature, the process and the statistic. Precision
is the share of extracted rows that match an expert row, and recall the share of expert rows that are found.
Worked example: the experts have 20 rows, the extractor writes 18, and 16 match. Precision is 16/18 = 0.89 and
recall is 16/20 = 0.80. Low recall only means fewer questions. A wrong label (low precision) is the real problem.

The report gives two ways to match the three last fields, and both are in `results/silver-calibration.md`:
- **Lenient** decides the stop rule. An empty test temperature matches only 23 °C (296.15 K, within 0.5 K), so
  25 °C against empty is a miss. An empty event temperature or duration on either side matches, but two given
  temperatures must be equal after rounding to 1 K, and two given durations must agree within 1 %, so 72 h against
  24 h is a miss and 72 h against no duration matches. An empty statistic on either side matches, but "upper"
  against "lower" is a miss.
  Sample preparation steps (`ElectricalDischargeMachining`, `Grinding`, `Polishing`, `Etching`, `AquaRegia`,
  `SandBlasting`, `Degreased`, `UltrasonicBath`, `AirDrying`), `Cut` and a first `Mixing` step are left out of the
  process.
- **Strict** is the literal rule: an empty field matches only an empty field, and only `Cut` and a first `Mixing`
  are left out.

Why lenient decides: the experts often left these fields empty (53 of the 311 question rows have no test
temperature), and a missing field is not a wrong label. A free simulation with the experts' own labels, plus 23 °C
where the test temperature was empty, gave a lenient precision of 1.00 and a strict one of 0.52.

**The stop rule.** If the lenient precision of the 13 test gold papers is under 0.80, `calibrate` says `STOP`, and
`extract --candidates` refuses to run. Only the test papers decide, because the rules and examples above come from
the 6 dev papers: a precision on those grades the extractor on what it was taught. The report shows the dev papers
as "tuning, not the gate", and all 19 papers, next to the gate. It also says `STOP: calibration incomplete` when any
gold paper, dev or test, has no finished extraction (not run, annotation missing, or an API error), so a run cut
short after 2 papers cannot pass even with a precision of 1.0.

**The order of candidates.** Candidates that passed step 1 are extracted in order of the fewest distractors they
would remove, then the higher rubric total. The estimate counts the candidate's likely alloys (each composition it
writes 5 or more times, reference alloys included) against the distractors now in `DATA/papers/distractors`. A
formula with no digit and no lower-case letter, such as HCP or DSC, is an abbreviation and never counts as an alloy;
the scanner would otherwise read HCP as the "alloy" of H, C and P. Two kinds of candidates are skipped without a
call:
- one that studies an alloy of a paper promoted so far (`skipped_collision`, later `dropped_collision`), because
  promote would drop it anyway;
- one that would remove more than 5 distractors (`skipped_collision_cost`, later `dropped_collision_cost`).
Worked example: a candidate on AlCoCrFeNi would remove 19 of the 150 distractors, so it is skipped, and one on an
alloy that no distractor studies removes none and goes first. **A skip is not final.** Every run computes the plan
again from the files of now, so a skipped candidate whose estimate has dropped to 5 or fewer after a promote is
extracted in the next round. `--dry-run` prints this plan, the number of skipped papers of each kind, and an
estimated cost (the mean gold cost times the planned papers), and calls nothing.

### Step 3: `questions`, with stable ids (Claude Opus 5.5 for the wording)

```
uv run python -m alloy_rag.silver.questions --data DATA --llm --budget-usd 5 [--limit N] [--seed 0]
```

The question builder is the one of the LitXBench questions, fed with the silver rows. The questions of each paper
are built from that paper's rows alone, so adding a paper never changes the questions of another. The qids
continue after `q0321` and are kept in a registry (`silver/qids.jsonl`), so a question keeps its qid for ever.
Worked example: round one gives paper A the ids `q0322` to `q0330`. Round two adds paper B, which starts at `q0331`,
and no question of A moves. A paper with fewer than 5 answerable questions is not worded and not checked. Without
`--llm` the questions keep their template wording, and a paper that cannot make all its unanswerable questions just
gets fewer of them.

### Step 4: `check`, the blind check (GPT-6.2-Astra, billed to the OpenAI key Codex uses)

```
uv run python -m alloy_rag.silver.check --data DATA --workers 5 [--limit N] [--reasoning xhigh]
```

The default reasoning is `max`; use `xhigh` if Codex rejects `max`.

GPT-6.2-Astra runs through the Codex CLI (`codex exec`), read-only and ephemeral, in a fresh empty folder for each
question, one paper per worker and 5 papers in parallel. It gets the paper, the question and the value rules, **never the gold value**, and answers
with a value and a unit or with "not found". The project's own scorer then decides: an answerable question passes
when the answer, converted to the gold unit, is within the tolerance of the gold value, and an unanswerable one
passes when GPT says "not found". Worked example: the gold value is 400 MPa and GPT answers 0.4 GPa, so it passes.

This check alone decides what is kept. No RAG row and no agent row takes part. The sandbox blocks writes, not reads,
so the prompt also forbids running commands and reading files. That is a soft guard, and it is a risk. A Codex
failure (a timeout, a missing answer) is an error line, never a failed question, and the question is asked again on
the next run. Run the same command until it reports 0 errors.

A verdict holds only for the exact question it checked. Each line stores the sha256 of the question text that GPT
got, and the gold value and unit. When `questions` words a question again, or a new extraction changes its gold
value, the old line no longer counts: `check` asks the question again, and `promote` treats its paper as `pending`
until then.

### Step 5: `promote`, the new corpus (free)

```
uv run python -m alloy_rag.silver.promote --data DATA --base BASE --target 20
```

A **paper passes** when at least 80 % of its questions are kept (they passed the text, blind and judge checks of
the answer gate above) and at least 5 of the kept ones are answerable. Only its kept questions go to test2. Worked examples: 5 answerable questions pass and 1 unanswerable fails, so 5 of 6
(83 %) pass; 8 of 10 passes, 7 of 10 fails; all 5 questions pass but only 4 are answerable, so the paper fails.

A passing paper then meets the collision rules, one at a time. It is dropped if it studies a LitXBench gold alloy or
the alloy of a paper promoted before it (or one of them studies its alloy), with "studies" meaning 5 or more
mentions. A paper's alloys are only the compositions of its kept questions. It is also dropped if it would remove
more than 5 distractors that are still in the corpus, or if all removals would pass 30 (20 % of the 150). The corpus
is not refilled. Once 20 papers are promoted (the target), every later paper that passes is `not_needed`.

Every candidate ends with one status in `silver/candidates.csv`:
- `pending`: a step will try it again (an extract `api_error`, a rubric reply not yet received, a pool
  `fetch_error`, an unfinished check), or it has not run yet.
- final: `dropped_quality`, `dropped_extract`, `dropped_check`, `dropped_collision`, `dropped_collision_cost`,
  `not_needed` and `promoted`.

**Never run `build-data` on data-v2. `promote` is its only writer.** Every run builds the files again from the
untouched `data/` folder and the record files, so a second run with the same inputs writes nothing. It writes
`papers/gold/` (the 19 gold papers and the promoted ones), `papers/distractors/`, `distractors.csv` (a removed row
gets the status `dropped_collision`), `questions.jsonl`, `silver_ground_truth.csv` and `test2_questions.jsonl`.
**The 321 old lines of `data-v2/questions.jsonl` are copied byte for byte**, so their `distractor_alloy_mentions`
still count the old 150 distractors. The test2 lines count the final distractor set (up to 30 fewer).

**What may be committed.** `silver_ground_truth.csv`, `test2_questions.jsonl` and `candidates.csv` are copied to
`data/silver/` and committed, so they hold no paper text:
- A table or figure source keeps only its leading pointer (`Table 2 shows ...` becomes `Table 2`). A section source
  stays only when it is a heading of the paper itself. Any other source becomes `quote`.
- Event descriptions are emptied, and GPT's `where` is left out.
- Before it writes anything, `promote` stops with an error if a committed field holds 8 words in a row from its
  paper. Worked example: a measurement group that reads "ingots were flipped and remelted five times to" copies 8
  words, so nothing is written until a person looks at it.
- `test2_questions.jsonl` holds only the checked questions, each with its check verdict and a `kept` flag.

`silver_ground_truth.csv` holds every row of each promoted paper, also the rows that never became a question and
those whose question failed the check. **The checked labels are the `kept: true` lines of `test2_questions.jsonl`**,
which are the test2 questions of `data-v2/questions.jsonl`.

`data-v2/questions.jsonl`, `papers/` and `silver/` hold paper text and raw model output and are never committed.

### After promote: contexts, then the test2 runs

```
uv run python -m alloy_rag.contextualize --data DATA
uv run python -m alloy_rag.run_slice --data DATA --split test2 --k 10 --retriever hybrid --contexts <file> --llm --run-id test2-hybrid-ctx
```

The new corpus has a new hash, so `contextualize` writes a new contexts file. Do not run `promote` again after it.
The test2 runs are pre-registered in [analysis/PREREGISTRATION-test2.md](../analysis/PREREGISTRATION-test2.md), and
a v2 run on test2 needs `--prereg` with that file. `score` and `errors` take `--data DATA` and print the silver note.

### Budgets and stop points

Expected costs, from the step budgets (not results): the rubric on all papers about $1 to $3, the calibration
extraction about $20 to $30, the extraction of 30 to 40 candidates about $30 to $60, the question wording a few
dollars, and the contexts under $0.50. The GPT checks are billed to the OpenAI key Codex uses (about $10 per paper
on the dev gate). With the answer gate and `autorun`, one person's decision is left: the budgets, given once before
the run.

### Risks

- **The extractor may have seen LitXBench** (published in April 2026), so the calibration may overstate its precision
  on new papers.
- **test2 is probably easier than the LitXBench test.** The blind check keeps only questions that a strong reader
  can answer from the whole paper.
- **Two models can agree on the same wrong value.** The blind check lowers this risk and does not remove it.
- **The check's read guard is soft** (see step 4).
- **The removal of up to 30 distractors makes search slightly easier** than in the LitXBench corpus.

## Running the evaluation

Run a slice, then score it. `errors` and `inspect` read a scored run and explain its failures. The agent row is
exploratory. Run every command from the repository root, with `--data data`.

### Running a slice: `run_slice`

```
uv run python -m alloy_rag.run_slice --data data --split dev --limit 20 --k 10 --retriever hybrid --llm --run-id dev-hybrid
```

Without `--llm` it only retrieves: nothing goes over the network and it costs nothing. With `--llm` it also asks the
answer model (Claude Opus 5.5) for each question. It writes `runs/<run-id>/` (gitignored) with `config.json`,
`answers.jsonl`, `timing.jsonl` and `cost.json`.

| Option | Meaning |
| --- | --- |
| `--retriever bm25` | Keyword search, the default. |
| `--retriever dense` | Search by meaning with `BAAI/bge-small-en-v1.5`. |
| `--retriever hybrid` | BM25 and dense, merged with reciprocal rank fusion. |
| `--retriever hybrid_rerank` | The hybrid's top 30, re-ordered by the `BAAI/bge-reranker-base` cross-encoder. |
| `--retriever none` | Retrieves nothing. This is the closed-book row. |
| `--retriever oracle` | A reference row, not a system: each question gets exactly its gold chunks. See below. |
| `--retriever whole_paper` | A reference row: each question gets every chunk of its own gold paper. See below. |
| `--retriever agent` | Exploratory: the answer model searches with the hybrid retriever up to 5 times, then answers. Needs `--llm`. See "The agent row" below. |
| `--dense-weight W` | The weight of dense in the hybrid's fusion; BM25 has weight 1. The default 1 is plain RRF. Only with `hybrid` or `hybrid_rerank`. |
| `--family-names` | BM25 also reads alloy names with an x, such as AlxCoCrFeNi. Off by default. Only with `bm25`, `hybrid` or `hybrid_rerank`; tested with `hybrid`, `--contexts` and `--k 10` (see [the results](../analysis/RESULTS-family-names-answers.md)). |
| `--chunking fixed` | Fixed windows of about 300 tokens instead of section-aware chunks (`section`, the default). Not with `oracle`, `whole_paper` or `--contexts`. |
| `--contexts PATH` | The contextual retrieval row: put the context sentences from `contextualize` into the chunks. See below. |
| `--llm` | Also ask the answer model. Needs an API key and costs money. |
| `--retry-k N` | After "not found", ask the question again with N chunks and keep the second answer. Off by default. Needs `--llm`, N above `--k`, and `bm25`, `dense`, `hybrid` or `hybrid_rerank`; tested with `hybrid`, `--contexts`, `--k 10` and N = 20 (see [the results](../analysis/RESULTS-retry-not-found.md)). Both calls are paid. hit@10 and value@10 still read the first 10 chunks, so accuracy can be higher than both. |
| `--effort` | Thinking effort of the answer model: `low` (the default), `medium`, `high`, `xhigh` or `max`. |
| `--limit N` | Only the first N questions of the split. |
| `--run-id NAME` | The run folder name. The default is the date and time. |
| `--cache-dir DIR` | Where the dense retrievers keep the chunk embeddings. The default is `data/cache/embeddings`. |

Other options are `--split` (`dev`, `test` or `test2`), `--k` (chunks per question, 10 by default), `--device` (where the
models run, `cpu` by default) and `--runs-dir`.

- **Resume.** Each answer is saved as soon as it is done. If a run stops, run the same command again, and it only does
  the questions that are left. A rerun with the same `--run-id` is refused when `--data`, `--split`, `--k`, `--llm`,
  `--effort`, `--retriever`, `--device`, `--chunking`, `--dense-weight`, `--family-names`, `--retry-k` or `--v2`
  changed, when the data files changed, when the contexts file changed (or was added or dropped), when the agent's
  limits or the pre-registration changed, or when the answer code changed. The answer code is `answer.py`, `retrieval.py`, `chunking.py`,
  `gold_chunks.py`, `contextualize.py`, `tokenize.py`, `family_names.py`, `agent.py`, `retrieval_v2.py`,
  `query_expansion.py`, `run_slice.py`, `data/compositions.py` and `data/aliases.py`. Changing the scorer does not block a resume. Use a new
  `--run-id` to start again. With `--retry-k` a question is saved after its last call, so a stop between the two calls
  loses one paid answer. `--limit` is not checked, so a run made with `--limit 20` can be continued without it.
- **Timing.** `answers.jsonl` has no timings, so that two identical runs give the same lines, apart from the
  model's own output. The retrieval time of each question is in `timing.jsonl`.
- **Truncation.** `config.json` records how many chunks the embedding model cut short (`embedding_truncated`) for
  `dense`, `hybrid` and `hybrid_rerank`, and the `device`.

### The comparison rows

Each row below is a separate run with its own `--run-id`. They explain the first table: closed book, BM25, dense
and hybrid.

```
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever hybrid --chunking fixed --llm --run-id dev-fixed-hybrid
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever hybrid --dense-weight 2 --llm --run-id dev-hybrid-w2
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever oracle --llm --run-id dev-oracle
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever whole_paper --llm --run-id dev-whole-paper
uv run python -m alloy_rag.contextualize --data data
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever hybrid --contexts data/cache/contexts/<file>.jsonl --llm --run-id dev-hybrid-contexts
```

- **Fixed chunks (D16).** `--chunking fixed` cuts each paper into windows of 230 words (300 tokens at 1.3 tokens
  per word), each starting 192 words after the one before, so two windows in a row share 38 words (50 tokens).
  The windows ignore the structure, so they can cut a table in two. They run over the same text as the section
  chunks (the paper without its `## ` heading lines), and get the same `[Paper: … | Section: …]` header, with the
  section where the window starts. So only the chunk boundaries differ. A window is a `table` chunk when it holds a
  table row. The fixed windows have their own embeddings in the cache.
- **Weighted hybrid.** The hybrid adds `w / (60 + rank)` for each list a chunk is in, with `w = 1` for BM25 and
  `w = --dense-weight` for dense. With equal weights a chunk that only dense finds scores at most 1/61, and a chunk
  that both lists rank lower can push it out of the top 10. Tune the weight on dev with retrieval-only runs (free),
  never on test.
- **Oracle.** Each question gets exactly the chunks the scorer counts as gold (`gold_chunks.py`, the same code), and
  `--k` is not applied. A question with no located gold chunk is skipped: no API call and no line in
  `answers.jsonl`. That is every unanswerable question, and each answerable one whose source matches no chunk. The
  run prints how many it skipped, lists them in `skipped.jsonl` and writes the count to `config.json`
  (`oracle_skipped`). The oracle's accuracy is the ceiling of the answer step: what the model gets right when
  retrieval is perfect. But it covers only the located questions (99 of the 111 answerable dev questions), not all
  answerable ones, so it is not over the same questions as the other rows. Compare it with a row by `--paired`,
  which uses only the questions both runs contain. The oracle needs section chunks.
- **Whole paper (D17).** Each question gets every chunk of its own gold paper, in document order, and `--k` is not
  applied. Retrieval cannot miss, but the model reads a whole paper (4,700 words on average) instead of 10 chunks.
  The paper goes in its own block of the prompt, marked for prompt caching, and the questions are answered sorted by
  paper. So each paper is written to the cache once (at $5 per million tokens) and read from it by the next
  questions about it (at $0.20 per million instead of $4). The other rows send the same single-string prompt as
  before.
- **Contextual retrieval.** `contextualize` asks Claude Haiku 5.5 for 1 or 2 sentences that place each section
  chunk in its paper, and writes them to `data/cache/contexts/<model>-<hash>.jsonl` ($1.96 for the corpus). The
  hash covers every chunk id and body, so a changed corpus gets a new file. `--contexts` puts each sentence between
  the chunk's header and its body, before the retriever indexes the chunks, so BM25 and dense both search it and the
  answer model reads it. Each line of the file holds a short hash of the chunk body it was written for
  (`body_sha`). A context counts only when that hash matches the chunk's body now, so if the papers or the chunking
  change after the contexts were written, a chunk that keeps its id but holds other text gets no context. The run
  stops when under 99 % of the chunks get a non-empty matching context, and prints how many do. `config.json`
  records the file's path, its hash and that count. Dense embeds the chunks again, into a cache
  file of their own, because the cache key hashes the indexed text. `--contexts` only works with section chunks:
  the contexts are keyed by chunk id, and fixed windows reuse the same ids for other text.

### Scoring: `score`

```
uv run python -m alloy_rag.score --run runs/dev-hybrid --data data
uv run python -m alloy_rag.score --compare runs/dev-bm25 runs/dev-hybrid runs/dev-closed
```

`--run` scores one run. It writes `scores.jsonl` and `summary.json` into the run folder and prints the table of
that run. `--compare` reads the `summary.json` of several scored runs and prints one row per run. The corpus is
chunked the way the run chunked it (`--chunking` in its `config.json`).

- **Tolerance (D10).** After the unit is converted to the gold unit, a value is right when it is within 0.5 % of an
  exact gold value, or within 2 % of an approximate one such as "~400". Reference-electrode suffixes, as in
  "V vs. SCE", are stripped from the unit first.
- **Figure-only questions.** A value that only a plot shows cannot be read from text, so these questions are not in
  the headline numbers. They are reported separately (spec §7.2).
- **Closed-book gate (D12).** If the closed-book row is right on more than 15 % of the answerable dev questions, the
  scorer prints a loud warning: the model may have memorized the papers, and then the retrieval rows prove little.
  If the run has no dev headline rows, it prints "closed-book gate: no dev headline rows" instead. A closed-book run
  on test2 is gated on its own test2 headline rows instead, with the same 15 %, because the test2 pre-registration
  names that row as a gate.
- **value@k (a second retrieval metric).** Among the first k retrieved chunks that come from the gold paper, does
  at least one write the gold value as a number? The numbers are read the way the citation check reads them, and
  compared with the D10 tolerance. Numbers that are labels are skipped: citations (`[17]`, `[3,4]`), figure and
  table numbers (`Figure 6`, `Fig. 7b`, `Table 2`) and list or section numbers at the start of a line (`6. `,
  `3.2. `). It is over the answerable questions that are not figure-only, for every row, and null for the
  closed-book row. It needs no located gold chunk, so it works the same for section chunks and fixed windows. It is
  a proxy, with three known errors:
  - it counts a hit when the gold paper writes the same number for something else, such as a temperature or a
    composition that happens to equal the gold value;
  - it misses a value that the paper writes in another unit than the gold unit (1.2 GPa for a gold 1200 MPa);
  - a larger chunk holds more numbers, so it has more chances to hold the value by accident.
- **The reference rows have no hit@k and no value@k.** hit@k and value@k measure a ranking, and the oracle and
  whole-paper rows do not rank. The oracle's hit@k would be 100 % by construction, and the whole paper holds every
  value the paper writes. So both are null for these rows, as for the closed-book row. Read their accuracy instead.
- **The oracle's denominator.** The oracle answers only the questions with a located gold chunk, so its accuracy
  covers fewer questions than the other rows. The scorer prints a warning such as "oracle accuracy covers 99 of 111
  answerable questions; 26 skipped (14 unanswerable)", from `questions.jsonl` and the run's `skipped.jsonl`.
  Compare the oracle with another row by `--paired`.
- **Gold chunks among fixed windows.** The gold chunks are located with the same rules for both chunkings. The
  table rule needs a chunk that starts with its caption (`Table 2.`), and a fixed window almost never does. So in a
  fixed-window run almost no table question has a located gold chunk, and its hit@k is over the quote and section
  questions only. The scorer prints a warning with the count. Compare the fixed row with the section rows by
  value@10 and by accuracy, not by hit@k.
- **Corpus check.** `run_slice` records a hash of every chunk id and body in `config.json` (`corpus.sha256`). The
  scorer warns when the corpus it loads has another hash, because the chunk ids of the run may then name other text.
  For a run made before the hash existed, it compares the number of chunks instead.

### Error bars and comparisons: `--ci`, `--paired`, `--aa`

```
uv run python -m alloy_rag.score --compare runs/dev-bm25 runs/dev-hybrid --ci
uv run python -m alloy_rag.score --paired runs/dev-bm25 runs/dev-hybrid --data data --loo
uv run python -m alloy_rag.score --aa runs/test-hybrid runs/test-hybrid-2 --data data
uv run python -m alloy_rag.score --paired runs/test-bm25 runs/test-hybrid --aa runs/test-hybrid runs/test-hybrid-2 --data data
```

- **Intervals (D19).** `--run` also writes 95 % intervals for accuracy, hit@10, value@10, wrong_state_rate,
  abstention_accuracy and citation_ok_rate into `summary.json`. `ci_paper` resamples whole papers (2000 resamples,
  seed 0) and is the headline. `ci_question` resamples single questions and is only there for comparison: questions
  from one paper are correlated, so it is too narrow. `--compare --ci` prints each metric as `50.0% [31.2, 68.8]`.
  A run scored before these intervals existed must be scored again with `--run`.
- **Two limits of these intervals.**
  - A rate of 0 % or 100 % gets an interval of zero width: when every question went the same way, no resample can
    differ. So `--compare --ci` shows its count and a question-level Wilson interval instead, as in
    `100.0% (14/14) [Wilson 78.5, 100; ignores clustering]`. The Wilson interval treats the questions as
    independent, so it ignores the paper clustering. `summary.json` keeps it under `wilson`.
  - With few papers (6 on dev, 13 on test), percentile cluster intervals run somewhat narrow. A simulation with
    dev-like sizes gave about 85 % coverage at 6 papers and about 91 % at 13, where 95 % was the aim.
  - A note under each table says when resamples were skipped because the metric had no value in them.
- **Paired (D19).** `--paired A B` prints B minus A for each metric on the questions both runs contain
  (abstentions included), with an interval that draws the same papers for both runs, and a verdict. A metric that
  one run cannot measure, such as hit@10 of a closed-book run, gets the verdict "not measurable".
- **Leave one paper out.** For accuracy only, `--paired` also prints the papers where B is better, tied or worse,
  the range of B minus A with each paper left out, and in how many of those the verdict holds. This describes how
  much single papers matter; it is not a second verdict rule. `--loo` also prints the interval without each paper.
- **A/A (D20).** `--aa X X2` takes two runs of one config and prints how far apart they landed: the noise floor.
  - With `--paired`, a difference is a "clear difference" only when its interval excludes 0 and it is larger than
    the A/A gap of that metric. Otherwise it is "no clear difference".
  - A verdict made without an A/A gap, because no A/A pair was given or its gap is missing for that metric, says
    "(no A/A gap)".
  - The A/A runs must be on the split of A and B, or the scorer stops. It warns when the two configs differ, and
    when the A/A pair contains under 90 % of the questions that A and B share. Contexts files are compared by their
    hash, so the same file under another path is no difference.
- `--paired` and `--aa` read the paper of each question from `--data`. `src/alloy_rag/bootstrap.py` explains the
  method in plain words.

### Error analysis: `errors`

```
uv run python -m alloy_rag.errors --run runs/dev-hybrid --data data [--examples 3]
uv run python -m alloy_rag.errors --compare runs/dev-dense runs/dev-hybrid --data data
```

`--run` reads a scored run (score it first with `score --run`) and puts every failed headline question into exactly
one failure type: the first rule in `RULES` (`src/alloy_rag/errors.py`) that matches it. A correct answer and a
correct "not found" are successes, not failures. It writes `errors.json` (the type and a one-line "why" of each
question, the totals, and a type by source type table) and `errors.md` (the same tables, the rules, and up to
`--examples` real examples of each type) into the run folder, and prints the totals. `--compare A B` prints, for
each type, its count in A and in B and B minus A on the headline questions both runs contain, then the questions
that moved between types. It writes nothing.

- **No LLM.** Each rule is a plain check on the scorer's fields and on the run's own chunks (loaded with the run's
  chunking, as `score` loads them), so every type can be traced back to its cause.
- **"Holds the gold value."** When the scorer located a gold chunk, a retrieved chunk holds the gold value when it
  is a located gold chunk, even if it writes the value in another unit or form (say "2.26 × 10-5" in cm²/s for a
  gold value of 2.26e-9 m²/s). The source points there, so a wrong answer is then a reading or unit failure, not a
  search miss, and its "why" says that the chunk does not write the number. Only when no gold chunk was located are
  numbers matched: any retrieved chunk of the gold paper that writes the gold value (the value@k check) counts. A
  non-gold chunk that writes the same number never counts; `errors.json` only notes it as
  `value_elsewhere_in_retrieved`.
- **Examples** are picked the same way every time: sorted by qid, then evenly spaced. Each one has an excerpt of at
  most 25 words: from the first cited chunk when the model gave a value, else from the located gold chunk (marked
  retrieved or not), else from the top retrieved chunk. The papers are copyrighted, so the excerpts stay short.
- **Figure-only questions** get their types in a section of their own and never enter the counts.
- **Closed book.** Nothing is retrieved, so the rules that need the gold value in a retrieved chunk cannot apply. A
  wrong value that no earlier rule explains is `search_missed_unlocated`.

### Looking inside a run: `inspect`

```
uv run python -m alloy_rag.inspect --run runs/dev-hybrid --data data --qid q0009 --deep
uv run python -m alloy_rag.inspect --run runs/dev-hybrid --data data --failures --deep
uv run python -m alloy_rag.inspect --run runs/dev-hybrid --data data --html [PATH] [--all] [--deep]
```

A tool for tuning search on dev. It shows what search returned for each question, where the gold chunk really
ranked, and why fusion lost it. It only reads the run folder and rebuilds retrieval on this machine, so it changes
no result and makes no API call.

- **The question view (`--qid`).** The question, the gold value and the gold chunks, the answer and the scorer's
  verdict. Then each retrieved chunk with its rank, score, section and first words, marked `GOLD`, `has_value` (its
  text writes the gold value, read the way value@k reads it), `cited` and `same paper`. Then each gold chunk, with
  the chunks just before and after it and whether they were retrieved. For a run whose search uses BM25 (bm25,
  hybrid, hybrid_rerank), it lists the question's tokens that the gold chunk shares and those it lacks.
- **The deep rank (`--deep`).** It rebuilds the run's retriever from its `config.json` (retriever, chunking, dense
  weight, contexts) and searches the question again, 200 deep. A hybrid run shows each list and their fusion, such
  as `BM25 >200, dense #3, fused #26`, and how the fused score was made:
  `fused score 0.01587 = 1/(60+3); the fused #10 scored 0.02438`. It also says when the rebuilt top k differs from
  the run's stored top k, because then the ranks may not be the run's. Dense reads the cached embeddings
  (`--cache-dir`, default `data/cache/embeddings`), or computes them on the CPU and caches them. When the run used
  a contexts file that is not here, the deep rank is skipped with a note; `--contexts PATH` points to a moved file.
  - `--deep` loads the embedding model. That may contact the Hugging Face Hub to check the model, unless
    `HF_HUB_OFFLINE=1` is set. It is no API call, but it is network traffic.
  - The first `--deep` run with an empty cache embeds the whole corpus, which takes about 3–4 minutes on the CPU.
    Later runs read the cache.
- **Failures (`--failures`).** One summary line, then the view, for each failed headline question: answerable and
  not correct, or unanswerable and not abstained. Figure-only questions are left out. With `--deep`, a last summary
  line counts the failures by the best gold chunk's rank: top k, 11-20, 21-50, and beyond. The verdicts come from
  `scores.jsonl` when the run was scored. In a search-only run, a failure is a question whose located gold chunk is
  not in the top k.
- **The HTML page (`--html`).** One self-contained local page, with the full text of every chunk in collapsible
  blocks, the gold chunks highlighted and the gold value marked. It shows the failures, every question with
  `--all`, or one question with `--qid`. The default path is `runs/<run_id>/inspect.html`. It holds paper text, so
  keep it local and never publish it. `runs/` is gitignored. When the page is inside the git work tree and git does
  not ignore it (`git check-ignore`), the tool prints a loud warning: never commit it.
- **Test split.** On a test run, every output starts with "TEST SPLIT — look, do not tune (see
  analysis/PREREGISTRATION.md)".

### The agent row (exploratory): `--retriever agent`

```
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever agent --llm --limit 10 --run-id dev-agent
uv run python -m alloy_rag.run_slice --data data --split dev --k 10 --retriever agent --llm --run-id dev-agent
```

This row was added after the pre-registration (`analysis/PREREGISTRATION.md`), so it is exploratory and makes no
headline claim. It asks: does an agent that can rephrase and search again beat one hybrid search? On dev, the single
hybrid search often missed a table whose words differ from the question's: the question says "fracture strain"
where the table says "εf", or "directional solidification" where it says "DS". Run it with `--limit 10` first, and
check its cost (see "API key and cost" below). The same `--run-id` then resumes it.

- **The loop.** The answer model (Claude Opus 5.5, effort low) gets the question and two tools. `search(query, k)`
  runs the plain hybrid retriever of the hybrid row over the section chunks, and returns k excerpts labelled with
  their chunk ids (5 when k is not given, at most 10). `submit_answer` has the fields of the single-shot answer, and
  ends the question. The system prompt has the same answer rules as the single-shot prompt, says that it may search
  again with other words (synonyms, abbreviations, the words of a table), and gives the budget.
- **The limits.** At most 5 searches. A search past the fifth, in a later turn or in the same turn, is not run: its
  result says the budget is used up and asks for the answer. At most 8 model turns, a guard against loops: past
  that, the answer is null with `error: "turn limit"`. `config.json` records
  `agent: {max_searches: 5, search_k: 5, max_turns: 8}`, and a resume must keep them.
- **Why the loop is written here.** `agent.py` is a manual Messages API tool loop of about 50 lines, not the SDK
  tool runner and not Managed Agents. So the search budget and the token count are exact, and the tests run it with
  a fake client. Each reply goes back into the conversation unchanged. The request has two cache breakpoints: one on
  the system prompt, so the tools and the system prompt are cached once and read by every later question, and the
  automatic one at the end of the conversation, so a turn reads the earlier turns from the cache.
- **Checks.**
  - A cited id that none of the agent's own searches returned is dropped, as in the single-shot answer step.
  - Refusals and API errors are handled as there. After an API failure, or at the turn limit, `stop_reason` is
    null, as there.
  - A call to a tool that does not exist gets an error result.
  - A `submit_answer` whose input does not fit the schema gets one message that says what is wrong; a second bad one
    gives a null answer.
  - An empty reply ends the question with a null answer and `error: "empty reply"`. It is not sent back, because the
    API rejects an empty assistant message, and that error would stop the whole run.
- **What it writes.** `answers.jsonl` adds `search_queries`, `n_searches` and `n_turns`. `retrieved_chunk_ids` is
  the union of all the searches, each id once, in the order it first came back, and there are no
  `retrieved_scores`. `timing.jsonl` holds the seconds of the whole question, model turns included.
- **hit@k and value@k differ from the single-search rows.** The scorer reads the first k of that union, as it reads
  any row's ranking. But the union is not one ranking: the chunks of the first search come first, even when a later
  search found better ones. So the agent's hit@10 says whether the gold chunk came back early, not whether the agent
  found it at all. `--k` does not change the agent's searches; the scorer reads it as the depth of hit@k and
  value@k, so keep the default 10.
- It needs `--llm`, section chunks, no `--contexts` and the plain hybrid weight; other combinations are refused.

### API key and cost

`--llm` needs `ANTHROPIC_API_KEY` in the environment, or a login with `ant auth login`. A wrong key stops the run
at the first question.

`cost.json` of each run holds the tokens and the price estimate: input at $4, output at $20, cache writes at $5 and
cache reads at $0.20 per million tokens.

A 130-question dev row with Opus 5.5 at k=10 and effort low cost $3.78 to $4.16 in the first paid run (closed book:
$0.55). The hybrid row read about 7,100 input tokens and wrote about 80 output tokens per question.

The agent row costs more: each question takes several model calls, and each call sends the whole conversation so
far. No agent run has been measured yet. A token model, calibrated on the hybrid row above (so a search result of 5
chunks is about 3,400 tokens), gives with the prompt cache:
- about $6 to $16 for the 130 dev questions: about $6 with 2 searches per question, $9 with 3, and $16 with all 5.
  Each search result is written to the cache once ($5 per million tokens) and read again on every later turn;
- up to about $21 when the model also writes a few hundred output tokens per turn, thinking included. The output
  per turn is the other unknown.

Start with `--limit 10` (about $0.40 to $1.60) and read its `cost.json`. Check that `cache_read_input_tokens` is much
larger than `input_tokens`. If `input_tokens` dominates, the prompt cache is not working, and the full row will
cost up to about twice as much.
