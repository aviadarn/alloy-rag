# Data schema

This page describes every file the pipeline writes, in pipeline order: what it is, which command writes it, which
code reads it, a table of its fields (type, meaning, and why it has this shape) and a real example. The commands,
the build numbers and the longer rules are in [README.md](README.md) in this folder; this page links to them.

The pipeline: ground truth → questions → chunks (+ LLM-written contexts) → retrieval → answer model → scoring.

**No paper text on this page.** In the examples, chunk bodies and LLM-written contexts are replaced by a
placeholder such as `"<paper text, not committed>"`. Ids, numbers, paper titles and section titles are shown as
they are. Local paths are shown relative to the repository root.

Words used below:
- **Headline questions:** the questions that count in the main numbers. Figure-only questions (the value is only in
  a plot) are kept out of the headline.
- **Sibling value:** another value of the same alloy and property in the same paper, from another processing state
  or under other test conditions.
- **Abstain:** the model answers "not found" instead of giving a value.
- **Row:** one setting run over a split, such as BM25 search. The closed-book row gets no chunks; the oracle row
  gets exactly the gold chunks, and the whole-paper row every chunk of the gold paper.
- **hit@k / value@k:** a located gold chunk is among the first k chunks retrieved / a first-k chunk from the gold
  paper writes the gold value. Section 8 gives the details.
- **Prompt cache:** the API can store the start of a prompt and read it back on a later call, at a lower price.
- **Hash:** a short fingerprint of some content: the first hex characters of its SHA-256. The same content always
  gives the same hash, and a change of one byte gives another one.

## What is committed and what stays local

| Path | In git? | Why |
| --- | --- | --- |
| `data/ground_truth.csv`, `data/distractors.csv`, `data/LICENSE-litxbench.txt` | Committed | Annotations (LitXBench, MIT) and paper metadata. No paper text. |
| `data/papers/`, `data/raw/` | Gitignored | Paper text and the Europe PMC XML. `build-data` rebuilds them. |
| `data/questions.jsonl` and its side files | Not committed | `build_questions` rebuilds them from LitXBench. |
| `data/questions_wording_progress.jsonl` | Gitignored | The paid LLM wordings, saved so a rerun after a crash only pays for the rest. |
| `data/cache/contexts/`, `data/cache/embeddings/` | Gitignored | The contexts are sentences about the paper text; the embeddings are a cache. Commands rebuild both. |
| `runs/` | Gitignored | Full answer records. `inspect.html` in a run folder holds paper text. |
| `results/` | Committed | Numbers, question ids and short notes copied from `runs/`. No paper text. |
| `data/silver/` | Committed when written | Three text-free files of the silver pipeline (section 10). Not produced: the pipeline stopped at its calibration. The rest of `data-v2` stays outside the repository. |

## 1. `data/ground_truth.csv` (committed)

One row per expert measurement in LitXBench: 403 rows from 19 gold papers. `uv run alloy-rag build-data` writes
it (`data/ground_truth.py`). It is the committed, readable copy of the ground truth. `build_questions` does not read
the CSV: it builds the same rows again from the `litxbench` package.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `paper_id` | string | LitXBench paper id, made from the DOI. | It is also the file name `data/papers/gold/<paper_id>.md`. |
| `material_id` | string | `<paper_id>#m<n>`; n counts the paper's materials from 0. | The material name is often empty, so this id names every material. |
| `material_name` | string | The material's name in LitXBench, often empty. | - |
| `composition` | string | The composition as a formula. | - |
| `composition_key` | string | Elements sorted, atomic fractions rounded to 3 decimals. | Two spellings of one alloy get one key, so alloys can be matched across papers (see notes). |
| `process` | string | LitXBench's short route, such as `workpiece->press->heat_treatment`. | - |
| `process_events_json` | JSON string | The full processing history: a list of events, each with `kind`, `temperature`, `temperature_unit`, `duration`, `duration_unit` and `description` (free text). | It includes the steps of the input materials, so a question can name the whole state. |
| `level` | string | `material` or `configuration`. | Only `material` rows become questions: a configuration row describes a single phase. |
| `config_name` | string | The configuration's name, when `level` is `configuration`. | - |
| `property` | string | LitXBench property name, such as `grain_size`. | - |
| `value_raw` | string | The value as annotated, such as `39.5` or `>=50`. | It keeps the sign of a bound, which `value_num` drops. |
| `value_num` | number or empty | The numeric value. | - |
| `qualifier` | string | `EXACT`, `APPROXIMATE`, or a bound such as `ABOVE_OR_EQUAL`. | Only EXACT and APPROXIMATE rows become questions: a bound has no single answer value. |
| `unit` | string | The unit, in the spelling of the `pint` library (`micrometer`, `megapascal`). | The scorer converts answers into it with `pint`. |
| `source` | string | The annotator's pointer into the paper: a table, a figure, a section title or a quote. | The scorer finds the gold chunk from it. |
| `source_type` | string | `table`, `figure`, `section`, `quote` or `none`, derived from `source`. | Each type has its own rule for finding the gold chunk. |
| `test_temperature` | string | Test temperature, such as `23.0`; empty when the paper gives none. | These four columns tell apart several values of one property for one material. |
| `test_temperature_unit` | string | `degree_Celsius` or `kelvin`. | (same) |
| `statistic` | string | `mean`, `upper`, `lower`, `percentile`, or empty. | (same) |
| `measurement_group` | string | Method name and/or percentile, joined by `;`, such as `ASTM E-112 optical comparison;p70`. | (same) |

Worked example for `composition_key`: `CoCrFeNiMo0.2` and `Co-Cr-Fe-Ni-Mo0.2` give the same key, so the collision
rule counts both as a mention of one gold alloy.

Example: row 371, the gold row of question q0267. The events are cut after the first one, and its free text is
replaced.

```json
{"paper_id": "doi_10_3390__met10111466", "material_id": "doi_10_3390__met10111466#m0",
 "material_name": "delta_processed_before_compression", "process": "workpiece->press->heat_treatment",
 "composition": "Ni0.529877Cr0.200754Fe0.194828Nb0.033844Al0.0109858Ti0.0122635Mo0.0174471",
 "composition_key": "Al0.011Cr0.201Fe0.195Mo0.017Nb0.034Ni0.530Ti0.012",
 "process_events_json": "[{\"kind\": \"Press\", \"temperature\": \"980\", \"temperature_unit\": \"degree_Celsius\", \"duration\": \"\", \"duration_unit\": \"\", \"description\": \"<annotator note, trimmed>\"}, ...]",
 "level": "material", "config_name": "", "property": "grain_size", "value_raw": "39.5", "value_num": "39.5",
 "qualifier": "EXACT", "unit": "micrometer", "source_type": "section",
 "source": "3.1. Grains and Grain Boundaries Behavior of the γ-Phase with Delta-Processing",
 "test_temperature": "", "test_temperature_unit": "", "statistic": "", "measurement_group": ""}
```

## 2. `data/distractors.csv` (committed)

One row per Europe PMC candidate paper: 450 rows, of which 150 are kept as distractors. `build-data` writes it
(`data/distractors.py`, `cli.py`) and, on a later run, reads it back and walks the same candidates in the same
order. So a fresh clone gets the same corpus; a live search would drift as new papers appear. The statuses and the
collision rule are in [README.md](README.md#distractorscsv-one-row-per-europe-pmc-candidate-450-rows) and
[Collision rule](README.md#collision-rule).

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `pmcid` | string | Europe PMC id. | It is the file name `data/papers/distractors/<pmcid>.md` and the paper id in chunk ids. |
| `doi`, `title`, `year`, `journal` | string, int | Metadata. Titles are plain text. | `doi` lets the build drop the gold papers themselves (`dropped_gold_doi`). |
| `license` | string | The paper's licence. | Each distractor keeps its own licence. |
| `status` | string | `kept` or the reason it was dropped. | - |
| `n_words` | int | Words in the converted text; 0 when never converted. | Under 1,500 words means a letter or an abstract (`dropped_too_short`). |
| `gold_mentions_max` | int | Mentions of the most frequent gold alloy. | 5 or more means the paper studies a gold alloy (`dropped_collision`). |
| `error` | string | For `dropped_fetch_error` only: exception class and message, at most 120 characters. | - |

```csv
pmcid,doi,title,year,journal,license,status,n_words,gold_mentions_max,error
PMC13512207,10.3390/e28080885,Recent Advances in High-Entropy Alloys.,2026,"Entropy (Basel, Switzerland)",cc by,kept,1799,2,
```

## 3. Paper text: `data/papers/gold/<paper_id>.md` and `data/papers/distractors/<pmcid>.md` (gitignored)

`build-data` writes 19 gold papers and the 150 kept distractors as plain markdown, in one shared format, so that
nothing in the format tells a retriever which paper is gold. The format is described in
[Shared text format](README.md#shared-text-format). The file name without `.md` becomes the `paper_id` of every
chunk. `chunking.load_corpus`, `contextualize` (the whole paper goes into its prompt), the distractor-mention count
in `build_questions` and the data hash in `run_slice` read these files.

## 4. `data/questions.jsonl` (local)

One question per line: 321 questions (292 answerable, 29 unanswerable). `uv run python -m alloy_rag.build_questions
--seed 0` writes it (`questions.py`, `wording.py`). `run_slice` reads it to pick the questions of a split, `score`
and `errors` read it to score, and the oracle row reads the `source` of each question. These questions are the gold
labels for every later score. Two rules matter most: a question must point to exactly one value in its paper, and
it must never contain its own answer.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `qid` | string | `q0001` to `q0321`. | Numbered after a seeded shuffle, so the unanswerable questions are not one block at the end. |
| `paper_id` | string | The gold paper. For an unanswerable question, the paper it was made from. | The split, value@k and the paper-level intervals all go by paper. |
| `material_id` | string | The ground-truth material. | An unanswerable question keeps the material it was made from, so it can be traced. |
| `question` | string | The question text. | It is the only field a real retriever and the answer model see. |
| `property` | string | LitXBench property name. For a property swap, the new property. | - |
| `gold_value` | number or null | The expert value; `null` when unanswerable. | Always a float, because LitXBench stores some values as int. |
| `gold_unit` | string | The unit of `gold_value`, in `pint` spelling. | The scorer converts every answer into this unit before comparing. |
| `qualifier` | string | `EXACT` or `APPROXIMATE`; `""` when unanswerable. | It sets the tolerance: 0.5 % for EXACT, 2 % for APPROXIMATE (such as "~400"). |
| `sibling_values` | list of objects | Sibling values (fields below). | The scorer flags an answer equal to one of them as `wrong_state`, the failure LitXBench is built around. |
| `source` | string | The annotator's pointer, copied from the ground truth; `""` when unanswerable. | The scorer and the oracle row find the gold chunks from it. |
| `source_type` | string | `table`, `figure`, `section`, `quote`, `none`; `""` when unanswerable. | Each type has its own locating rule; `none` locates nothing. |
| `figure_only` | bool | `true` when `source_type` is `figure`. | A value that only a plot shows cannot be read from text, so these questions stay out of the headline. |
| `answerable` | bool | `false` for the 29 made-up questions. | On those, a correct system must abstain. |
| `split` | string | `dev` or `test`, by paper: 6 dev papers, 13 test papers. | Dev is for tuning. The test analysis was pre-registered before the first test run. |
| `composition` | string | The alloy name the question uses. | Written as the paper writes it, because search cannot match a name the paper never uses. |
| `composition_formula` | string | The ground-truth formula. | Its composition key counts `distractor_alloy_mentions`. |
| `alloy_name_source` | string | How `composition` was chosen: `hand_alias`, `exact`, `closest` or `formula`. | See notes. |
| `process_text` | string | The full process history, steps joined by ", then ". | Two states often differ in one step only, so the question must name every step. |
| `conditions` | string | Test temperature, method and statistic, such as `tested at 23 °C`; `""` when none. | They tell apart several values of one property for one material. |
| `wording` | string | `llm`, `template` or `template_fallback`. | All 321 are `llm`. A wording that fails the checks twice keeps the template. |
| `wording_note` | string | Why the last failed LLM attempt failed; `""` when none failed. | - |
| `unanswerable_kind` | string | `temperature_shift`, `property_swap`, or `""`. | - |
| `distractor_alloy_mentions` | int or null | How many kept distractors mention this alloy; `null` before `build-data` has run. | The collision rule keeps papers with 1 to 4 mentions, so the alloy can appear outside its paper. |

Each item of `sibling_values` has `value` (number), `unit` (the sibling's unit; the scorer converts it into
`gold_unit` too), and the sibling's own `process_text` and `conditions`, which show which state the value belongs
to (`errors` writes them into its "why").

Notes:
- **Ambiguous rows.** When two rows of one paper would get the very same question (same alloy name, process,
  property and conditions), all of them are dropped (19 rows): there is no fair way to pick one.
- **Siblings.** Every in-scope row of the same paper with the same alloy name and property, except the row itself
  (same material and same conditions). Dropped rows count too, because their value is still in the paper. A
  temperature shift gets every real value as a sibling; a property swap gets an empty list (never measured).
- **Alloy names** (269 `exact`, 49 `hand_alias`, 3 `formula`). `hand_alias`: a hand-written name such as
  `Inconel 718 (IN718)`. `exact`: the paper's most frequent spelling of this composition, for example
  `Al15Li35Mg48Ca1Si1` where the computed formula is `Al15Li35Mg48CaSi`. `closest`: the paper's nearest formula,
  if the atomic fractions differ by at most 0.10 in sum. `formula`: the computed formula.
- **Wording checks** (`wording.py`). The question must hold the composition exactly, every process step, every
  number of the process and conditions, end with "?" and be at most 400 characters long. It must not state the gold
  value. Worked example: when the answer is 72, "annealed for 72 h" passes, because the process needs that 72; a
  second 72 in the question fails.
- **Unanswerable questions.** Each starts from a real question and changes one thing. A temperature shift moves the
  last process temperature that is not melting or casting. It tries +50, −50, +100, −100, … and takes the first
  temperature that the paper never writes for this alloy (in a process step or as a test temperature). A property
  swap asks for a common property (Vickers hardness, density, Young's modulus, compressive yield strength, ultimate
  tensile strength or fracture toughness) from a family the paper never measured for this alloy. The distractor
  papers are not checked, so one could, rarely, answer a made-up question.

Example 1, answerable: q0267 (16 siblings, 14 cut).

```jsonc
{
  "qid": "q0267", "paper_id": "doi_10_3390__met10111466", "material_id": "doi_10_3390__met10111466#m0",
  "question": "What is the grain size, in micrometers, of Inconel 718 (IN718) after pressing at 980 °C, then cutting, then etching, then solution heat treatment at 1100 °C for 1 h, then water quenching, then annealing at 900 °C for 24 h, then water quenching?",
  "property": "grain_size", "gold_value": 39.5, "gold_unit": "micrometer", "qualifier": "EXACT",
  "sibling_values": [
    {"value": 127.0, "unit": "micrometer", "process_text": "pressing at 980 °C, then cutting, then etching, then solution heat treatment at 1100 °C for 1 h, then water quenching, then annealing at 900 °C for 24 h, then water quenching", "conditions": "mean value"},
    {"value": 90.0, "unit": "micrometer", "process_text": "<the same process as the question>", "conditions": "mean value"}
    // 14 more siblings, cut
  ],
  "source": "3.1. Grains and Grain Boundaries Behavior of the γ-Phase with Delta-Processing", "source_type": "section",
  "figure_only": false, "answerable": true, "split": "test", "composition": "Inconel 718 (IN718)",
  "composition_formula": "Ni0.529877Cr0.200754Fe0.194828Nb0.033844Al0.0109858Ti0.0122635Mo0.0174471",
  "alloy_name_source": "hand_alias",
  "process_text": "pressing at 980 °C, then cutting, then etching, then solution heat treatment at 1100 °C for 1 h, then water quenching, then annealing at 900 °C for 24 h, then water quenching",
  "conditions": "", "wording": "llm", "wording_note": "", "unanswerable_kind": "", "distractor_alloy_mentions": 11
}
```

The paper reports more than one grain size after the same treatment. The gold value is 39.5 μm, and the sibling
list holds 127 μm and 90 μm, the means of two other materials with the same process text. An answer of 127 μm is
therefore scored `wrong_state`, not just wrong. The question does not say which mean it asks for, so 127 μm is a
second valid reading. The scoring stays as pre-registered; [RESULTS.md, section 7](../analysis/RESULTS.md#7-checking-the-questions-50-random-questions)
says what it costs (about 0.6 points for some rows).

Example 2, unanswerable (temperature shift): q0172. The real material was sintered at 1150 °C. The question moves
that step to 1200 °C (+50), which the paper never uses for this alloy. The real value at 1150 °C becomes the only
sibling.

```json
{"qid": "q0172", "paper_id": "doi_10_3390__met9030351", "material_id": "doi_10_3390__met9030351#m2",
 "question": "What is the bending fracture strain, in percent, of the Fe24.1Co24.1Cr24.1Ni24.1Mo3.6 alloy produced by planetary milling for 20 h, then spark plasma sintering at 1200 °C for 480 s, then grinding, then polishing?",
 "property": "fracture_strain_bending", "gold_value": null, "gold_unit": "percent", "qualifier": "",
 "sibling_values": [{"value": 2.3, "unit": "percent", "process_text": "planetary milling for 20 h, then spark plasma sintering at 1150 °C for 480 s, then grinding, then polishing", "conditions": ""}],
 "source": "", "source_type": "", "figure_only": false, "answerable": false, "split": "test",
 "composition": "Fe24.1Co24.1Cr24.1Ni24.1Mo3.6", "composition_formula": "Fe24.1Co24.1Cr24.1Ni24.1Mo3.6",
 "alloy_name_source": "exact", "process_text": "<the question's process, with 1200 °C>", "conditions": "",
 "wording": "llm", "wording_note": "", "unanswerable_kind": "temperature_shift", "distractor_alloy_mentions": 0}
```

### Side files of `build_questions` (local)

- `questions_dropped.csv`: the rows that could not become a fair question. Columns: `row_id` (the row's number in
  `ground_truth.csv`, counted from 0, header not counted), `reason` (`ambiguous` or `no_process`), `paper_id`,
  `material_id`, `property`, `value_raw`, `conditions`, `process_text`.
- `questions_review.csv`: 50 random answerable questions for a hand check. Columns: `qid`, `question`,
  `composition`, `process_text`, `conditions`, `property`, `gold_value`, `gold_unit`, and empty `ok` and `note`.
- `questions_meta.json`: `seed`, `seed_used` (the split seed that was used: the next seed is tried while the dev
  papers hold fewer than 80 answerable questions), `dev_paper_ids`, `counts` (by split, by kind, wording, alloy
  name source and mentions), and `cost`.
- `questions_cost.json` (with `--llm` only): `model`, `calls`, `input_tokens`, `output_tokens`, `est_usd`.

## 5. Chunks: the `Chunk` dataclass (in memory)

Chunks are not saved to a file. `chunking.load_corpus` cuts every paper in `data/papers/` each time a command needs
them (`run_slice`, `score`, `errors`, `inspect`, `contextualize`, `sweep`). It returns them sorted by `chunk_id`, so
every run sees them in the same order. The real corpus has 5,121 section chunks: 4,632 text, 489 table.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `chunk_id` | string | `<paper_id>::<n>`; n has 4 digits and counts from `0000` in document order. | The paper is readable from the id alone (the scorer's `other_paper` uses this). With 4 digits, id order is document order. |
| `paper_id` | string | The paper file name without `.md`. | - |
| `section` | string | The `## ` heading the chunk sits under; `(front)` before the first heading. | It goes into the header, and the gold locator matches section sources against it. |
| `kind` | `text` or `table` | Whether the chunk is a table with its caption. | The table rule of the gold locator needs a `table` chunk that starts with its caption. |
| `header` | string | `[Paper: <title> \| Section: <section>]`; the title is the paper's first `## ` heading. | A table that never names its alloy can still be found through the alloy in the paper title. |
| `body` | string | The chunk's own text. | The 400-token limit counts the body only. `body_sha` and the corpus hash cover the body. |
| `context` | string | The LLM-written sentence; `""` unless `run_slice --contexts` fills it in. | See section 6. |
| `oversize` | bool | The body is over 400 estimated tokens. | Only a table or a single long paragraph can be, because neither is ever split (462 chunks). |

`index_text` is a property, not a stored field: the header, the context (if any) and the body, joined by line
breaks. It is the text that BM25 (keyword search) and the dense retriever (search by embedding similarity) index,
and the text the answer model reads.

How chunks are cut:
- **Section chunks (the default).** Text is cut only between paragraphs, never across a `## ` heading, and packed
  up to 400 tokens (estimated as 1.3 per word, so no tokenizer is needed). A table is never split: its caption and
  all its rows form one chunk, even when that is larger, because most answers in this evaluation sit in tables.
- **Fixed windows (`--chunking fixed`, a comparison row).** Windows of about 300 tokens that ignore the structure
  and can cut a table in two ([details](README.md#the-comparison-rows)). The ids have the same form, so
  `--contexts` refuses fixed windows: a context written for `<paper>::0003` would attach to other text.
- **Table-row entries (v2 switch `table_rows=1`).** One extra index entry per table row, with the id
  `<table id>#r<n>`. These entries never leave the retriever: a hit on a row counts as its table.

Example: one of the four gold chunks of q0267.

```json
{"chunk_id": "doi_10_3390__met10111466::0009", "paper_id": "doi_10_3390__met10111466", "kind": "text",
 "section": "3.1. Grains and Grain Boundaries Behavior of the γ -Phase with Delta-Processing",
 "header": "[Paper: EBSD Study of Delta-Processed Ni-Based Superalloy | Section: 3.1. Grains and Grain Boundaries Behavior of the γ -Phase with Delta-Processing]",
 "body": "<paper text, not committed>", "context": "<context written by Claude Haiku 5.5, not shown>", "oversize": false}
```

The source of q0267 is a section title, so every chunk of section 3.1 is gold: `::0009` to `::0012`. The source
writes "γ-Phase" and the section heading writes "γ -Phase". The locator still matches them, because it compares
the section number "3.1", not the title.

## 6. Contexts cache: `data/cache/contexts/<model>-<hash>.jsonl` (gitignored)

One line per section chunk, with one or two sentences that place the chunk in its paper (Anthropic's "contextual
retrieval"). `uv run python -m alloy_rag.contextualize --data data` writes it with Claude Haiku 5.5; each call
holds the whole paper. `run_slice --contexts PATH` and `sweep --contexts PATH` read it and put each sentence between
the chunk's header and its body.

**The file name.** The real file is `claude-haiku-5-5-eb895bc560dee699.jsonl`: the model, then the corpus hash.
The corpus hash covers every chunk id and body of the section chunks (not the contexts), so a changed corpus or a
changed chunking gets a new file. A section-chunk run records the same hash in `config.json`, under
`corpus.sha256`.

**`body_sha`.** The first 12 hex characters of the SHA-256 of the chunk body the context was written for. A
context counts only when its `body_sha` matches the chunk's body now. Worked example: a paper is edited after the
contexts were written, and its chunk `<paper>::0003` now holds the text that `::0004` held before. The id still
matches, but the hash does not, so the old context is dropped. `run_slice` stops when fewer than 99 % of the chunks
get a matching, non-empty context.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `chunk_id` | string | The chunk. | Contexts are keyed by section chunk id. A later line for the same chunk replaces an earlier one. |
| `context` | string | The sentence; `""` after a refusal, an empty reply or an error. | - |
| `model` | string | The model that wrote it. | - |
| `input_tokens`, `output_tokens` | int | Tokens of this call. | For the cost estimate. |
| `cache_creation_input_tokens`, `cache_read_input_tokens` | int | Tokens written to and read from the prompt cache. | The paper is cached, so only the first chunk of a paper pays the full input price. |
| `stop_reason` | string or null | `end_turn`, `refusal`, …; `null` for a failed attempt. | A rerun skips chunks with a non-null `stop_reason` and asks again for the others. |
| `error` | string or null | What went wrong, or `null`. | - |
| `thinking` | string | `disabled` or `default`: which thinking mode answered. | If the API rejects `thinking: disabled`, the call is made again in the default mode. |
| `body_sha` | string | See above. | See above. |

Example (the real file has 5,121 lines, all with `thinking` `disabled` and no error):

```json
{"chunk_id": "doi_10_3390__met10111466::0009", "context": "<context written by Claude Haiku 5.5, not shown>",
 "model": "claude-haiku-5-5", "input_tokens": 826, "output_tokens": 122, "cache_creation_input_tokens": 0,
 "cache_read_input_tokens": 8590, "stop_reason": "end_turn", "error": null, "thinking": "disabled",
 "body_sha": "27d122fb6bd7"}
```

## 7. Embeddings cache: `data/cache/embeddings/` (gitignored)

The dense retrievers save the vector of every chunk as one `.npy` file, so a later run over the same texts loads
them instead of embedding the corpus again (about 3 to 4 minutes on the CPU). The name is
`<model>-<device>-<hash>.npy`, for example `BAAI--bge-small-en-v1.5-cpu-40ec4b632eed95e6.npy`:
- **model:** the embedding model, with `/` written as `--`.
- **device:** such as `cpu` or `mps`, because a GPU can give slightly different vectors than the CPU.
- **hash:** the first 16 hex characters of one SHA-256 over every chunk's `index_text`, in order. Adding contexts
  changes the text, so contextual vectors get a file of their own. In the real cache, `23453076a5334d83` is the
  section chunks without contexts, `40ec4b632eed95e6` the same chunks with contexts, and `1b736f949623341f` the
  fixed windows. v2 table-row entries get a second file, so switching them on never embeds the chunks again.

## 8. A run folder: `runs/<run>/` (gitignored)

`run_slice` writes `config.json`, `answers.jsonl`, `timing.jsonl` and `cost.json`; each answer line is appended as
soon as its question is done, so a rerun with the same `--run-id` resumes the run. `score --run` adds `scores.jsonl`
and `summary.json`, and `errors --run` adds `errors.json` and `errors.md`. The oracle row also writes
`skipped.jsonl` (`qid`, `reason`), and `inspect --html` writes `inspect.html`, which holds paper text.

### `config.json`

What the run was. The resume guard, `score`, `errors` and the A/A check (two runs of one config, whose gap is the
noise floor) read it.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `args` | object | Every command-line option: `data`, `split`, `limit`, `k`, `retriever`, `chunking`, `dense_weight`, `family_names` and `retry_k` (runs from 2026-12-17 on), `contexts`, `v2`, `prereg`, `device`, `cache_dir`, `llm`, `effort`, `run_id`, `runs_dir`. | A resume is refused when a setting that changes answers differs. `limit` is not checked. |
| `data_sha256` | string | Hash of `questions.jsonl` and every paper file. | A resume is refused, and the scorer warns, when the data changed. |
| `code_sha256` | string | Hash of the modules that decide an answer line (`answer.py`, `retrieval.py`, `chunking.py`, …). | A git commit misses uncommitted edits, and a new commit may change only tests or docs. The scorer is left out, so editing it never blocks resuming a paid run. |
| `git_commit` | string | The commit, with `-dirty` for uncommitted changes, or `unknown`. | - |
| `corpus` | object | `papers`, `chunks`, `oversize_chunks`, `sha256` (the corpus hash). | The scorer warns when it loads another corpus: the chunk ids could then name other text. |
| `model` | string or null | The answer model; `null` without `--llm`. | - |
| `device` | string | Where the embedding models ran. | A GPU can embed slightly differently, and so retrieve other chunks. |
| `contexts` | object or null | `path`, `sha256` of the file, `n_with_context`. | Runs compare contexts by file hash, so a copy at another path is no difference. |
| `agent` | object or null | `max_searches`, `search_k`, `max_turns` (agent row only). | A resume must keep the agent's limits. |
| `v2` | object or null | The six v2 switches (v2 row only): `embedder`, `context_in`, `neighbours`, `fusion`, `table_rows`, `query_expansion`. | `args.v2` writes them in one fixed order, so `neighbours=1,embedder=large` and `embedder=large,neighbours=1` are the same run for the resume guard. |
| `prereg` | object or null | `path`, `sha256`, `commit` of the pre-registration (v2 test run only). | A v2 test run opens only with a committed pre-registration of its exact settings. |
| `embedding_truncated` | object or null | `chunks` and `share` cut short by the embedding model (and `rows` for v2); `null` for runs with no embedding model. | The model reads at most 512 tokens and silently drops the rest. On test, 1,588 chunks (31 %) were cut with contexts, and 610 (12 %) without. |

The oracle row also gets `oracle_skipped`, the number of questions with no located gold chunk. Runs made before a
setting existed have no key for it (the `test-hybrid-ctx` config has no `v2` or `prereg`). The published history
was rewritten before release, so `git_commit` holds ids from before the rewrite; RESULTS.md maps the one that matters
([section 6](../analysis/RESULTS.md#one-pre-registered-test-run)).

Example: the v2 test run (`test-v2-best`).

```json
{
  "args": {"data": "data", "split": "test", "limit": null, "k": 10, "retriever": "v2", "chunking": "section",
           "dense_weight": 1.0, "contexts": "data/cache/contexts/claude-haiku-5-5-eb895bc560dee699.jsonl",
           "v2": "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1",
           "prereg": "analysis/PREREGISTRATION-v2-test.md", "device": "mps", "cache_dir": "data/cache/embeddings",
           "llm": true, "effort": "low", "run_id": "test-v2-best", "runs_dir": "runs"},
  "data_sha256": "ac5c02ca03008e2b", "code_sha256": "382ef2e49079723f",
  "git_commit": "b457751048c7d579c7d5e5e014c10893e8a905db",
  "corpus": {"papers": 169, "chunks": 5121, "oversize_chunks": 462, "sha256": "eb895bc560dee699"},
  "model": "claude-opus-5-5", "device": "mps", "agent": null,
  "contexts": {"path": "data/cache/contexts/claude-haiku-5-5-eb895bc560dee699.jsonl", "sha256": "941aa61f753b1c36", "n_with_context": 5121},
  "v2": {"embedder": "large", "context_in": "both", "neighbours": 1, "fusion": "rrf", "table_rows": 0, "query_expansion": 1},
  "prereg": {"path": "analysis/PREREGISTRATION-v2-test.md", "sha256": "1353231298a58e9b", "commit": "b457751048c7d579c7d5e5e014c10893e8a905db"},
  "embedding_truncated": {"chunks": 1588, "share": 0.3101, "rows": 0}
}
```

### `answers.jsonl`

One line per question: what was retrieved and, with `--llm`, what the answer model said. `score`, `errors` and
`inspect` read it. It holds no timings, so two identical runs give the same lines, apart from the model's own
output. A run without `--llm` has only the first five fields.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `qid`, `paper_id` | string | The question and its gold paper. | - |
| `retrieved_chunk_ids` | list of strings | The chunks given to the model, best first. | The scorer reads the first k of this list for hit@k and value@k. |
| `retrieved_scores` | list of numbers | One score per chunk, rounded to 6 decimals (see notes). | - |
| `gold_paper_chunks` | int | How many retrieved chunks come from the gold paper (the first k for v2, the agent and a second try). | `run_slice` prints from it how often search reached the gold paper. |
| `value` | number or null | The answer; `null` with "not found" or with no answer. | One number, the central value for "840 ± 1". |
| `unit` | string or null | The unit as the paper writes it, such as `μm`. | The scorer converts it into the gold unit. |
| `cited_chunk_ids` | list of strings | The chunks the model says hold the value. | Checked by `citation_ok`. |
| `not_found` | bool or null | `true`: the model abstained. `null`: the answer step failed. | A failed call is never mistaken for the model saying "not found". |
| `dropped_cited_ids` | list of strings | Cited ids that were not among the given chunks. | They are removed from `cited_chunk_ids`, because a citation must point to an excerpt the model saw. |
| `model` | string | The model id the API returned. | The answer model is fixed: the evaluation compares retrievers, not readers. |
| `input_tokens`, `output_tokens` | int | Tokens, summed over every call (a retry, or every agent turn). | So `cost.json` is exact. |
| `cache_creation_input_tokens`, `cache_read_input_tokens` | int | Tokens written to and read from the prompt cache. | The API counts them apart from `input_tokens`, so the four never overlap. |
| `stop_reason` | string or null | `end_turn`, `refusal`, `max_tokens`; `tool_use` for the agent; `null` after a failed call. | A refusal is kept with a null answer and counted on its own, never retried with another model. |
| `error` | string or null | `null`, or the error class and message (at most 300 characters). | - |

A run with `--retry-k` adds `tries`: 1, or 2 when the first answer was "not found" and the question was asked again with
more chunks. The line then holds the second answer and the chunks of the second call (so more than k), and the tokens of
both calls. `gold_paper_chunks` still counts the first k. The first answer is not kept, since it is always "not found",
also when the second call failed (then `error` says so).

The agent row (`--retriever agent`) adds `search_queries` (the queries of its searches), `n_searches` and
`n_turns` (model replies). Its `retrieved_chunk_ids` is the union of its searches, each id once, in the order it
first came back. It has no `retrieved_scores`, because scores of different searches cannot be compared.

Notes:
- **`retrieved_scores` by row.** BM25: the BM25 score. Dense: the cosine similarity. Hybrid: the RRF score
  (reciprocal rank fusion: each list adds `weight / (60 + rank)`, so only ranks count). Rerank: the cross-encoder
  score. Oracle and whole paper: always 1. v2 neighbour chunks: 0, because they were added, not searched.
- **Longer lists.** v2 with `neighbours=1` returns up to k + 10 chunks, and a second try `--retry-k` chunks. The oracle returns exactly the gold chunks,
  and the whole-paper row every chunk of the gold paper. The closed-book row returns none.

Example: q0267 in the hybrid row (`test-hybrid`). The gold chunks `::0009` to `::0012` were not retrieved; the model
read the table in `::0007` and answered a sibling value.

```json
{"qid": "q0267", "paper_id": "doi_10_3390__met10111466",
 "retrieved_chunk_ids": ["doi_10_3390__met10111466::0002", "PMC12693294::0003", "doi_10_3390__met10111466::0006",
   "doi_10_3390__met10111466::0005", "PMC13077071::0002", "doi_10_1155__2019__2157592::0012",
   "doi_10_3390__met10111466::0007", "PMC12156431::0009", "PMC13515448::0017", "PMC12156431::0006"],
 "retrieved_scores": [0.031778, 0.030835, 0.029514, 0.027888, 0.027118, 0.027072, 0.027013, 0.025382, 0.023122, 0.023037],
 "gold_paper_chunks": 4, "value": 127.0, "unit": "μm",
 "cited_chunk_ids": ["doi_10_3390__met10111466::0007", "doi_10_3390__met10111466::0005"], "not_found": false,
 "dropped_cited_ids": [], "model": "claude-opus-5-5", "input_tokens": 7295, "output_tokens": 180,
 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "stop_reason": "end_turn", "error": null}
```

The same question in the agent row (`test-agent`): one search of 5 chunks, two model turns, the same answer.
Almost all input tokens were written to or read from the prompt cache. The answer fields are cut here.

```jsonc
{"qid": "q0267", "paper_id": "doi_10_3390__met10111466", "retrieved_chunk_ids": ["doi_10_3390__met10111466::0005", "..."],
 "gold_paper_chunks": 3, "value": 127.0, "unit": "μm", "input_tokens": 6, "output_tokens": 659,
 "cache_creation_input_tokens": 3122, "cache_read_input_tokens": 2267, "stop_reason": "tool_use", "error": null,
 "search_queries": ["IN718 grain size solution 1100 °C 1 h annealed 900 °C 24 h"], "n_searches": 1, "n_turns": 2}
```

A "not found" answer (q0172 in `test-hybrid-ctx`, the right answer to an unanswerable question) has
`"value": null, "unit": null, "cited_chunk_ids": [], "not_found": true`.

### `scores.jsonl`

One line per question, written by `score --run` (`scoring.py`) together with `summary.json`. `errors`, `--paired`
and `--aa` read it. Every check is a plain rule, with no LLM judge, so each score can be traced to its cause. A
run without `--llm` gets the first 13 fields only.

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `qid`, `split`, `source_type`, `answerable`, `figure_only` | copied | From the question. | The summary groups by them and keeps figure-only questions apart. The paper is joined from `questions.jsonl` by qid. |
| `gold_chunk_ids` | list of strings | The located gold chunks, found from `source`. | The oracle row uses the same code, so both always agree on which chunks are gold. |
| `gold_chunk_found` | bool | At least one gold chunk was located. | hit@k exists only where it is true: 81 of 175 answerable test questions. |
| `hit1`, `hit5`, `hit10` | bool or null | A gold chunk is in the first 1, 5, 10 retrieved. | `null` when no gold chunk was located, or k is above the run's k (see notes). |
| `value1`, `value5`, `value10` | bool or null | A first-k chunk from the gold paper writes the gold value as a number. | Needs no located gold chunk, so it covers every answerable question. `null` for unanswerable and figure-only questions. |
| `correct` | bool | Answerable: no abstention, and the value, in the gold unit, is within the tolerance. Unanswerable: the model abstained. | - |
| `wrong_state` | bool | Answerable, not correct, and the value equals a sibling value. | The failure LitXBench is built around. |
| `citation_ok` | bool or null | A cited chunk writes the answered number. `null` with no value. | - |
| `other_paper` | bool or null | The answer cites at least one chunk, and all of them come from other papers. | Distractors that mention a gold alloy could mislead the model. |
| `wrong_other_paper` | bool or null | Answerable, not correct, and `other_paper`. | - |
| `abstained` | bool | `not_found` is `true`. | An answer with `not_found` is an abstention, even if it also gives a value. |
| `false_abstain` | bool | Answerable and abstained. | - |
| `refusal`, `error` | bool | `stop_reason` was `refusal`; `error` was set. | A refusal or a failed step has no value, so it is wrong and never abstains. |
| `unit_assumed` | bool | The answer gave no unit, so the value was taken to be in the gold unit. | - |
| `unit_error` | bool | The unit cannot be read, or measures something else. | The value is then treated as missing, so the answer is wrong. |

Notes:
- **Why hit@k is null.** "Not measured" is not a miss, so a null is left out of the mean. It is null when the gold
  chunk could not be located (every unanswerable question, every `none` source, and any source that matched no
  chunk), and for k above the run's k. The closed-book, oracle and whole-paper rows rank nothing, so all their
  hit@k and value@k are null.
- **value@k is a proxy.** It can count a number written for something else, and it misses a value written in
  another unit ([details](README.md#scoring-score)).
- **`correct` and accuracy.** `correct` is set for every question, but `accuracy` in `summary.json` is the share of
  correct answers over the answerable questions only. The unanswerable ones give `abstention_accuracy`.

Example: q0267 in the hybrid row. In `test-hybrid-ctx`, gold chunk `::0009` came back at rank 10, so `hit10` and
`value10` are `true` there, and the answer 39.5 μm is `correct`.

```json
{"qid": "q0267", "split": "test", "source_type": "section", "answerable": true, "figure_only": false,
 "gold_chunk_ids": ["doi_10_3390__met10111466::0009", "doi_10_3390__met10111466::0010",
   "doi_10_3390__met10111466::0011", "doi_10_3390__met10111466::0012"],
 "gold_chunk_found": true, "hit1": false, "value1": false, "hit5": false, "value5": false, "hit10": false,
 "value10": false, "correct": false, "wrong_state": true, "citation_ok": true, "other_paper": false,
 "wrong_other_paper": false, "abstained": false, "false_abstain": false, "refusal": false, "error": false,
 "unit_assumed": false, "unit_error": false}
```

q0172 (unanswerable, abstained) shows the null cases: `"gold_chunk_ids": []`, `"gold_chunk_found": false`, every
`hit` and `value` field `null`, `"correct": true`, `"abstained": true`, and `citation_ok`, `other_paper` and
`wrong_other_paper` `null` because there is no value.

### `summary.json`, `cost.json`, `timing.jsonl`

- `summary.json` (`score --run`): `run`, `retriever`, `k`, `split`, `closed_book`, `cost_usd`; `by_split`, the
  headline metrics (accuracy, hit@k, value@k, wrong_state_rate, …); `ci_paper`, their 95 % intervals from
  resampling whole papers, the ones to report; `ci_question`, from resampling single questions, too narrow and kept
  only for comparison; `ci_settings`; `figure_only`, the same metrics for figure-only questions; `by_source_type`;
  `warnings`. Each interval holds `point`, `lo`, `hi`, `n_skipped`, `n_clusters` and `n_rows`. A rate of 0 % or
  100 % gives an interval of zero width, so it also gets `wilson` (`k`, `n`, `lo`, `hi`, `note`), an interval that
  treats questions as independent.
- `cost.json` (`run_slice`): `model`, the four token counts summed over the run, and `est_usd`, priced at $4
  (input), $20 (output), $5 (cache write) and $0.20 (cache read) per million tokens. Example (`test-hybrid-ctx`):
  `{"model": "claude-opus-5-5", "input_tokens": 1639240, "output_tokens": 11780, "cache_creation_input_tokens": 0,
  "cache_read_input_tokens": 0, "est_usd": 6.7926}`.
- `timing.jsonl` (`run_slice`): one `{"qid": "q0002", "seconds": 0.2216}` per question: the retrieval time, or, for
  the agent row, the whole question.

### `errors.json`

`errors --run` (`errors.py`) gives every failed headline question exactly one failure type: the first rule in
`RULES` that matches. The top-level keys are `run`, `retriever`, `chunking`, `k`, `model`, `split`, `closed_book`,
`rules` (the types in rule order), `n_headline`, `n_failures`, `totals` (failures per type), `by_source_type`,
`questions`, `figure_only` (`n`, `n_failures`, `totals`, `questions`, for the figure-only questions) and
`warnings`. `questions` maps each headline qid to its `type` and `source_type`. A success has the type `correct`
or `correct_abstention`. A failure also has a one-line `why` and `value_elsewhere_in_retrieved`: a retrieved chunk
of the gold paper that is not a located gold chunk writes the gold value. It is noted, never counted, because on
dev every such chunk wrote the number for something else.

```json
"q0002": {"type": "gave_up_answer_not_retrieved", "source_type": "quote",
          "why": "the model answered \"not found\", and no retrieved chunk writes the gold value 500; the scorer could not locate a gold chunk (source type \"quote\")",
          "value_elsewhere_in_retrieved": false}
```

## 9. Sweep outputs: `runs/<sweep>/` (gitignored)

`uv run python -m alloy_rag.sweep` searches every dev question with each row of a grid and measures retrieval only,
with no API call. It writes:
- `sweep.json`: `note`, `papers_note`, `grid`, `split`, `device`, `data`, `data_sha256`, `code_sha256`,
  `contexts`, `cache_dir`, `bootstrap`, `rows` and `comparisons`. Each row holds the stamp a rerun must match to
  skip it (`settings`, `k`, `device`, `contexts_sha256`, `data_sha256`, `code_sha256`), then `label`, `models`,
  `truncated`, `seconds`, `metrics` and `questions`. A question's scores are the scorer's own row plus `paper_id`,
  `first_gold_rank`, `hit_ctx` and `value_ctx` (hit and value over the whole returned list), `rr` (1 / rank of the
  first gold chunk in the top 10, or 0), `n_chunks` and `n_index_tokens`.
- `sweep.md`: one table in grid order, never sorted best-first. Copies are in `results/v2-sweep-dev*.md`.
- `retrieved/<row>.jsonl`: one line per question with `qid`, `retrieved_chunk_ids` and `retrieved_scores`, as in
  `answers.jsonl`.

## 10. Silver papers and the test2 split (data-v2)

These files come from the silver pipeline (commands and rules in [README.md](README.md#silver-papers-and-the-test2-split)).
`DATA` is `/Users/aviad/Documents/alloy-rag/data-v2`, a copy of the built `data/` folder that lives outside this
repository. The labels of these files are **silver**: written by Claude Opus 5.5 and checked blind by GPT-6.2-Astra,
not by experts. The examples below use invented ids and numbers in the right shape, and no text from any paper.
The pipeline stopped at its calibration ([RESULTS.md, section 8](../analysis/RESULTS.md#8-growing-the-test-set-with-silver-papers)),
so the `data/silver/` files and the test2 files below were never written; this section documents their shape.

| Path | In git? | Why |
| --- | --- | --- |
| `data/silver/silver_ground_truth.csv`, `data/silver/test2_questions.jsonl`, `data/silver/candidates.csv` | Committed | Text-free copies of the three files below that `promote` writes (section 10.1 to 10.3). |
| `results/silver-calibration.md` | Committed | Numbers, paper ids and field names only. |
| `DATA/questions.jsonl`, `DATA/papers/`, `DATA/distractors.csv`, `DATA/cache/` | Not committed | The corpus the test2 runs read. It holds paper text. |
| `DATA/silver/` (everything else in this section) | Not committed | Record files, raw papers and model output about paper text. |

Every record file of `DATA/silver/` is JSON Lines. A step appends one line per finished paper (or question), and a
later line of the same paper replaces the earlier one. A cut-off last line is dropped with a warning.

### 10.1 `data/silver/silver_ground_truth.csv` (committed)

The ground truth of the promoted papers, written by `promote`. It has the same columns as `ground_truth.csv`
(section 1), one row per measurement, but text-free: every event description in `process_events_json` is empty, and
`source` follows the rule of section 10.2. It exists so that anyone can check the test2 labels from git.
Rebuilding it needs the paid steps again. Silver rows write their process as the list in `process_events_json`, so
`process` is always empty.

It holds **every** row of a promoted paper, including rows that never became a question and rows whose question
failed the check. The checked labels are the questions of `test2_questions.jsonl` whose `kept` is `true`: those
are the ones in `DATA/questions.jsonl`.

```json
{"paper_id": "PMC1234567", "material_id": "PMC1234567#m0", "material_name": "", "process": "",
 "composition": "CoCrFeNiMo0.2", "composition_key": "Co0.238Cr0.238Fe0.238Mo0.048Ni0.238",
 "process_events_json": "[{\"kind\": \"Annealing\", \"temperature\": \"700\", \"temperature_unit\": \"degree_Celsius\", \"duration\": \"72\", \"duration_unit\": \"hour\", \"description\": \"\"}]",
 "level": "material", "config_name": "", "property": "yield_strength_tension", "value_raw": "~400", "value_num": "400",
 "qualifier": "APPROXIMATE", "unit": "megapascal", "source_type": "table", "source": "Table 2",
 "test_temperature": "23", "test_temperature_unit": "degree_Celsius", "statistic": "", "measurement_group": ""}
```

### 10.2 `data/silver/test2_questions.jsonl` (committed)

Every checked question of every paper that reached the check, written by `promote`. It has the fields of section 4,
plus these:

| Field | Type | Meaning | Why it is this way |
| --- | --- | --- | --- |
| `split` | string | Always `test2`. | `run_slice --split test2` picks these questions, and treats the split like `test`. |
| `labels` | string | Always `silver`. | The scorer and every printout use it to keep silver apart. The old questions have no `labels` field, and count as `litxbench`. |
| `check` | object or null | The blind check of GPT-6.2-Astra: `value`, `unit`, `not_found`, `passed`, `reason`. | `passed` is the check verdict. GPT's `where` is left out, because it often quotes the paper. |
| `kept` | bool | `true` when the question is in `DATA/questions.jsonl`. | A question can pass while its paper fails, and then it is not kept. |

Only a question with a finished check is in the file. `source` is text-free: a table or figure keeps only its leading
pointer (`Table 2 shows ...` becomes `Table 2`), a section is kept only when it is a heading of the paper itself, and
anything else is the word `quote`, with `source_type` set to `quote` too. Before it writes, `promote` stops with an
error when a committed field holds 8 words in a row from its paper.

```json
{"qid": "q0322", "paper_id": "PMC1234567", "material_id": "PMC1234567#m0", "question": "<question, not shown>",
 "property": "yield_strength_tension", "gold_value": 400.0, "gold_unit": "megapascal", "qualifier": "APPROXIMATE",
 "sibling_values": [], "source": "Table 2", "source_type": "table", "figure_only": false, "answerable": true,
 "split": "test2", "labels": "silver", "composition": "CoCrFeNiMo0.2", "composition_formula": "CoCrFeNiMo0.2",
 "alloy_name_source": "exact", "process_text": "<process, not shown>", "conditions": "tested at 23 °C",
 "wording": "llm", "wording_note": "", "unanswerable_kind": "", "distractor_alloy_mentions": 0,
 "check": {"value": 0.4, "unit": "gigapascal", "not_found": false, "passed": true, "reason": "matches the gold value"},
 "kept": true}
```

GPT answered 0.4 GPa, which is 400 MPa after conversion, so the question passes.

### 10.3 `data/silver/candidates.csv` (committed)

One row per pool candidate, written by `promote` to `DATA/silver/candidates.csv` and copied to git. No paper text.

| Column | Meaning | Why it is this way |
| --- | --- | --- |
| `pmcid`, `doi`, `title`, `year`, `journal`, `license`, `n_words` | The metadata of the pool line. | The same columns as `distractors.csv`, so a reader can find the paper. |
| `rubric_total` | The Haiku total, 0 to 10, or empty. | It shows how close a dropped paper was to the threshold. |
| `removed_estimate` | For a paper skipped before extraction: the estimate of the distractors it would remove. For a paper that reached the cost rule: the distractors still in the corpus that it removes or would remove. Empty for any other paper. | It explains `dropped_collision_cost`. |
| `n_questions`, `n_kept` | The paper's test2 questions, and how many are in `DATA/questions.jsonl`. | Both are empty for a paper that stopped before its questions, such as a `dropped_quality` paper. `n_kept` is 0 for a paper with questions that is not promoted, such as a checked paper that failed. |
| `status`, `reason` | The status of section 10.4 and the reason in a short sentence. | Each paper stops at the first step that fails. |

```csv
pmcid,doi,title,year,journal,license,n_words,rubric_total,removed_estimate,n_questions,n_kept,status,reason
PMC1234567,10.0000/example.1,<title>,2025,<journal>,CC BY,7400,9,1,24,21,promoted,"21 of 24 questions kept, it removes 1 distractor"
PMC7654321,10.0000/example.2,<title>,2024,<journal>,CC BY,6100,5,,,,dropped_quality,rubric total 5 is under the gold threshold 7
```

The promoted row's `reason` holds a comma, so the CSV writer puts it in quotes.

### 10.4 The statuses

`pending` means that a step will try the paper again, or that it has not run yet: an extract `api_error`, a rubric
reply not yet received, a pool `fetch_error`, or an unfinished check. These are the final statuses:

| Status | Meaning |
| --- | --- |
| `dropped_quality` | Not fetched, a free rule failed, or the rubric total is under the gold threshold. |
| `dropped_extract` | The extraction ended without a valid submit (`turn_limit`, `refusal`, `max_tokens`, `empty_reply`). |
| `dropped_check` | Fewer than 5 answerable questions, or the paper failed the check (under 80 % passed, or fewer than 5 answerable ones passed). |
| `dropped_collision` | It studies a LitXBench gold alloy or the alloy of an earlier promoted paper, or one of them studies its alloy (5 or more mentions). It is also the status of a paper skipped before extraction (`skipped_collision`) because it studies an alloy of a promoted paper. |
| `dropped_collision_cost` | It would remove more than 5 distractors, or the removals would pass 30 in total. It is also the status of a paper skipped before extraction (`skipped_collision_cost`) because its likely alloys would remove more than 5. |
| `not_needed` | It passed everything, but the target of 20 promoted papers was already reached. |
| `promoted` | Its paper is in `DATA/papers/gold/` and its kept questions are in `DATA/questions.jsonl`. |

A skip before extraction is not final: every `extract --candidates` run computes it again, and `promote` always uses
the latest extract line. So a paper skipped as `dropped_collision` or `dropped_collision_cost` can be extracted in a
later round, for example once promote has removed some distractors, and its status then follows its new line.

### 10.5 `DATA/papers/`, `DATA/distractors.csv` and `DATA/questions.jsonl` (not committed)

Only `promote` writes these (never run `build-data` on `DATA`). It builds them again, from `data/` and the record
files, each time it runs.
- `papers/gold/` holds the 19 gold papers and the promoted papers, and `papers/distractors/` the distractors that no
  promoted paper removed.
- `distractors.csv` has the base rows. A removed row gets the status `dropped_collision`, and its `gold_mentions_max`
  becomes the larger of its old value and the mentions of the new alloy. Worked example: old 2 and new 6 give 6; old 9
  and new 5 keep 9.
- `questions.jsonl` holds the 321 old lines byte for byte, then the kept test2 questions sorted by qid. The old lines
  keep their `distractor_alloy_mentions`, counted over the old 150 distractors. The test2 lines count the final
  distractor set (up to 30 fewer). A test2 line has the fields of section 10.2 without `check` and `kept`.

### 10.6 `DATA/silver/pool.jsonl` and `candidates/<pmcid>.md` (step 0)

One line per pool paper. `candidates/<pmcid>.md` is the paper as markdown, in the same text format as the gold
papers (section 3).

| Field | Meaning |
| --- | --- |
| `pmcid`, `doi`, `title`, `year`, `journal`, `license` | The metadata of the candidate. |
| `origin` | Where the candidate came from: `distractors_not_needed`, or `europepmc_search` for a paper added by `--refresh-search`. |
| `status` | `fetched`, `no_fulltext`, `fetch_error`, `duplicate`, `gold_doi` or `correction`. Only `fetch_error` is tried again. |
| `n_words`, `error` | The words of the markdown (0 when not fetched), and the short error text of a `fetch_error`. |

```json
{"pmcid": "PMC1234567", "doi": "10.0000/example.1", "title": "<title>", "year": 2025, "journal": "<journal>",
 "license": "CC BY", "origin": "distractors_not_needed", "status": "fetched", "n_words": 7400, "error": ""}
```

### 10.7 `DATA/silver/scores.jsonl` and `cost_score.json` (step 1)

One line per paper, the 19 gold papers included.

| Field | Meaning | Why it is this way |
| --- | --- | --- |
| `paper_id`, `kind` | The paper, and `gold` or `candidate`. | The gold lines give the threshold. |
| `n_words`, `n_tables` | Measured by the free rules. | - |
| `rule` | The first free rule that failed (`too short: 900 words`, `no table`, `review title: ...`, `studies a gold or silver alloy: ...`), or `null`. | A paper with a rule failure was never sent to the model, so it cost nothing. |
| `scores`, `total` | The five criteria (0 to 2 each) and their sum, or `null`. | The model gives the five scores; the sum is made in code. |
| `stop_reason` | The reply's stop reason, `invalid_json`, or `null` when no reply came. | A reply that was received is final. `null` is the only value that is tried again. |
| `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`, `cost_usd`, `model` | The usage and price of the paper. | The budget counts the sum of `cost_usd`. |
| `cost_estimated`, `error` | `true` when the cost is an estimate (an unreadable reply has no usage), and the error text. | Keeps the budget honest. |

```json
{"paper_id": "PMC1234567", "kind": "candidate", "n_words": 7400, "n_tables": 3, "rule": null,
 "scores": {"makes_and_tests": 2, "hea_domain": 2, "numeric_values": 2, "processing_detail": 1, "values_in_text": 2},
 "total": 9, "input_tokens": 11000, "output_tokens": 40, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
 "cost_usd": 0.01, "model": "claude-haiku-5-5", "stop_reason": "end_turn", "error": null, "cost_estimated": false}
```

`cost_score.json` holds `this_run_usd`, `total_usd` and `budget_usd`. The other steps write the same three fields to
`cost_extract_gold.json`, `cost_extract_candidate.json` and (in a different shape) `cost_questions.json`.

### 10.8 `DATA/silver/extract.jsonl` and `annotations/<paper_id>.json` (step 2)

One line per extraction, with `kind` `gold` or `candidate`. A later line of the same paper replaces an earlier one.

| Field | Meaning | Why it is this way |
| --- | --- | --- |
| `paper_id`, `kind` | The paper, and its kind. | The gold lines are the calibration. |
| `ok`, `stop` | `true` only after a valid `submit`. `stop` is `submitted`, `turn_limit`, `refusal`, `max_tokens`, `empty_reply`, `api_error`, `skipped_collision` or `skipped_collision_cost`. | `api_error` got no reply and is tried again. The two skip stops are computed again on every run. Every other stop is final. |
| `n_turns`, `n_validations`, `n_submits` | Replies received, `validate` calls that ran (at most 6), and `submit` calls. | They show how hard the paper was. |
| `validator_errors` | One list per failed check, each cut to 20 errors of 300 characters. | The model itself always gets every error, uncut. |
| `counts` | Materials, measurements and process events of the submitted annotation, or `null`. | - |
| the four token counts, `cost_usd`, `model`, `error` | The usage, the price of all turns, and why it failed. | The budget counts `cost_usd` of every line, retried ones included. |

```json
{"paper_id": "PMC1234567", "kind": "candidate", "model": "claude-opus-5-5", "ok": true, "stop": "submitted",
 "n_turns": 4, "n_validations": 2, "n_submits": 1, "validator_errors": [["materials[2].measurements[0].unit: <error>"]],
 "counts": {"materials": 6, "measurements": 31, "events": 14}, "input_tokens": 900, "output_tokens": 15000,
 "cache_creation_input_tokens": 14000, "cache_read_input_tokens": 50000, "cost_usd": 0.5, "error": null}
```

A paper skipped before extraction has a short free line: `paper_id`, `kind`, `ok` false, `cost_usd` 0, `stop`,
`removed_estimate` (the distractors its likely alloys would remove) and `studies_promoted` (`[alloy key, mentions]`
when it studies an alloy of a promoted paper, else `null`). `stop` is `skipped_collision` when it studies a promoted
alloy, else `skipped_collision_cost` when it would remove more than 5 distractors. Each run computes the skips again:
a paper that is no longer skipped is extracted, and a paper that is still skipped gets a new line only when one of
these three fields changed. Worked example: a paper skipped with `removed_estimate` 6 keeps its one line while the
estimate stays 6, gets a second line at 7, and is extracted once the estimate drops to 5.

```json
{"paper_id": "PMC7654321", "kind": "candidate", "ok": false, "cost_usd": 0.0, "stop": "skipped_collision_cost",
 "removed_estimate": 6, "studies_promoted": null}
```

An API error that stops the whole run (such as a bad key) still writes the line of its paper first, with stop
`api_error` and the tokens and cost of the turns before the error, so the budget counts them.

`annotations/<paper_id>.json` is the submitted annotation, the small JSON format of `silver/schema.py`. It holds
`materials`; each material is one processing state of one composition, with its `process` events in order and its
`measurements`. Every field is always written, with `null` where the paper gives no value. The source and the event
description hold text of the paper, so the file is not committed. Units are names joined by `*`, `/` and spaces with
at most one short power, such as `gram / centimeter ** 3`.

```json
{"materials": [{"name": "as_extruded", "composition": "CoCrFeNiMo0.2", "allow_unbalanced_composition": false,
  "process": [{"kind": "HotExtrusion", "temperature": 1200, "temperature_unit": "degC", "duration": 1,
               "duration_unit": "hour", "description": "<note, not shown>"}],
  "measurements": [{"property": "yield_strength_tension", "value": 400, "qualifier": "APPROXIMATE", "unit": "MPa",
                    "test_temperature": 23, "test_temperature_unit": "degC", "statistic": null, "percentile": null,
                    "measurement_group": null, "source": "Table 2"}]}]}
```

### 10.9 `DATA/silver/calibration.json` and `results/silver-calibration.md` (step 2)

`calibrate` writes both from the gold lines of `extract.jsonl`. The markdown is committed: numbers, paper ids and field
names only. The JSON holds the same numbers, and `extract --candidates` reads it.

| Field | Meaning | Why it is this way |
| --- | --- | --- |
| `precision`, `recall` | Totals of the lenient match over the 13 test gold papers: the gate. | The lenient precision of the test papers decides the stop rule; the dev papers taught the extractor (see README.md). |
| `precision_strict`, `recall_strict` | The same with the strict match. | The report shows both, so the effect of the leniency is visible. |
| `n_extracted`, `n_expert`, `matched_extracted`, `matched_expert` (and the same with `_strict`) | The counts behind the shares, over the test papers. | A share is written with its counts. |
| `groups`, `gate_group` | `groups` holds the same totals for `test`, `dev` and `all`; `gate_group` is `test`, the group at the top level. | The dev papers (tuning) and all 19 papers are shown next to the gate, never instead of it. |
| `miss_reasons` (and `miss_reasons_strict`) | Extracted rows that match nothing, by reason: `composition`, `property`, or the differing fields such as `value+process`. | It says which field the misses come from. |
| `passed`, `precision_stop`, `n_incomplete` | `passed` is true only when `n_incomplete` (over all 19 papers) is 0 and the test papers' lenient precision is at least `precision_stop` (0.80). | A gold run cut short cannot pass, whichever split the missing paper is in. |
| `failures`, `papers`, `cost_usd`, `n_papers` | The failed gold papers with their stop, the numbers of each paper (with its `split`, `dev` or `test`), the cost of all gold lines, and 19. | - |

```jsonc
{"precision": "<share of the test papers, 0 to 1>", "recall": "<share>", "precision_strict": "<share>",
 "recall_strict": "<share>", "passed": "<true or false>", "precision_stop": 0.8, "n_incomplete": 0,
 "miss_reasons": {"value": "<count>", "value+process": "<count>"}, "failures": [{"paper_id": "<id>", "stop": "refusal"}],
 "groups": {"test": {"precision": "<share>"}, "dev": {"precision": "<share>"}, "all": {"precision": "<share>"}},
 "gate_group": "test", "cost_usd": "<dollars>", "n_papers": 19,
 "papers": {"<paper_id>": {"split": "test", "ok": true, "stop": "submitted", "cost_usd": "<dollars>"}}}
```

### 10.10 `DATA/silver/qids.jsonl`, `wording_progress.jsonl`, `questions.jsonl` and the drop files (step 3)

- `qids.jsonl`: one line per question, `{"paper_id", "question", "qid"}`. The key is the paper id and the template
  question (the plain text before any model words it), and a key keeps its qid for ever. This is why a question never
  changes its number when a new paper is added. The first silver qid is `q0322`.
- `wording_progress.jsonl`: one line per worded question: `qid`, `template`, `question` (the model's wording), `wording`
  (`llm` or `template_fallback`), `wording_note` and `usage` (`calls`, `failed_calls`, `input_tokens`, `output_tokens`).
  A rerun reuses a saved wording, so a question is paid for once.
- `questions.jsonl`: the test2 questions of every candidate with an ok extraction, sorted by qid, with the fields of
  section 10.2 without `check` and `kept`. `promote` reads it.
- `questions_build_dropped.csv`: rows that could not become a fair question (`ambiguous` or `no_process`), with the
  columns of `questions_dropped.csv` in section 4. Its `row_id` counts within one paper.

```json
{"paper_id": "PMC1234567", "question": "<template question, not shown>", "qid": "q0322"}
```

### 10.11 `DATA/silver/check.jsonl` and `questions_dropped.csv` (steps 4 and 5)

`check.jsonl` has one line per asked question. A line with an `error` is not a failed question: it is asked again.
A line is a finished check of a question only when its `error` is `null` and its `question_sha256`, `gold_value` and
`gold_unit` all equal those of the question as it is now. So a question that is worded again, or whose gold value
changed after a new extraction, is asked again, and until then `promote` treats its paper as `pending`. A line
written before `question_sha256` existed never matches.

| Field | Meaning | Why it is this way |
| --- | --- | --- |
| `qid`, `paper_id`, `answerable`, `gold_value`, `gold_unit`, `qualifier` | The question, copied from `questions.jsonl`. | The verdict can be recomputed from this line. |
| `question_sha256` | The sha256 (hex) of the exact question text that GPT got. | It ties the verdict to the text it checked (see above). |
| `value`, `unit`, `not_found`, `where` | GPT's answer. | GPT never sees the gold value. |
| `passed`, `reason` | The verdict of the project's scorer, and a short reason, such as `matches the gold value`. `passed` is `null` when `error` is set. | `null` means "not decided". |
| `seconds`, `error` | The time of the call, and the Codex error text or `null`. | - |

```json
{"qid": "q0322", "paper_id": "PMC1234567", "question_sha256": "<64 hex digits>", "answerable": true,
 "gold_value": 400.0, "gold_unit": "megapascal", "qualifier": "APPROXIMATE", "value": 0.4, "unit": "gigapascal",
 "not_found": false, "where": "<place, not shown>", "passed": true, "reason": "matches the gold value",
 "seconds": 410.2, "error": null}
```

`questions_dropped.csv` has one row per question of a paper that reached the check and was not kept: `qid`, `paper_id`,
`reason`, `gpt_value`, `gpt_unit`. A failed question has the reason of its check. A passing question of a failed paper has
the reason of the paper.

### 10.12 `DATA/silver/promoted.json` (step 5)

`{"target", "promoted", "removed_total"}`. `promoted` lists each promoted paper in extraction order with its `paper_id`,
its `alloys` (the composition keys of its kept questions) and `removed` (each removed distractor with the mentions of
the alloy it studies). The score step and the extract step read it, so that a new silver alloy counts as taken: the
score rules drop a new candidate that studies it, and `extract --candidates` skips one that passed the score
before the alloy was promoted.

```json
{"target": 20, "removed_total": 1,
 "promoted": [{"paper_id": "PMC1234567", "alloys": ["Co0.238Cr0.238Fe0.238Mo0.048Ni0.238"], "removed": {"PMC7000001": 6}}]}
```

### 10.13 `DATA/silver/judge.jsonl` (the judge check)

One line per judged test2 question, written like a `check.jsonl` line: `qid`, `paper_id`, `question_sha256`,
`answerable`, `gold_value`, `gold_unit`, `qualifier`, the judge's `reported_exactly`, `sibling_risk`,
`wording_changes_answer` and `note`, then `passed`, `reason`, `seconds`, `usage` and `error`. `usage` (also on every
`check.jsonl` line since the answer gate) is the call's token counts from `codex exec --json`, such as
`{"input_tokens": 21000, "cached_input_tokens": 18000, "output_tokens": 9000}`, or null when Codex reported none. A line counts only for the exact
question text, gold value and unit it judged; an error line is asked again.

### 10.14 `DATA/silver/gate/` and `DATA/silver/answer_gate.json` (the answer gate)

`gate/` holds the gate's own files: `qids.jsonl` (qids `g0001` and up), `wording_progress.jsonl`,
`questions_dev.jsonl` and `questions_test.jsonl` (silver questions of the gold papers, with `row_id`, split
`gate_dev` or `gate_test`, never in a corpus), `check.jsonl`, `judge.jsonl`, and `report_<split>.json`. The report
(and, for the test split, `answer_gate.json`) has `split`, `papers`, `papers_missing`, `papers_not_eligible`,
`n_questions`, `removed` (questions each check removed), `n_pending`, `pending`, `n_kept`, `results` (agree,
disagree, unclear, not_comparable), `comparable`, `agree`, `accuracy` (unclear counted as disagree; this decides),
`accuracy_unclear_left_out`, `wilson`, `paper_rule` (the same for papers that pass promote's paper rule),
`disagreements` (qid, paper, kind, result), `bar` and `passed` (null for dev). Text-free: numbers and ids only.

```json
{"split": "test", "n_kept": 160, "comparable": 120, "agree": 116, "accuracy": 0.967, "passed": true}
```

A silver question record (`questions.jsonl`, both test2 and gate) also has `row_id`, the index of its row in
`silver_rows(paper_id, annotation)`, and a temperature-shift record has `shifted_process_events_json`.

### 10.15 `DATA/silver/autorun.json` (the automated run)

`{"promote_fresh", "check_rounds", "contexts", "built_for"}`: whether promote ran after the last checks, how many
check rounds ran since the last extraction batch, the path of the new contexts file once it is written, and the
candidates that the questions step has built (so a paper whose rows make no question is not waited for).
