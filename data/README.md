# Data for the alloy RAG evaluation

This folder holds the ground truth and the distractor list for a retrieval evaluation over high-entropy-alloy papers.
The paper text itself is **not committed**. `data/papers/` and `data/raw/` are gitignored. Rebuild them with
`uv run alloy-rag build-data --distractors 150`.

## Credit and independence

The gold papers and the measurement annotations come from **LitXBench** (Chong & Colindres 2026, arXiv 2604.07649,
MIT licence), used through the `litxbench` package. This project is not affiliated with or endorsed by Radical AI.
Distractor papers are open-access full texts from Europe PMC. Each keeps its own licence, listed in `distractors.csv`.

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

### `distractors.csv` (one row per Europe PMC candidate, 450 rows)

| Column | Meaning |
| --- | --- |
| `pmcid`, `doi`, `title`, `year`, `journal`, `license` | Europe PMC metadata. |
| `status` | Outcome, see below. |
| `n_words` | Word count of the converted text, 0 when it was never converted. |
| `gold_mentions_max` | Mentions of the most frequent gold composition in the paper. |

Statuses: `kept`, `dropped_gold_doi` (is a gold paper), `dropped_correction` (erratum, retraction and similar),
`dropped_no_fulltext` (404), `dropped_fetch_error`, `dropped_collision`, `dropped_duplicate`, and `not_needed`
(the target was already reached). The CSV has no paper text.

## Shared text format

Gold papers (OCR with LaTeX) and distractors (JATS XML) are both converted to the same plain markdown by
`alloy_rag.data.text_format`: `##` headings, pipe tables, `Table N.` and `Figure N.` caption lines, no LaTeX or XML,
no reference list. The aim is that nothing in the format tells a retriever which paper is gold.

## Collision rule

A distractor must not be about an alloy that the ground truth asks about. Dropping every paper that mentions a gold
composition once removes too much, because famous alloys such as CoCrFeNi appear in almost every introduction.
So a paper is dropped as `dropped_collision` only when one gold composition occurs **at least 5 times** in its text
(`--collision-min-mentions`). Such a paper studies that alloy instead of citing it.

Sensitivity, over the 168 candidates whose text was fetched (the search found 450):

| Threshold (mentions) | Would be dropped |
| --- | --- |
| 1 | 58 |
| 3 | 26 |
| 5 (used) | 18 |

## Numbers from the build

- 19 gold papers, 403 ground-truth rows: table 164, none 113, quote 102, section 12, figure 12.
- Distractors: 450 candidates, **150 kept**, 18 dropped as collision, 8 dropped for fetch errors (HTTP failures after
  4 attempts), 274 not needed.
- Quote located rate: 0.294. Only 29% of the 102 `quote` rows have a source string that appears word for word
  (after collapsing whitespace) in the gold text. Most of the others are the annotator's own wording, so treat
  `quote` sources as hints, not as exact spans.

Format-leak check, gold against kept distractors:

| Statistic | Gold | Distractors |
| --- | --- | --- |
| words per paper | 4759.8 | 5859.7 |
| table line fraction | 0.1865 | 0.1593 |
| heading line fraction | 0.0799 | 0.2136 |
| LaTeX residue per 10k words | 0.0000 | 0.0000 |
| caption lines per paper | 13.05 | 9.69 |

LaTeX residue is zero in both corpora. Table share and captions are close. The heading share is 2.7 times higher in
the distractors, below the 3 times alarm level but not equal. The XML papers have more, shorter sections than the
OCR papers.
