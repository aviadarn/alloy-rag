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
| `test_temperature` | Test temperature the value was measured at (for example 77 for 77 K), empty when the paper gives none. |
| `test_temperature_unit` | Unit of `test_temperature`, parseable by `litxbench.core.units.ureg`. |
| `statistic` | Which statistic the value is (`mean`, `upper`, `lower`, `percentile`), empty when not stated. |
| `measurement_group` | LitXBench group name and/or percentile (`p60`), joined with `;`. Together with the three columns above, it tells apart several values of one property for one material. |

### `distractors.csv` (one row per Europe PMC candidate, 450 rows)

| Column | Meaning |
| --- | --- |
| `pmcid`, `doi`, `title`, `year`, `journal`, `license` | Europe PMC metadata. |
| `status` | Outcome, see below. |
| `n_words` | Word count of the converted text, 0 when it was never converted. |
| `error` | For `dropped_fetch_error` only: exception class and short message (at most 120 characters). Empty otherwise. |
| `gold_mentions_max` | Mentions of the most frequent gold composition in the paper. |

Statuses: `kept`, `dropped_gold_doi` (is a gold paper), `dropped_correction` (erratum, retraction and similar),
`dropped_no_fulltext` (404), `dropped_fetch_error`, `dropped_collision`, `dropped_duplicate`, and `not_needed`
(the target was already reached). The CSV has no paper text.

## Shared text format

Gold papers (OCR with LaTeX) and distractors (JATS XML) are both converted to the same plain markdown by
`alloy_rag.data.text_format`: `##` headings for the top two section levels (deeper section titles become a plain line ending in a period), pipe tables, `Table N.` and `Figure N.` caption lines, no LaTeX or XML,
no reference list. The aim is that nothing in the format tells a retriever which paper is gold.

## Collision rule

A distractor must not be about an alloy that the ground truth asks about. Dropping every paper that mentions a gold
composition once removes too much, because famous alloys such as CoCrFeNi appear in almost every introduction.
So a paper is dropped as `dropped_collision` only when one gold composition occurs **at least 5 times** in its text
(`--collision-min-mentions`). Such a paper studies that alloy instead of citing it.

Sensitivity, over the 169 candidates whose text was fetched (the search found 450):

| Threshold (mentions) | Would be dropped |
| --- | --- |
| 1 | 58 |
| 3 | 28 |
| 5 (used) | 19 |

## Numbers from the build

- 19 gold papers, 403 ground-truth rows: table 164, none 113, quote 102, section 12, figure 12.
- Distractors: 450 candidates, **150 kept**, 19 dropped as collision, 0 fetch errors, 281 not needed. The first build had 8 fetch errors (no cached XML, so HTTP failures after 4 attempts); they succeeded on the rerun from cache.
- Quote located rate: 0.333. Only 33% of the 102 `quote` rows have a source string that appears word for word
  (after collapsing whitespace) in the gold text. Most of the others are the annotator's own wording, so treat
  `quote` sources as hints, not as exact spans.

Format-leak check, gold against kept distractors:

| Statistic | Gold | Distractors |
| --- | --- | --- |
| words per paper | 4759.8 | 5895.5 |
| table line fraction | 0.1865 | 0.1633 |
| heading line fraction | 0.0799 | 0.1911 |
| LaTeX residue per 10k words | 0.0000 | 0.0000 |
| caption lines per paper | 13.05 | 9.95 |

LaTeX residue is zero in both corpora. Table share and captions are close. The heading share is 2.4 times higher in
the distractors (it was 2.7 times before section titles nested deeper than 2 levels became plain lines). That is below
the 3 times alarm level but above the 2 times target. The main cause is that the XML papers have shorter paragraphs
(79 non-empty lines per paper against 118 for gold) and the sections that JATS marks up, in particular a `## Footnotes`
heading in 62 of the 150 papers, which the OCR gold papers do not have. Nothing was tuned to hide this.
