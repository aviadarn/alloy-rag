# Silver calibration on the 19 gold papers

**STOP: precision 0.69 is under 0.80; do not run candidates**

The stop rule: the pipeline stops before any candidate paper when the lenient precision of the 13 test
gold papers is under 0.80, or when the calibration is incomplete: when any of the 19 gold
papers has no finished extraction (its stop is not_run, annotation_missing or api_error).

Why only the test papers decide: the extractor's rules, its worked examples and its extra property names come
from the 6 dev gold papers. A precision on those papers grades the extractor on what it was taught, so
it is shown below as tuning and does not decide. The 13 test gold papers never taught the extractor.

## Totals

The totals add up the rows of the papers before dividing. A share is written with its counts, as matched/all.
The lenient precision of the gate decides the stop rule.

| Papers | Lenient precision | Lenient recall | Strict precision | Strict recall |
| --- | --- | --- | --- | --- |
| Gate (13 test papers) | 0.69 (135/197) | 0.70 (135/193) | 0.48 (95/197) | 0.49 (95/193) |
| Tuning (6 dev papers, not the gate) | 0.61 (74/121) | 0.63 (74/118) | 0.11 (13/121) | 0.11 (13/118) |
| All 19 papers | 0.66 (209/318) | 0.67 (209/311) | 0.34 (108/318) | 0.35 (108/311) |

## How rows are matched

The extractor's annotation of each gold paper and the experts' annotation are turned into rows by the same row
builder. Only the rows that can become questions are compared: material level, with one exact or approximate number.

An extracted row matches an expert row of the same paper when all of these are the same:

- the alloy (the composition key) and the property;
- the value, after converting the extracted value into the expert's unit, within the scorer's tolerance: 0.5 % of an
  exact expert value, or 2 % of an approximate one;
- the test temperature, in kelvin, within 0.5 K;
- the process: the event kinds in order, each event's temperature in kelvin rounded to 1 K, and each event's
  duration in hours within 1 %. Cut steps and a first Mixing step are left out;
- the statistic: lower, upper, mean or a percentile, with the percentile's number (the 90th is not the 50th).

These are the fields that a silver question prints, as in "annealed at 700 °C for 72 h, tested at 77 K, upper end of
the reported range", so a row that gets one of them wrong would make a question with a wrong label.

Precision is the share of extracted rows that match some expert row. A row that matches nothing is a wrong label.
Recall is the share of expert rows that some extracted row matches. Low recall only means fewer questions.

**What the lenient match forgives, and why.** The experts often left a field empty where the paper gives it. They
left the test temperature empty for many tests at room temperature, and they often left process temperatures empty.
The extractor writes these in: 23 °C for room temperature, and the process temperatures that the paper gives. A
missing field is not a wrong label, so the lenient match does not count it as a miss:

- An empty test temperature on one side matches 23 °C (296.15 K, within 0.5 K) on the other side. Any other
  temperature against an empty one is still a miss, so 25 °C against an empty test temperature does not match.
- An event temperature or an event duration that is empty on either side matches. The event kinds must still be
  the same and in the same order, two given temperatures must still agree to 1 K, and two given durations must still
  agree within 1 %. So an annealing for 72 h against one for 24 h is a miss, and 72 h against no duration matches.
- A statistic that is empty on either side matches. Two given statistics must still be the same, and so must their
  percentiles. So "upper" against "lower" is a miss, and "mean" against no statistic matches.
- The process also leaves out sample and surface preparation steps: ElectricalDischargeMachining, Grinding, Polishing, Etching, AquaRegia, SandBlasting, Degreased, UltrasonicBath, AirDrying. These steps cut a sample out, or
  grind, polish, etch, clean or dry its surface. They prepare a sample's surface and do not change the bulk alloy, so
  the values belong to the same material whether a chain names these steps or not. A step that changes the alloy,
  such as an annealing, is never left out: a chain without the expert's annealing is still a miss.

The lenient match never forgives a value that is given on both sides and differs. The strict match is the spec's
literal rule: an empty field matches only an empty field (a test temperature, an event temperature, an event
duration or a statistic), and the process keeps the preparation steps (it leaves out only Cut steps and a first
Mixing step). Two given values must agree with the same tolerances in both modes. **The stop rule uses the lenient precision.** The strict numbers are
shown next to it, so you can see how much the leniency adds.

## Per paper

The stop "submitted" means the paper was extracted. Any other stop is a failure: the paper adds no extracted
row, but its expert rows count for recall. "not_run" (no line in extract.jsonl), "annotation_missing" (an ok
line without its annotation file) and "api_error" (no reply yet) mean the extraction is not finished, so the
calibration is incomplete and cannot pass. Other stops, such as turn_limit or refusal, are real failures of
the extractor: they lower recall and do not block a pass.

| Paper | Split | Stop | Extracted rows | Expert rows | Precision | Recall | Strict precision | Strict recall | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| doi_10_1016__j_proeng_2012_03_043 | test | submitted | 4 | 4 | 1.00 (4/4) | 1.00 (4/4) | 1.00 (4/4) | 1.00 (4/4) | $0.19 |
| doi_10_1038__ncomms10602 | dev | submitted | 20 | 18 | 0.90 (18/20) | 1.00 (18/18) | 0.00 (0/20) | 0.00 (0/18) | $0.25 |
| doi_10_1038__s41467_019_08460_2 | test | submitted | 3 | 7 | 0.00 (0/3) | 0.00 (0/7) | 0.00 (0/3) | 0.00 (0/7) | $0.20 |
| doi_10_1038__s41467_019_10533_1 | test | submitted | 9 | 9 | 0.00 (0/9) | 0.00 (0/9) | 0.00 (0/9) | 0.00 (0/9) | $0.20 |
| doi_10_1038__s41598_017_16509_9 | test | submitted | 11 | 6 | 0.00 (0/11) | 0.00 (0/6) | 0.00 (0/11) | 0.00 (0/6) | $0.20 |
| doi_10_1038__s41598_019_43329_w | test | submitted | 30 | 30 | 1.00 (30/30) | 1.00 (30/30) | 0.33 (10/30) | 0.33 (10/30) | $0.30 |
| doi_10_1155__2019__2157592 | test | submitted | 2 | 3 | 0.00 (0/2) | 0.00 (0/3) | 0.00 (0/2) | 0.00 (0/3) | $0.20 |
| doi_10_3390__coatings9010016 | dev | submitted | 28 | 28 | 0.00 (0/28) | 0.00 (0/28) | 0.00 (0/28) | 0.00 (0/28) | $0.40 |
| doi_10_3390__e16020870 | dev | submitted | 19 | 18 | 0.95 (18/19) | 1.00 (18/18) | 0.00 (0/19) | 0.00 (0/18) | $0.22 |
| doi_10_3390__e18050189 | test | submitted | 4 | 4 | 0.75 (3/4) | 0.75 (3/4) | 0.50 (2/4) | 0.50 (2/4) | $0.14 |
| doi_10_3390__e21010015 | test | submitted | 51 | 39 | 0.76 (39/51) | 1.00 (39/39) | 0.76 (39/51) | 1.00 (39/39) | $0.42 |
| doi_10_3390__e21020114 | test | submitted | 40 | 40 | 1.00 (40/40) | 1.00 (40/40) | 1.00 (40/40) | 1.00 (40/40) | $0.38 |
| doi_10_3390__e21020122 | dev | submitted | 15 | 15 | 1.00 (15/15) | 1.00 (15/15) | 0.87 (13/15) | 0.87 (13/15) | $0.28 |
| doi_10_3390__e21020169 | dev | submitted | 32 | 32 | 0.50 (16/32) | 0.50 (16/32) | 0.00 (0/32) | 0.00 (0/32) | $0.43 |
| doi_10_3390__e21030288 | test | submitted | 8 | 8 | 0.75 (6/8) | 0.75 (6/8) | 0.00 (0/8) | 0.00 (0/8) | $0.23 |
| doi_10_3390__e21050448 | dev | submitted | 7 | 7 | 1.00 (7/7) | 1.00 (7/7) | 0.00 (0/7) | 0.00 (0/7) | $0.27 |
| doi_10_3390__ma12071136 | test | submitted | 15 | 15 | 0.87 (13/15) | 0.87 (13/15) | 0.00 (0/15) | 0.00 (0/15) | $0.22 |
| doi_10_3390__met10111466 | test | submitted | 17 | 20 | 0.00 (0/17) | 0.00 (0/20) | 0.00 (0/17) | 0.00 (0/20) | $0.28 |
| doi_10_3390__met9030351 | test | submitted | 3 | 8 | 0.00 (0/3) | 0.00 (0/8) | 0.00 (0/3) | 0.00 (0/8) | $0.15 |

## Extracted rows that match nothing, by reason

Each extracted row that matches nothing is counted once, under one reason. "composition" means no expert row has
this alloy. "property" means expert rows have this alloy, but none with this property. Otherwise the reason names
the fields (value, test_temperature, process, statistic) in which the row differs from the closest expert row of the
same alloy and property, joined by "+".

| Reason | Lenient, gate (13 test papers) | Strict, gate | Lenient, tuning (6 dev papers) |
| --- | --- | --- | --- |
| property | 24 | 24 | 0 |
| composition | 19 | 19 | 28 |
| process | 19 | 22 | 15 |
| test_temperature | 0 | 15 | 0 |
| test_temperature+process | 0 | 9 | 0 |
| process+statistic | 0 | 7 | 0 |
| statistic | 0 | 5 | 0 |
| test_temperature+statistic | 0 | 1 | 0 |
| value | 0 | 0 | 4 |

## Failed papers

None: every gold paper was extracted.

## Cost

The gold extraction cost $4.97: the sum of cost_usd over every gold line of
extract.jsonl, retried lines included.

## Risk

LitXBench was published in April 2026. If Claude Opus 5.5 saw its annotations during training, this calibration
overstates how well the extractor does on new papers.
