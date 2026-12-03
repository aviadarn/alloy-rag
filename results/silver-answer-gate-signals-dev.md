# Silver answer gate: which check carries the signal (6 dev gold papers, exploratory)

Chosen after the dev run had stopped, so it decides nothing (analysis/answer_gate_signals.py). Every built
question is compared with the experts, kept or dropped. AUC: 0.5 is a coin flip, 1.0 separates right from
wrong answers perfectly. Intervals: 95 % bootstrap over questions (B = 2000, seed 0); with 6 papers they
understate the uncertainty.

Questions: 131. Comparable with an expert row: 91 (71 agree, 17 unclear, 3 disagree). Not comparable: 40.

## Unclear and disagree are wrong (the gate's rule): 71 right, 20 wrong

| Score | Passes, of the comparable | AUC | 95 % interval |
| --- | --- | --- | --- |
| Text check passed | 91/91 | 0.50 | 0.50-0.50 |
| Blind check passed | 88/91 | 0.51 | 0.47-0.57 |
| Judge check passed | 41/91 | 0.66 | 0.55-0.76 |
| Judge flag: reported exactly for this alloy, process and condition | 54/91 | 0.37 | 0.27-0.48 |
| Judge flag: no sibling value a reader could take | 71/91 | 0.87 | 0.77-0.96 |
| Judge flag: the wording does not change the answer | 85/91 | 0.49 | 0.44-0.55 |
| Checks passed (0-3) | - | 0.66 | 0.54-0.77 |

## Only disagree is wrong: 71 right, 3 wrong

| Score | Passes, of the comparable | AUC | 95 % interval |
| --- | --- | --- | --- |
| Text check passed | 91/91 | 0.50 | 0.50-0.50 |
| Blind check passed | 88/91 | 0.65 | 0.47-0.99 |
| Judge check passed | 41/91 | 0.43 | 0.22-0.78 |
| Judge flag: reported exactly for this alloy, process and condition | 54/91 | 0.43 | 0.23-0.79 |
| Judge flag: no sibling value a reader could take | 71/91 | 0.64 | 0.45-0.98 |
| Judge flag: the wording does not change the answer | 85/91 | 0.63 | 0.44-0.98 |
| Checks passed (0-3) | - | 0.50 | 0.22-0.99 |

## Keep rules (points of a risk-coverage curve)

| Rule | Kept, of all | Kept, comparable | Agree (unclear counts as wrong) | Agree (unclear left out) |
| --- | --- | --- | --- | --- |
| Keep every question | 131/131 | 91 | 0.78 (71/91) | 0.96 (71/74) |
| Text and blind checks (no judge) | 114/131 | 88 | 0.78 (69/88) | 0.97 (69/71) |
| The gate: text, blind and judge checks | 54/131 | 41 | 0.90 (37/41) | 0.95 (37/39) |
| Text and blind checks, and the judge's sibling flag only | 95/131 | 71 | 0.94 (67/71) | 0.97 (67/69) |

## The judge's sibling flag against the experts' verdict (comparable questions)

| Expert verdict | Flag: no sibling value | Flag: a sibling value | Judge never saw it |
| --- | --- | --- | --- |
| agree | 67 | 2 | 2 |
| unclear | 2 | 15 | 0 |
| disagree | 2 | 0 | 1 |

Disagreements: g0011 (blind True, judge True), g0020 (blind False, judge None), g0100 (blind True, judge True).
