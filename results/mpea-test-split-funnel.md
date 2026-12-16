# MPEA labels for new papers: the funnel (stopped before any paid step)

The goal was a larger test set with **human** labels: the MPEA dataset's own rows for papers that are not in
LitXBench. The stop rule was set before the count: after every free check there must be at least **10 papers and
100 answerable questions**, or the work stops before any paid step. It stopped. Cost: $0.

MPEA dataset: github.com/CitrineInformatics/MPEA_dataset at commit d31e251, 1,545 rows from 265 papers. 18 of the
265 are LitXBench gold papers, so **247 papers are new**. All checks were run on 2026-12-07. This file holds numbers,
DOIs and short notes only, and no paper text. The scripts were one-off and are not in the repository; the method is
described in each section.

> **Correction, 2026-12-16.** The first version of this file gave the result as 5 papers and 47 questions. That was the
> count of an automatic check, which only asks whether the number occurs anywhere in the paper. Read one by one, at most
> 21 of the 47 hold up, and **2 papers with 14 questions** are left ([section 4](#4-correction-the-47-questions-read-one-by-one)).
> The bar was missed either way, so the decision to stop does not change.

## 1. Where can the full text be read for free?

Metadata only, one query per DOI:

- **Europe PMC**, where the 150 distractors came from: 4 of the 247 new papers are indexed, and none has an
  open-access full text. Europe PMC is a life-science archive.
- **OpenAlex**, for open-access status: 189 of the 265 papers are Elsevier (DOI prefix 10.1016), and 71 % are closed.

"Papers kept" and "questions" in this table use a rough rule. A question is an (alloy, MPEA value column, test type,
test temperature, process) key with a single value. A paper needs at least 5 such questions. Papers are added in DOI
order, and a paper is dropped if it shares an alloy with a LitXBench gold paper or with a paper added before it. The
one-property rule and the text check of section 3 come later and drop more.

| Where the text is free | New papers | Papers kept | Questions (rough) |
| --- | --- | --- | --- |
| At the publisher, with a CC-BY-type licence | 8 | 2 | 25 |
| ... or as a repository or arXiv copy | 14 | 2 | 25 |
| ... or free to read at the publisher, with no reuse licence | 58 | 19 | 288 |
| Every MPEA paper (needs a subscription) | 247 | 63 | 1,016 |

Only the third row clears the bar, so the 19 papers kept there were the candidates.

## 2. Getting the 19 papers

- **Elsevier's API** with a personal developer key: the Scopus abstract API answers, but every ScienceDirect call
  (full text, metadata and search) returns 403 "Requestor configuration settings insufficient for access to this
  resource". A key without an institution does not reach the full text.
- **By hand and from other free copies**, found through OpenAlex and Semantic Scholar: 11 full papers. Each PDF was
  checked by its page count and the title words in its text.

| # | DOI | Text from | Outcome |
| --- | --- | --- | --- |
| 01 | 10.1002/adma.201701678 | OSTI (accepted manuscript) | full paper |
| 02 | 10.1007/s10853-019-03567-9 | publisher | only a one-page correction notice is free |
| 03 | 10.1007/s11661-017-4386-1 | KITopen (university repository) | full paper |
| 04 | 10.1007/s11837-015-1402-z | publisher | only an erratum is free |
| 05 | 10.1016/j.actamat.2015.08.076 | OSTI | full paper |
| 06 | 10.1016/j.actamat.2016.11.016 | PolyU repository (author's version) | full paper |
| 07 | 10.1016/j.actamat.2018.11.049 | ScienceDirect only | refused (403 to a script, unreachable in a browser) |
| 08 | 10.1016/j.actamat.2019.03.010 | ScienceDirect only | refused |
| 09 | 10.1016/j.jallcom.2018.08.093 | Belgorod State University repository (author's version) | full paper |
| 10 | 10.1016/j.jallcom.2019.01.341 | KPI repository | full paper |
| 11 | 10.1016/j.jallcom.2019.04.121 | OSTI | full paper |
| 12 | 10.1016/j.matdes.2016.12.036 | OSTI | full paper |
| 13 | 10.1016/j.matdes.2017.11.033 | ScienceDirect only | refused |
| 14 | 10.1016/j.msea.2015.08.078 | ScienceDirect only | refused |
| 15 | 10.1016/j.scriptamat.2016.04.014 | ScienceDirect only | refused |
| 16 | 10.1080/14786435.2015.1028506 | arXiv (preprint) | full paper; its title differs from the published one |
| 17 | 10.1080/21663831.2018.1553803 | publisher (CC-BY) | full paper |
| 18 | 10.1088/0256-307x/35/3/036102 | publisher | behind a security check; not tried further |
| 19 | 10.2320/matertrans.47.1395 | publisher (J-STAGE) | full paper |

## 3. The free probe on the 11 papers

The text of each PDF was extracted with macOS PDFKit, then every rule that applies before a paid step was run:

1. **One property.** MPEA's value column and type of test must map to exactly one repository property, with the
   `COLUMNS` mapping of [analysis/mpea_vs_litxbench.py](../analysis/mpea_vs_litxbench.py). A compression UTS or
   compression elongation maps to two properties, so it is dropped.
2. **One value.** A question is the key (alloy composition key, property, test temperature with 19.5-27.5 °C as room
   temperature, MPEA's process class). A key with two different values is ambiguous and dropped.
3. **Text check.** The value must be written in the paper's own text, by
   [src/alloy_rag/silver/textcheck.py](../src/alloy_rag/silver/textcheck.py).
4. **At least 5 questions per paper**, and the collision rule of section 1, in DOI order.

| # | MPEA values | Dropped: two properties (values) | Dropped: ambiguous (questions) | Dropped: not in the text (questions) | Questions left | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | 8 | 0 | 0 | 3 | 5 | kept |
| 03 | 13 | 0 | 0 | 8 | 5 | kept |
| 05 | 15 | 0 | 4 | 2 | 5 | kept |
| 06 | 36 | 0 | 0 | 10 | 26 | kept |
| 09 | 18 | 0 | 0 | 17 | 1 | under 5 |
| 10 | 12 | 4 | 1 | 0 | 4 | under 5 |
| 11 | 6 | 0 | 0 | 0 | 6 | kept |
| 12 | 8 | 4 | 0 | 0 | 4 | under 5 |
| 16 | 5 | 0 | 0 | 3 | 2 | under 5 |
| 17 | 20 | 0 | 0 | 16 | 4 | under 5 |
| 19 | 11 | 0 | 0 | 10 | 1 | under 5 |
| **Total** | **152** | **8** | **5** | **69** | **47 in 5 papers** | **bar: 10 papers, 100 questions** |

**The stop rule fires: 5 papers and 47 questions, against 10 and 100.** One paper (06) holds 26 of the 47. These are the
numbers of the automatic check. Section 4 corrects them.

## 4. Correction: the 47 questions, read one by one

The text check passes when the number is written anywhere in the paper, for whatever it stands there. On 2026-12-16 the 47
questions were rebuilt (the same 47) and each one was read against its paper: is this the value of this alloy, this
property and this state?

| # | Counted | Hold up | Why the others do not |
| --- | --- | --- | --- |
| 01 | 5 | at most 4 | the paper gives 1,100 MPa for two of the three alloys only, and calls it a fracture strength |
| 03 | 5 | 0 | all five matches are line numbers of the manuscript; the paper gives none of these strengths in its text |
| 05 | 5 | 3 | "70" is a cold-rolling reduction and a size in nm, not an elongation |
| 06 | 26 | 8 | see below |
| 11 | 6 | 6 | |
| **Total** | **47** | **at most 21** | |
| **Papers with 5 or more** | **5 papers, 47** | **2 papers, 14** | 01, 03 and 05 fall under the minimum |

Paper 06, 18 questions out:
- 4 are counted twice, because MPEA lists the room-temperature rows twice, once without a process.
- 9 are the values at the lowest temperature. MPEA writes -192 °C and the paper -196 °C. The paper's text gives rounded
  values or a range, and its table gives other numbers.
- 1 is an elongation that the text rounds to 20 % and the table gives as 20.5 %.
- 4 are right, but on AlCoCrFeNi2.1, an alloy of a LitXBench test paper. MPEA writes it as Al0.465 Co0.465 Cr0.465 Fe0.465
  Ni1, so the comparison of section 1 did not see that they are the same.

The count can also be too low, because a question that names the process only by MPEA's class is ambiguous more often than
one that describes it. With the process written out from the paper, 05 gives 7 questions and 06 gives 8. Both papers were
used that way in the later test on new papers ([its plan](../analysis/PREREGISTRATION-retry-not-found.md)).

The six papers that were already under 5 were not read again.

## 5. Why so few survive

- **About half of MPEA's values, or more, are not written in the text.** 73 of the 152 MPEA values on these papers
  fail the text check, and section 4 shows that the check also passes numbers that stand for something else. For 67 of
  the 73 the number is still absent after a unit change (×1,000, ×100, or Vickers hardness to GPa), so they were most
  likely read off figures or computed. MPEA is a property database, and it records values read off plots (see [RESULTS
  section 9](../analysis/RESULTS.md#9-how-strict-was-the-bar-an-independent-annotation)). A system that searches text
  cannot answer those questions, so the check is right to drop them.
- **The rest of the alloy literature is paywalled.** 71 % of MPEA's papers are closed, and a personal key does not
  reach ScienceDirect.
- **The buffers cannot close the gap.**
  - The original articles behind 02 and 04 hold about 34 and 11 rough questions.
  - The three papers that the collision rule dropped hold about 33.
  - Even at the survival rate before the 5-per-paper minimum (63 of 140 rough questions), all of them together
    would add about 35 questions. That makes about 49 with the corrected count (82 with the first one), under 100
    either way.
