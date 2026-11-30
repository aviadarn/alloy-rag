"""How often do two human teams agree? MPEA's labels and the silver extractor, each against the LitXBench experts.

The MPEA dataset (Borg et al. 2020, Scientific Data 7, 430; github.com/CitrineInformatics/MPEA_dataset, Apache-2.0)
was curated by hand from 265 papers, and 18 of the 19 LitXBench gold papers are among them. So on those 18 papers
there are two human annotations of the same values, made by two teams, and the extractor's v2 annotation as a third.

Each side is compared with the LitXBench experts by one rule: an extracted row matches an expert row when the alloy
(the composition key), the property, the value and the test temperature agree. The value uses the scorer's tolerance
(0.5 % of an exact expert value, 2 % of an approximate one), and a test temperature of 19.5-27.5 °C counts as room
temperature (23 °C) on every side, because MPEA writes 25 °C or 20 °C where the experts often leave it empty. The
process and the statistic are ignored, because MPEA writes the process only as CAST, WROUGHT, ANNEAL, POWDER or
OTHER. Only the properties MPEA has are compared: yield strength, ultimate strength, fracture strain, Vickers
hardness, density, Young's modulus and grain size.

Run it from the repository root, with the MPEA CSV downloaded and the data-v2 folder of the silver runs:
    uv run python analysis/mpea_vs_litxbench.py MPEA_dataset.csv /Users/aviad/Documents/alloy-rag/data-v2
It makes no network call and costs nothing. Its output is results/silver-human-vs-human.txt.
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.gold import gold_paper_ids
from alloy_rag.data.ground_truth import GroundTruthRow, build_ground_truth
from alloy_rag.questions import select_rows
from alloy_rag.silver.calibrate import _extracted_rows, _kelvin, _same_test_temperature, _same_value
from alloy_rag.silver.extract import EXTRACT_FILE
from alloy_rag.silver.ledger import latest_by, read_jsonl, silver_path
from alloy_rag.splits import GOLD_DEV_PAPER_IDS
from alloy_rag.units import to_gold_unit

# Each MPEA value column, its unit, and the LitXBench properties it can stand for, by MPEA's type of test.
# For example, an MPEA "UTS (MPa)" of a compression test ("C") is LitXBench's ultimate_compressive_strength or
# fracture_strength_compression. A column with the key "" does not depend on the type of test.
COLUMNS = {
    "YS (MPa)": ("megapascal", {"T": {"yield_strength_tension"}, "C": {"yield_strength_compression"}}),
    "UTS (MPa)": (
        "megapascal",
        {"T": {"ultimate_tensile_strength"}, "C": {"ultimate_compressive_strength", "fracture_strength_compression"}},
    ),
    "Elongation (%)": (
        "percent",
        {"T": {"fracture_strain_tension"}, "C": {"fracture_strain_compression", "ultimate_strain_compression"}},
    ),
    "Elongation plastic (%)": (
        "percent",
        {"T": {"fracture_strain_tension"}, "C": {"fracture_strain_compression", "ultimate_strain_compression"}},
    ),
    "HV": ("HV", {"": {"vickers_hardness"}}),
    "Exp. Density (g/cm$^3$)": ("gram / centimeter ** 3", {"": {"density"}}),
    "Exp. Young modulus (GPa)": ("gigapascal", {"": {"youngs_modulus"}}),
    "grain size ($\\mu$m)": ("micrometer", {"": {"grain_size"}}),
}
IN_SCOPE = set().union(*(props for _, by_test in COLUMNS.values() for props in by_test.values()))
ROOM_K = (292.65, 300.65)  # 19.5 °C to 27.5 °C


def doi_key(text: str) -> str:
    """Letters and digits only, so "10.1038/s41467-019-08460-2" and "doi_10_1038__s41467_019_08460_2" agree."""
    return re.sub(r"[^a-z0-9]", "", text.lower().removeprefix("doi_"))


def at_room_temperature(row: GroundTruthRow) -> GroundTruthRow:
    """A test temperature of 19.5-27.5 °C becomes 23 °C; for example, MPEA's 25 °C becomes 23 °C."""
    if row.test_temperature:
        kelvin = _kelvin(row.test_temperature, row.test_temperature_unit)
        if ROOM_K[0] <= kelvin <= ROOM_K[1]:
            return replace(row, test_temperature="23.0", test_temperature_unit="degree_Celsius")
    return row


def mpea_rows(mpea_csv: Path) -> dict[str, list[tuple[GroundTruthRow, set[str]]]]:
    """MPEA's values of the gold papers, one row per value, each with the LitXBench properties it can stand for."""
    gold_by_doi = {doi_key(paper_id): paper_id for paper_id in gold_paper_ids()}
    rows: dict[str, list[tuple[GroundTruthRow, set[str]]]] = defaultdict(list)
    with mpea_csv.open(encoding="utf-8-sig") as f:
        for record in csv.DictReader(f):
            paper_id = gold_by_doi.get(doi_key(record["REFERENCE: doi"]))
            if paper_id is None:
                continue
            formula = record["FORMULA"].strip()
            temperature = record["PROPERTY: Test temperature ($^\\circ$C)"].strip()
            test_type = record["PROPERTY: Type of test"].strip()
            for column, (unit, by_test) in COLUMNS.items():
                value = record["PROPERTY: " + column].strip()
                if not value:
                    continue
                # An unknown type of test may be either kind, so a strength without "T" or "C" can match both.
                props = by_test.get("") or by_test.get(test_type) or set().union(*by_test.values())
                row = GroundTruthRow(
                    paper_id=paper_id, material_id="", material_name=formula, composition=formula,
                    composition_key=composition_key(formula), process=record["PROPERTY: Processing method"],
                    process_events_json="[]", level="material", config_name="", property=min(props),
                    value_raw=value, value_num=float(value), qualifier="", unit=unit, source="", source_type="",
                    test_temperature=temperature, test_temperature_unit="degree_Celsius" if temperature else "",
                )  # fmt: skip
                rows[paper_id].append((at_room_temperature(row), props))
    return rows


def value_within(tolerance: float | None):
    """The scorer's value rule when tolerance is None; otherwise a plain relative tolerance, such as 0.05 for 5 %."""
    if tolerance is None:
        return _same_value

    def same(extracted: GroundTruthRow, expert: GroundTruthRow) -> bool:
        if extracted.value_num is None or expert.value_num is None:
            return False
        converted, _ = to_gold_unit(extracted.value_num, extracted.unit, expert.unit)
        return converted is not None and abs(converted - expert.value_num) <= tolerance * abs(expert.value_num)

    return same


def matches(row: GroundTruthRow, props: set[str], expert: GroundTruthRow, same_value) -> bool:
    return (
        row.composition_key == expert.composition_key
        and expert.property in props
        and same_value(replace(row, property=expert.property), expert)
        and _same_test_temperature(row, expert, strict=False)
    )


def miss_reason(row: GroundTruthRow, props: set[str], experts: list[GroundTruthRow], same_value) -> str:
    """alloy: no expert row has this alloy; property: none has this property for it; otherwise value or temperature."""
    same_alloy = [e for e in experts if e.composition_key == row.composition_key]
    if not same_alloy:
        return "alloy"
    same_property = [e for e in same_alloy if e.property in props]
    if not same_property:
        return "property"
    if any(same_value(replace(row, property=e.property), e) for e in same_property):
        return "test temperature"
    return "value"


def score(side, experts, papers, same_value) -> dict:
    """Precision (side rows that match an expert row), recall (expert rows matched) and the reasons of the misses."""
    n = matched = n_expert = matched_expert = 0
    reasons: Counter[str] = Counter()
    for paper_id in papers:
        rows, expert_rows = side[paper_id], experts[paper_id]
        for row, props in rows:
            n += 1
            if any(matches(row, props, e, same_value) for e in expert_rows):
                matched += 1
            else:
                reasons[miss_reason(row, props, expert_rows, same_value)] += 1
        n_expert += len(expert_rows)
        matched_expert += sum(1 for e in expert_rows if any(matches(r, p, e, same_value) for r, p in rows))
    return {"n": n, "matched": matched, "n_expert": n_expert, "matched_expert": matched_expert, "reasons": reasons}


def ratio(part: int, whole: int) -> str:
    return f"{part / whole:.2f} ({part}/{whole})" if whole else "-"


def main(argv: list[str]) -> None:
    mpea_csv, data_dir = Path(argv[0]), Path(argv[1])
    mpea = mpea_rows(mpea_csv)
    papers = sorted(mpea)
    experts: dict[str, list[GroundTruthRow]] = defaultdict(list)
    for row in select_rows(build_ground_truth()):
        if row.paper_id in mpea and row.property in IN_SCOPE:
            experts[row.paper_id].append(at_room_temperature(row))
    last_lines = latest_by([line for line in read_jsonl(silver_path(data_dir, EXTRACT_FILE)) if line["kind"] == "gold"])
    extractor = {}
    for paper_id in papers:
        rows, _ = _extracted_rows(data_dir, paper_id, last_lines.get(paper_id))
        extractor[paper_id] = [(at_room_temperature(r), {r.property}) for r in rows or [] if r.property in IN_SCOPE]

    test_papers = [p for p in papers if p not in GOLD_DEV_PAPER_IDS]
    print(
        f"Gold papers that MPEA also covers: {len(papers)} ({len(test_papers)} test, {len(papers) - len(test_papers)} dev)"
    )
    print(
        "Each side against the LitXBench experts: same alloy, property, value and test temperature; process ignored.\n"
    )
    for title, tolerance in (("The scorer's value tolerance", None), ("A 5 % value tolerance", 0.05)):
        same_value = value_within(tolerance)
        print(f"{title}:")
        print("| Side | Papers | Precision | Recall | Misses |")
        print("| --- | --- | --- | --- | --- |")
        for name, side in (("MPEA (human team)", mpea), ("Silver extractor v2", extractor)):
            for label, group in (("test", test_papers), ("all 18", papers)):
                s = score(side, experts, group, same_value)
                misses = ", ".join(f"{k} {v}" for k, v in s["reasons"].most_common())
                print(f"| {name} | {label} | {ratio(s['matched'], s['n'])} | "
                      f"{ratio(s['matched_expert'], s['n_expert'])} | {misses} |")  # fmt: skip
        print()
    print("Per paper, the scorer's tolerance (matched/rows):")
    print("| Paper | Split | MPEA | Extractor v2 | Expert rows |")
    print("| --- | --- | --- | --- | --- |")
    for paper_id in papers:
        a = score(mpea, experts, [paper_id], _same_value)
        b = score(extractor, experts, [paper_id], _same_value)
        split = "dev" if paper_id in GOLD_DEV_PAPER_IDS else "test"
        print(f"| {paper_id} | {split} | {a['matched']}/{a['n']} | {b['matched']}/{b['n']} | {a['n_expert']} |")


if __name__ == "__main__":
    main(sys.argv[1:])
