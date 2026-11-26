import csv
import json
import re
from collections import Counter
from dataclasses import replace
from functools import cache

import pytest
from pymatgen.core import Composition

from alloy_rag import questions
from alloy_rag.data.compositions import composition_key
from alloy_rag.data.ground_truth import build_ground_truth
from alloy_rag.questions import (
    HAND_ALIASES,
    PROPERTY_FAMILY,
    _shift_last_temperature,
    _shiftable_temperatures,
    assign_split,
    build_question_records,
    condition_text,
    count_distractor_mentions,
    count_summary,
    gold_paper_text,
    paper_alloy_name,
    process_text,
    select_rows,
    split_papers,
    write_review_csv,
)

E21050448 = "doi_10_3390__e21050448"
SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
NCOMMS = "doi_10_1038__ncomms10602"

RECORD_FIELDS = {
    "qid",
    "paper_id",
    "material_id",
    "question",
    "property",
    "gold_value",
    "gold_unit",
    "qualifier",
    "sibling_values",
    "source",
    "source_type",
    "figure_only",
    "answerable",
    "split",
    "composition",
    "composition_formula",
    "alloy_name_source",
    "process_text",
    "conditions",
    "wording",
    "wording_note",
    "unanswerable_kind",
    "distractor_alloy_mentions",
}


@pytest.fixture(scope="module")
def rows():
    return build_ground_truth()


@pytest.fixture(scope="module")
def built(rows):
    return build_question_records(rows, seed=0)


@pytest.fixture(scope="module")
def records(built):
    return built[0]


@pytest.fixture(scope="module")
def dropped(built):
    return built[1]


def find_record(records, material_id, prop):
    return next(r for r in records if r["material_id"] == material_id and r["property"] == prop and r["answerable"])


def composition_key_of(rows, material_id):
    return next(r.composition_key for r in rows if r.material_id == material_id)


def known_temperatures(rows, paper_id, comp_key):
    """Every process and test temperature that any material of this alloy has in this paper."""
    temps = set()
    for r in rows:
        if r.paper_id == paper_id and r.composition_key == comp_key:
            temps |= {float(e["temperature"]) for e in json.loads(r.process_events_json) if e["temperature"]}
            if r.test_temperature:
                temps.add(float(r.test_temperature))
    return temps


# --- select_rows ---


def test_select_rows_keeps_material_level_exact_and_approximate(rows):
    base = next(r for r in rows if r.level == "material" and r.qualifier == "EXACT")
    keep = [base, replace(base, qualifier="APPROXIMATE")]
    skip = [
        replace(base, level="configuration"),
        replace(base, qualifier="ABOVE"),
        replace(base, qualifier="ABOVE_OR_EQUAL"),
        replace(base, value_num=None),
    ]
    assert select_rows(keep + skip) == keep


def test_select_rows_on_real_data(rows):
    selected = select_rows(rows)
    assert len(selected) == 311
    assert {r.level for r in selected} == {"material"}
    assert {r.qualifier for r in selected} == {"EXACT", "APPROXIMATE"}


# --- process_text and condition_text ---


def test_process_text_is_the_full_history_in_order(rows):
    row = next(r for r in rows if r.paper_id == E21050448 and "Temp=700" in r.process)
    text = process_text(row)
    assert text == (
        "vacuum furnace melting, then gas atomization, then hot extrusion, "
        "then annealing at 700 °C for 72 h, then water quenching"
    )
    assert text.index("hot extrusion") < text.index("annealing at 700 °C for 72 h")


def test_condition_text(rows):
    at_77_k = next(
        r for r in rows if r.paper_id == NCOMMS and r.property == "youngs_modulus" and r.test_temperature == "77"
    )
    assert condition_text(at_77_k) == "tested at 77 K"
    mean = next(r for r in rows if r.material_id == f"{E21050448}#m0" and r.property == "grain_size")
    assert condition_text(mean) == "mean value"
    plain = next(r for r in rows if r.material_id == f"{E21050448}#m0" and r.property == "yield_strength_tension")
    assert condition_text(plain) == ""
    percentile = next(r for r in rows if r.measurement_group == "ASTM E-112 optical comparison;p60")
    assert condition_text(percentile) == "measured by ASTM E-112 optical comparison, 60th percentile"


# --- the alloy name a question uses ---


def test_paper_alloy_name_exact_uses_the_papers_spelling():
    # The paper writes "Co33W07Al33Nb24Cr03", with zero padding, not the computed "Co33W7Al33Nb24Cr3".
    text = gold_paper_text("doi_10_1038__s41467_019_10533_1")
    assert paper_alloy_name("Co33W7Al33Nb24Cr3", text, "p") == ("Co33W07Al33Nb24Cr03", "exact")


def test_paper_alloy_name_exact_picks_the_most_frequent_spelling():
    text = "Hf-Mo-Nb-Ta-Ti-Zr was cast. HfMoNbTaTiZr is hard. HfMoNbTaTiZr is brittle."
    assert paper_alloy_name("HfMoNbTaTiZr", text, "p") == ("HfMoNbTaTiZr", "exact")


def test_paper_alloy_name_closest_names_a_measured_composition_by_its_nominal_name():
    text = "The nominal AlCoCrFeNi alloy and the NbTaTiZr alloy were cast."
    assert paper_alloy_name("Al0.21Co0.2Cr0.19Fe0.2Ni0.2", text, "p") == ("AlCoCrFeNi", "closest")


def test_paper_alloy_name_never_borrows_the_name_of_another_studied_alloy():
    text = "The AlCoCrFeNi alloy was compared with its Mo-containing variant."
    other_alloys = {composition_key("AlCoCrFeNi")}
    assert paper_alloy_name("Al0.2Co0.2Cr0.19Fe0.2Ni0.2Mo0.01", text, "p", other_alloys) == (
        "Al0.2Co0.2Cr0.19Fe0.2Ni0.2Mo0.01",
        "formula",
    )


def test_paper_alloy_name_falls_back_to_the_formula():
    assert paper_alloy_name("Al0.5CoCrFeNi", "Only NbTaTiZr is named here.", "p") == ("Al0.5CoCrFeNi", "formula")
    assert paper_alloy_name(Composition("CoCrFeNiMo0.2"), "No formula at all.", "p") == ("CoCrFeNiMo0.2", "formula")


def test_records_name_alloys_as_their_papers_do(records):
    for r in records:
        assert r["alloy_name_source"] in {"exact", "closest", "hand_alias", "formula"}
        if r["alloy_name_source"] == "formula":
            assert r["composition"] == r["composition_formula"]
        else:
            assert r["composition"] in gold_paper_text(r["paper_id"]).translate(SUBSCRIPT_DIGITS)
    renamed = find_record(records, "doi_10_1038__s41467_019_10533_1#m0", "vickers_hardness")
    assert renamed["composition"] == "Co33W07Al33Nb24Cr03"
    assert renamed["question"].startswith("What is the Vickers hardness of Co33W07Al33Nb24Cr03 after")


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def test_hand_aliases_appear_word_for_word_in_their_papers():
    assert HAND_ALIASES
    for (paper_id, _key), alias in HAND_ALIASES.items():
        assert _collapse_whitespace(alias) in _collapse_whitespace(gold_paper_text(paper_id)), (paper_id, alias)


def test_hand_aliases_name_real_alloys_and_keep_materials_apart(rows):
    keys = {(r.paper_id, r.composition_key) for r in rows}
    assert set(HAND_ALIASES) <= keys
    for paper_id in {paper_id for paper_id, _ in HAND_ALIASES}:
        aliases = [alias for (p, _), alias in HAND_ALIASES.items() if p == paper_id]
        assert len(aliases) == len(set(aliases)), paper_id


def test_paper_alloy_name_checks_the_hand_aliases_first(rows):
    for (paper_id, key), alias in HAND_ALIASES.items():
        formula = next(r.composition for r in rows if (r.paper_id, r.composition_key) == (paper_id, key))
        assert paper_alloy_name(formula, gold_paper_text(paper_id), paper_id) == (alias, "hand_alias")
    # Without a paper id there is no alias to look up.
    assert paper_alloy_name("Al0.5CoCrFeNi", "Only NbTaTiZr.", "p")[1] == "formula"


def test_no_answerable_question_of_the_alias_papers_falls_back_to_a_formula(records):
    alias_papers = {paper_id for paper_id, _ in HAND_ALIASES}
    assert alias_papers == {"doi_10_3390__coatings9010016", "doi_10_3390__met10111466", "doi_10_1155__2019__2157592"}
    for r in records:
        if r["paper_id"] in alias_papers and r["answerable"]:
            assert r["alloy_name_source"] != "formula", r["qid"]


def test_the_two_wc_coatings_get_different_names(records):
    names = {
        r["composition"]
        for r in records
        if r["paper_id"] == "doi_10_3390__coatings9010016"
        and r["answerable"]
        and r["alloy_name_source"] == "hand_alias"
    }
    assert {"CoCrFeNi + 10 wt.% WC", "CoCrFeNi + 30 wt.% WC"} <= names


def test_coatings_questions_have_no_long_fractions_unless_they_fall_back(records):
    coatings = [r for r in records if r["paper_id"] == "doi_10_3390__coatings9010016"]
    assert coatings
    for r in coatings:
        assert r["alloy_name_source"] == "formula" or not re.search(r"\d\.\d{4,}", r["composition"])


def test_a_variant_alloy_is_not_named_after_the_base_alloy(records):
    # e21020169 studies a base alloy and Mo and Hf variants; the variants sit within 0.02 of the base alloy.
    base = "Al10Co25Cr8Fe15Ni36Ti6"
    variants = [r for r in records if r["paper_id"] == "doi_10_3390__e21020169" and r["composition_formula"] != base]
    assert variants
    assert all(r["composition"] != base for r in variants)


# --- records ---


def test_records_have_the_contract_fields(records):
    assert all(set(r) == RECORD_FIELDS for r in records)
    qids = [r["qid"] for r in records]
    assert all(re.fullmatch(r"q\d{4}", q) for q in qids)
    assert len(set(qids)) == len(qids)


def test_gold_and_sibling_values_are_floats(records):
    assert all(isinstance(r["gold_value"], float) for r in records if r["answerable"])
    assert all(isinstance(s["value"], float) for r in records for s in r["sibling_values"])


def test_template_question(records):
    q = find_record(records, f"{E21050448}#m2", "fracture_strain_tension")
    assert q["question"] == (
        "What is the tensile fracture strain of CoCrFeNiMo0.2 after vacuum furnace melting, "
        "then gas atomization, then hot extrusion, then annealing at 800 °C for 72 h, then water quenching?"
    )
    assert q["gold_value"] == 30.0
    assert q["wording"] == "template"
    assert q["unanswerable_kind"] == ""


def test_figure_only_follows_source_type(records):
    assert all(r["figure_only"] == (r["source_type"] == "figure") for r in records)
    assert any(r["figure_only"] for r in records)


def test_ncomms_youngs_modulus_conditions_are_distinct(rows, records, dropped):
    questions = [
        r for r in records if r["paper_id"] == NCOMMS and r["property"] == "youngs_modulus" and r["answerable"]
    ]
    assert len(questions) >= 3
    assert len({q["conditions"] for q in questions}) == len(questions)
    dropped_rows = [rows[d["row_id"]] for d in dropped]
    assert not any(r.paper_id == NCOMMS and r.property == "youngs_modulus" for r in dropped_rows)


def test_ambiguous_groups_are_dropped(rows, dropped):
    assert {d["reason"] for d in dropped} <= {"ambiguous", "no_process"}
    ambiguous = {
        (rows[d["row_id"]].material_id, rows[d["row_id"]].property) for d in dropped if d["reason"] == "ambiguous"
    }
    # One material, same conditions, two values.
    assert ("doi_10_3390__e21020122#m3", "crystallite_size") in ambiguous
    assert ("doi_10_1155__2019__2157592#m0", "vickers_hardness") in ambiguous
    # Two materials whose full process reads the same: the SPS pressure is only in a step description.
    assert ("doi_10_3390__met9030351#m0", "transverse_strength") in ambiguous
    assert ("doi_10_3390__met9030351#m2", "transverse_strength") in ambiguous


def test_no_two_questions_in_a_paper_read_the_same(records):
    counts = Counter((r["paper_id"], r["question"]) for r in records)
    assert max(counts.values()) == 1


def test_siblings_hold_the_other_annealing_states_not_itself(records):
    q = find_record(records, f"{E21050448}#m2", "fracture_strain_tension")
    siblings = q["sibling_values"]
    assert sorted(s["value"] for s in siblings) == [55.6, 65.0]
    assert any(s["process_text"].endswith("then hot extrusion") for s in siblings)
    assert any("annealing at 1000 °C for 72 h" in s["process_text"] for s in siblings)
    assert all("annealing at 800 °C" not in s["process_text"] for s in siblings)


def test_siblings_include_the_same_material_under_other_conditions(records):
    q = next(
        r
        for r in records
        if r["paper_id"] == NCOMMS and r["property"] == "youngs_modulus" and r["conditions"] == "tested at 77 K"
    )
    assert sorted(s["conditions"] for s in q["sibling_values"]) == ["tested at 198 K", "tested at 293 K"]


def test_same_seed_gives_the_same_records(rows, records):
    again, _ = build_question_records(rows, seed=0)
    assert again == records


# --- unanswerable questions ---


def test_every_gold_alloy_is_in_one_paper(rows):
    # Unanswerable labels rely on this: "not in this paper" must also mean "not in any gold paper".
    papers_per_alloy = Counter()
    for comp_key in {r.composition_key for r in rows}:
        papers_per_alloy[comp_key] = len({r.paper_id for r in rows if r.composition_key == comp_key})
    assert max(papers_per_alloy.values()) == 1


def test_unanswerable_count_and_kinds(records):
    n_answerable = sum(r["answerable"] for r in records)
    unanswerable = [r for r in records if not r["answerable"]]
    assert abs(len(unanswerable) - round(0.1 * n_answerable)) <= 1
    kinds = Counter(r["unanswerable_kind"] for r in unanswerable)
    assert set(kinds) == {"temperature_shift", "property_swap"}
    assert abs(kinds["temperature_shift"] - kinds["property_swap"]) <= 1
    assert all(r["gold_value"] is None for r in unanswerable)
    assert all(r["unanswerable_kind"] == "" and r["gold_value"] is not None for r in records if r["answerable"])


def test_temperature_shift_names_a_temperature_no_material_has(rows, records):
    shifted = [r for r in records if r["unanswerable_kind"] == "temperature_shift"]
    assert shifted
    for q in shifted:
        comp_key = composition_key_of(rows, q["material_id"])
        in_question = {float(t) for t in re.findall(r"(\d+(?:\.\d+)?) °C", q["process_text"])}
        assert in_question - known_temperatures(rows, q["paper_id"], comp_key)
        assert q["gold_value"] is None
        assert q["answerable"] is False


def test_temperature_shift_moves_steps_that_share_the_temperature_together(records):
    # A heat-up step and its hold share one temperature, so a made-up question must not split them.
    for q in records:
        if q["unanswerable_kind"] == "temperature_shift" and "isothermal holding" in q["process_text"]:
            heat_up = re.search(r"non-isothermal annealing at (\d+) °C", q["process_text"]).group(1)
            hold = re.search(r"isothermal holding at (\d+) °C", q["process_text"]).group(1)
            assert heat_up == hold


def test_property_swap_asks_for_a_property_never_measured(rows, records):
    swapped = [r for r in records if r["unanswerable_kind"] == "property_swap"]
    assert swapped
    for q in swapped:
        comp_key = composition_key_of(rows, q["material_id"])
        measured = {r.property for r in rows if r.paper_id == q["paper_id"] and r.composition_key == comp_key}
        assert q["property"] not in measured
        assert q["sibling_values"] == []
        assert q["answerable"] is False


def test_property_swap_never_picks_a_property_of_the_same_family(rows, records):
    def family(prop):
        return PROPERTY_FAMILY.get(prop, prop)

    for q in (r for r in records if r["unanswerable_kind"] == "property_swap"):
        comp_key = composition_key_of(rows, q["material_id"])
        measured = {r.property for r in rows if r.paper_id == q["paper_id"] and r.composition_key == comp_key}
        assert family(q["property"]) not in {family(p) for p in measured}, q["qid"]


def test_the_two_reviewed_swaps_no_longer_ask_for_a_near_twin(records):
    # The old q0307 asked for compressive yield strength and q0314 for ultimate tensile strength, both next to
    # strengths the paper measures for that alloy.
    for material_id in ("doi_10_3390__e21020122#m5", "doi_10_3390__met9030351#m2"):
        swaps = [r for r in records if r["unanswerable_kind"] == "property_swap" and r["material_id"] == material_id]
        assert all(r["property"] not in ("yield_strength_compression", "ultimate_tensile_strength") for r in swaps)


def event(kind, temperature):
    return {
        "kind": kind,
        "temperature": temperature,
        "temperature_unit": "degree_Celsius",
        "duration": "",
        "duration_unit": "",
    }


def test_temperature_shift_leaves_melting_alone():
    events = [event("InductionMelting", "1400"), event("Annealing", "900"), event("Press", "")]
    shifted = _shift_last_temperature(events, taken=set())
    assert [e["temperature"] for e in shifted] == ["1400", "950", ""]
    # A step at the same temperature as the melt is not moved with the anneal.
    same = [event("InductionMelting", "900"), event("Annealing", "900")]
    assert [e["temperature"] for e in _shift_last_temperature(same, taken=set())] == ["900", "950"]


def test_a_row_with_only_a_melting_temperature_is_not_a_shift_candidate():
    only_melting = [event("InductionMelting", "1400"), event("AsCast", "")]
    assert _shiftable_temperatures(only_melting) == []


def test_shifted_questions_keep_their_melting_steps(records):
    originals = {r["material_id"]: r["process_text"] for r in records if r["answerable"]}
    for q in (r for r in records if r["unanswerable_kind"] == "temperature_shift"):
        for step in q["process_text"].split(", then "):
            if "melting" in step:
                assert step in originals[q["material_id"]], q["qid"]


def test_qids_are_shuffled_so_unanswerable_questions_are_not_the_last_block(rows, records):
    unanswerable = [int(r["qid"][1:]) for r in records if not r["answerable"]]
    answerable = [int(r["qid"][1:]) for r in records if r["answerable"]]
    assert min(unanswerable) < max(answerable)
    assert max(unanswerable) - min(unanswerable) + 1 > len(unanswerable)
    assert sorted(unanswerable + answerable) == list(range(1, len(records) + 1))
    again, _ = build_question_records(rows, seed=0)
    assert [(r["qid"], r["question"]) for r in again] == [(r["qid"], r["question"]) for r in records]


# --- split ---


def test_split_papers(rows, records):
    paper_ids = {r.paper_id for r in rows}
    dev, seed_used = split_papers(paper_ids, records, seed=0)
    assert len(dev) == 6 and dev <= paper_ids
    assert split_papers(paper_ids, records, seed=0) == (dev, seed_used)
    test = paper_ids - dev
    assert len(test) == 13 and not dev & test
    assert sum(r["answerable"] and r["paper_id"] in dev for r in records) >= 80


def test_split_papers_tries_the_next_seed_until_dev_is_big_enough():
    paper_ids = {f"p{i:02d}" for i in range(19)}
    records = [{"paper_id": "p00", "answerable": True} for _ in range(80)]
    dev, seed_used = split_papers(paper_ids, records, seed=0)
    assert "p00" in dev
    assert split_papers(paper_ids, records, seed=seed_used) == (dev, seed_used)


def test_assign_split():
    records = [{"paper_id": "a", "split": ""}, {"paper_id": "b", "split": ""}]
    assign_split(records, {"a"})
    assert [r["split"] for r in records] == ["dev", "test"]


# --- outputs ---


def test_review_csv_has_50_answerable_questions_with_empty_check_columns(records, tmp_path):
    path = tmp_path / "review.csv"
    write_review_csv(records, path, seed=0)
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lines = list(reader)
    assert reader.fieldnames == [
        "qid",
        "question",
        "composition",
        "process_text",
        "conditions",
        "property",
        "gold_value",
        "gold_unit",
        "ok",
        "note",
    ]
    assert len(lines) == 50
    answerable_qids = {r["qid"] for r in records if r["answerable"]}
    assert {line["qid"] for line in lines} <= answerable_qids
    assert all(line["ok"] == "" and line["note"] == "" for line in lines)


def test_distractor_alloy_mentions_count_papers_by_formula_or_name(rows):
    q235 = next(r.composition for r in rows if r.composition_key == "C0.007Fe0.984Mn0.005P0.000S0.000Si0.004")
    records = [
        {"composition_formula": "CoCrFeNiMo0.2"},
        {"composition_formula": q235},
        {"composition_formula": "AlCoCrFeNi"},
    ]
    texts = [
        "We cast Co-Cr-Fe-Ni-Mo0.2 once, and CoCrFeNiMo0.2 again.",  # two mentions, one paper
        "A Q235 steel plate next to FeCoCrNiMo0.2.",
        "Nothing about these alloys.",
    ]
    count_distractor_mentions(records, texts)
    assert [r["distractor_alloy_mentions"] for r in records] == [2, 1, 0]


def test_distractor_alloy_mentions_is_unknown_until_counted(rows):
    records, _ = build_question_records(rows, seed=0)
    assert {r["distractor_alloy_mentions"] for r in records} == {None}


@cache
def _all_rows():
    return build_ground_truth()


def rows_for(paper_id):
    """The ground-truth rows of one paper."""
    return [r for r in _all_rows() if r.paper_id == paper_id]


def test_alloy_names_come_from_the_paper_text_it_is_given():
    rows = [replace(r, paper_id="PMC1") for r in rows_for(E21050448)]
    text = "The CoCrFeNiMo0.20 alloy. CoCrFeNiMo0.20 was extruded."
    records, _ = build_question_records(rows, seed=0, paper_text=lambda paper_id: text)
    assert {(r["composition"], r["alloy_name_source"]) for r in records} == {("CoCrFeNiMo0.20", "exact")}


def test_a_lenient_build_makes_fewer_unanswerable_questions_instead_of_failing(monkeypatch):
    monkeypatch.setattr(questions, "UNANSWERABLE_SHARE", 1.0)  # asks for 7 on this paper; only 2 shifts exist
    with pytest.raises(ValueError, match="temperature-shift"):
        build_question_records(rows_for(E21050448), seed=0)
    records, _ = build_question_records(rows_for(E21050448), seed=0, strict_unanswerable=False)
    assert 0 < sum(not r["answerable"] for r in records) < 7


def test_count_summary_counts_the_splits_it_is_given():
    records = [
        {
            "split": "test2",
            "answerable": True,
            "figure_only": False,
            "unanswerable_kind": "",
            "wording": "template",
            "alloy_name_source": "exact",
            "distractor_alloy_mentions": 0,
        }
    ]
    assert count_summary(records, [], splits=("test2",))["test2"]["answerable"] == 1
