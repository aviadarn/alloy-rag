import json
from collections import defaultdict

from litxbench.core.units import ureg

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.ground_truth import build_ground_truth, classify_source, condition_key


def rows_for(pid):
    return [r for r in build_ground_truth() if r.paper_id == pid]


def test_classify_source():
    assert classify_source("Table 1") == "table"
    assert classify_source("Figure 2b caption") == "figure"
    assert classify_source("Fig. 3") == "figure"
    assert classify_source("3.2. Mechanical Properties") == "section"
    assert classify_source("2. Experimental Procedures") == "section"
    assert classify_source("the alloy shows a single FCC structure") == "quote"
    assert classify_source(None) == "none"


def test_known_row_e21050448():
    rows = rows_for("doi_10_3390__e21050448")
    assert {r.composition_key for r in rows} == {composition_key("CoCrFeNiMo0.2")}
    ys = [r for r in rows if r.property == "yield_strength_tension" and r.value_raw == "~400"]
    assert len(ys) == 1
    y = ys[0]
    assert y.value_num == 400.0 and y.qualifier != "EXACT"
    assert ureg(y.unit) == ureg("megapascal")
    assert y.source_type == "section"


def test_lineage_follows_named_inputs():
    rows = rows_for("doi_10_3390__e21050448")
    annealed = [r for r in rows if "Temp=700" in r.process]
    kinds = [e["kind"] for e in json.loads(annealed[0].process_events_json)]
    assert kinds[:3] == ["VacuumFurnace", "GasAtomization", "HotExtrusion"]
    ann = next(e for e in json.loads(annealed[0].process_events_json) if e["kind"] == "Annealing")
    assert float(ann["temperature"]) == 700.0


def test_whole_table_sane():
    rows = build_ground_truth()
    assert len(rows) >= 300
    assert len({r.paper_id for r in rows}) == 19
    assert sum(r.composition_key == "" for r in rows) == 0


def test_conditions_split_ncomms_duplicates():
    rows = [
        r
        for r in rows_for("doi_10_1038__ncomms10602")
        if r.material_id == "doi_10_1038__ncomms10602#m0" and r.property == "youngs_modulus"
    ]
    assert len(rows) >= 3
    keys = [condition_key(r) for r in rows]
    assert len(set(keys)) == len(keys)
    assert any(r.test_temperature for r in rows)


def test_condition_columns_default_empty():
    from litxbench.core.models import Configuration, Measurement
    from litxbench.litxalloy import papers

    expected = []
    for experiment in papers["doi_10_3390__e21050448"]:
        for material in experiment.output_materials:
            for m in material.measurements:
                ms = [m] if isinstance(m, Measurement) else []
                if isinstance(m, Configuration):
                    ms = [c for c in m.measurements if isinstance(c, Measurement)]
                for x in ms:
                    expected.append(str(x.temperature.numeric_value) if x.temperature else "")
    rows = rows_for("doi_10_3390__e21050448")
    assert [r.test_temperature for r in rows] == expected
    assert all(r.test_temperature_unit == "" for r in rows if r.test_temperature == "")


def test_ambiguity_mostly_resolved():
    groups = defaultdict(list)
    for r in build_ground_truth():
        groups[(r.material_id, r.config_name, r.property, condition_key(r))].append(r)
    ambiguous = {k: [r.value_raw for r in v] for k, v in groups.items() if len(v) > 1}
    print(ambiguous)
    assert len(ambiguous) <= 3, ambiguous


def test_build_ground_truth_reads_the_papers_it_is_given():
    from dataclasses import astuple

    from litxbench.litxalloy import papers

    rows = build_ground_truth({"PMC1": papers["doi_10_3390__e21050448"]})
    expert = rows_for("doi_10_3390__e21050448")
    assert {r.paper_id for r in rows} == {"PMC1"} and rows[0].material_id == "PMC1#m0"
    assert [astuple(r)[2:] for r in rows] == [astuple(r)[2:] for r in expert]  # all but paper_id, material_id
