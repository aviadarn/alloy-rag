import json

from litxbench.core.units import ureg

from alloy_rag.data.compositions import composition_key
from alloy_rag.data.ground_truth import build_ground_truth, classify_source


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
