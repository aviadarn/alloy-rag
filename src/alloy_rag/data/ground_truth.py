"""The ground-truth table: one row per LitXBench measurement, with composition and process lineage."""

import csv
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path

from litxbench.core.eval import resolve_process_events
from litxbench.core.models import CompMeasurement, Configuration, Measurement, ProcessEvent
from litxbench.litxalloy import papers as litxbench_papers
from pymatgen.core import Composition

from alloy_rag.data.compositions import composition_key, display_formula
from alloy_rag.data.text_format import normalize_inline

_SECTION = re.compile(r"^\d+(\.\d+)*\.?\s")


@dataclass(frozen=True)
class GroundTruthRow:
    paper_id: str
    material_id: str
    material_name: str
    composition: str
    composition_key: str
    process: str
    process_events_json: str
    level: str
    config_name: str
    property: str
    value_raw: str
    value_num: float | None
    qualifier: str
    unit: str
    source: str
    source_type: str
    test_temperature: str = ""
    test_temperature_unit: str = ""
    statistic: str = ""
    measurement_group: str = ""


def condition_key(row: GroundTruthRow) -> tuple[str, str, str, str]:
    """Return the measurement conditions that tell apart rows of one material and property."""
    return (row.test_temperature, row.test_temperature_unit, row.statistic, row.measurement_group)


def _measurement_group(m: Measurement) -> str:
    parts = []
    if m.group_name:
        parts.append(m.group_name)
    if m.percentile is not None:
        parts.append(f"p{m.percentile:g}")
    return ";".join(parts)


def classify_source(source: str | None) -> str:
    """Say what kind of place in the paper a source string points to."""
    if not source:
        return "none"
    if source.startswith("Table"):
        return "table"
    if source.startswith("Fig"):
        return "figure"
    if _SECTION.match(source) and len(source) < 80:
        return "section"
    return "quote"


def _named_inputs(material, experiment) -> list:
    """Return the output materials of this experiment that feed the first-level steps of `material`."""
    by_name = {m.name: m for m in experiment.output_materials if m.name}
    found = []
    for step in material.process_steps or []:
        for name in step.inputs:
            if name in by_name:
                found.append(by_name[name])
    return found


def full_process_events(material, experiment, _visiting: frozenset[int] = frozenset()) -> list[ProcessEvent]:
    """Return the whole process chain, starting with the events of every named input material."""
    if id(material) in _visiting:
        raise ValueError(f"Cycle in process lineage at material {material.name!r}")
    visiting = _visiting | {id(material)}
    events: list[ProcessEvent] = []
    for parent in _named_inputs(material, experiment):
        events.extend(full_process_events(parent, experiment, visiting))
    events.extend(resolve_process_events(material, experiment.synthesis_group_map))
    return events


def material_composition(material, experiment, _visiting: frozenset[int] = frozenset()) -> Composition | None:
    """Return the material's own composition, or else the one of its first named input material."""
    for m in material.measurements:
        if isinstance(m, CompMeasurement):
            return m.composition
    if id(material) in _visiting:
        return None
    visiting = _visiting | {id(material)}
    for parent in _named_inputs(material, experiment):
        comp = material_composition(parent, experiment, visiting)
        if comp is not None:
            return comp
    return None


def _quantity_fields(q) -> tuple[str, str]:
    if q is None:
        return "", ""
    return str(q.numeric_value if q.numeric_value is not None else q.value), str(q.unit)


def _events_json(events: list[ProcessEvent]) -> str:
    out = []
    for e in events:
        temperature, temperature_unit = _quantity_fields(e.temperature)
        duration, duration_unit = _quantity_fields(e.duration)
        out.append(
            {
                "kind": e.kind.name,
                "temperature": temperature,
                "temperature_unit": temperature_unit,
                "duration": duration,
                "duration_unit": duration_unit,
                "description": normalize_inline(e.description) if e.description else "",
            }
        )
    return json.dumps(out, ensure_ascii=False)


def _property_name(kind) -> str:
    # Kinds are str-valued enum members, or plain strings for ad-hoc kinds.
    return kind.name if isinstance(kind, Enum) else str(kind)


def build_ground_truth(papers: Mapping[str, list] | None = None) -> list[GroundTruthRow]:
    """Build the ground-truth rows for a mapping of paper id to experiments.

    With `None` (the default) the rows come from the LitXBench papers, exactly as before. The silver pipeline
    passes its own mapping, for example `{"PMC123": build_experiments(annotation)}`, and gets rows whose
    paper_id is "PMC123" and whose material ids look like "PMC123#m0".
    """
    if papers is None:
        papers = litxbench_papers
    rows: list[GroundTruthRow] = []
    for paper_id, experiments in papers.items():
        index = 0
        for experiment in experiments:
            for material in experiment.output_materials:
                material_id = f"{paper_id}#m{index}"
                index += 1
                comp = material_composition(material, experiment)
                events_json = _events_json(full_process_events(material, experiment))
                base = {
                    "paper_id": paper_id,
                    "material_id": material_id,
                    "material_name": material.name or "",
                    "composition": display_formula(comp) if comp is not None else "",
                    "composition_key": composition_key(comp) if comp is not None else "",
                    "process": material.process or "",
                    "process_events_json": events_json,
                }
                for m in material.measurements:
                    if isinstance(m, Measurement):
                        rows.append(_row(base, m, "material", ""))
                    elif isinstance(m, Configuration):
                        for cm in m.measurements:
                            if isinstance(cm, Measurement):
                                rows.append(_row(base, cm, "configuration", m.name or ""))
    return rows


def _row(base: dict, m: Measurement, level: str, config_name: str) -> GroundTruthRow:
    source = normalize_inline(m.source) if m.source else ""
    temperature, temperature_unit = _quantity_fields(m.temperature)
    return GroundTruthRow(
        **base,
        level=level,
        config_name=config_name,
        property=_property_name(m.kind),
        value_raw=str(m.value),
        value_num=m.numeric_value,
        qualifier=m.value_qualifier.name,
        unit=str(m.unit),
        source=source,
        source_type=classify_source(source),
        test_temperature=temperature,
        test_temperature_unit=temperature_unit,
        statistic=m.measurement_statistic.name if m.measurement_statistic is not None else "",
        measurement_group=_measurement_group(m),
    )


def write_ground_truth_csv(rows: list[GroundTruthRow], path: Path) -> None:
    names = [f.name for f in fields(GroundTruthRow)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for r in rows:
            writer.writerow({n: getattr(r, n) for n in names})
