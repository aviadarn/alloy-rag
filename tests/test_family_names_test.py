"""The rules of the family-name test, on made-up scores and chunks."""

import pytest

from alloy_rag.chunking import chunk_paper
from alloy_rag.family_names_test import can_act, harm_passes, outcome, refuse_second_run, summary


def rows(hits: dict[str, list[bool]], can: bool = False, group: str = "plain") -> list[dict]:
    return [
        {"qid": f"{paper}-{i}", "paper_id": paper, "hit_ctx": hit, "value_ctx": hit, "figure_only": False}
        | {"group": group, "can_act": can}
        for paper, values in hits.items()
        for i, hit in enumerate(values)
    ]


def both(before: dict, after: dict, **kind) -> dict[str, list[dict]]:
    return {
        "plain@10": rows(before, **kind),
        "switch@10": rows(after, **kind),
        "plain@20": rows(before, **kind),
        "switch@20": rows(after, **kind),
    }


def joined(*parts: dict[str, list[dict]]) -> dict[str, list[dict]]:
    return {key: [row for part in parts for row in part[key]] for key in parts[0]}


PAPERS = [f"p{i}" for i in range(12)]
SAME = {paper: [True] * 10 for paper in PAPERS}


def test_harm_passes_when_nothing_changes_and_fails_on_a_wide_or_large_loss():
    assert harm_passes({"lo": 0.0, "won": 0, "lost": 0})
    assert harm_passes({"lo": -0.049, "won": 1, "lost": 4})
    assert not harm_passes({"lo": -0.05, "won": 0, "lost": 1})
    assert not harm_passes({"lo": -0.02, "won": 0, "lost": 4})


def test_harm_is_judged_only_where_the_switch_cannot_act():
    family = both(
        {f"f{i}": [False] * 5 for i in range(12)}, {f"f{i}": [True] * 5 for i in range(12)}, can=True, group="family"
    )
    plain = both(SAME, SAME)
    lost_but_can_act = both({"q": [True] * 10}, {"q": [False] * 10}, can=True)
    result = summary(joined(family, plain, lost_but_can_act))
    assert result["gain"]["clear"] and result["harm"]["n"] == 120 and result["harm_passes"]
    assert result["reported"]["plain, all, top 10, hit_ctx"]["lost"] == 10
    lost = both(SAME, SAME | {"p0": [False] * 4 + [True] * 6})
    assert not summary(joined(family, lost))["harm_passes"]


def test_the_common_group_is_reported_and_has_no_vote():
    family = both(
        {f"f{i}": [False] * 5 for i in range(12)}, {f"f{i}": [True] * 5 for i in range(12)}, can=True, group="family"
    )
    common = both({"c1": [True] * 10, "c2": [True] * 10}, {"c1": [False] * 10, "c2": [True] * 10}, group="common")
    result = summary(joined(family, both(SAME, SAME), common))
    assert result["harm_passes"] and result["gain"]["n"] == 60
    assert result["reported"]["common, all, top 10, hit_ctx"]["lost"] == 10
    assert result["common_warning"] is True


def test_a_gain_from_one_paper_is_not_clear():
    before = {f"f{i}": [False] * 5 for i in range(12)}
    family = both(before, before | {"f0": [True] * 5}, can=True, group="family")
    assert not summary(joined(family, both(SAME, SAME)))["gain"]["clear"]


def test_outcome_names_each_case():
    assert (
        len(
            {
                outcome(clear, diff, harm)
                for clear, diff in ((True, 0.1), (False, 0.1), (True, -0.1))
                for harm in (True, False)
            }
        )
        == 6
    )


def test_can_act_needs_the_family_of_the_question_in_the_passage():
    chunks = chunk_paper(
        "p", "## Tensile tests of AlxCoCrFeNi alloys\n\n## Results\n\nThe hardness of Al0.3 is 180 HV.\n"
    )
    gold = [chunk for chunk in chunks if "180" in chunk.body]
    assert can_act("What is the Vickers hardness of Al0.3CoCrFeNi?", gold)
    assert not can_act("What is the Vickers hardness of Al0.3CoCrFeNb?", gold)


def test_the_test_runs_once(tmp_path):
    refuse_second_run(tmp_path)
    (tmp_path / "rows.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already"):
        refuse_second_run(tmp_path)
