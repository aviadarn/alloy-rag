"""The rule of the practice run, on made-up scores."""

from alloy_rag.family_names_dev import SOURCE_PAPERS, changed_lists, verdict


def rows(hits: dict[str, list[bool]]) -> tuple[list[dict], dict[str, str]]:
    hits = hits | {"unchanged": [True, False]}  # a second paper outside the two, so that one can be left out
    made = [
        {"qid": f"{paper}-{i}", "paper_id": paper, "hit_ctx": hit, "figure_only": False}
        for paper, values in hits.items()
        for i, hit in enumerate(values)
    ]
    return made, {row["qid"]: row["paper_id"] for row in made}


def judge(before: dict[str, list[bool]], after: dict[str, list[bool]]) -> tuple[bool, bool, bool]:
    (a, paper_of), (b, _) = rows(before), rows(after)
    result = verdict(a, b, paper_of)
    return result["first"], result["second"], result["passes"]


def test_a_gain_on_the_two_source_papers_passes_only_without_harm_elsewhere():
    one, two = SOURCE_PAPERS
    before = {one: [False] * 5, two: [False] * 5, "other": [True, False, True]}
    assert judge(before, {one: [True] * 5, two: [True] * 5, "other": [True, False, True]}) == (True, True, True)
    assert judge(before, {one: [True] * 5, two: [True] * 5, "other": [False, False, True]}) == (True, False, False)


def test_a_gain_from_one_paper_fails():
    one, two = SOURCE_PAPERS
    before = {one: [False] * 5, two: [False] * 5, "other": [True, False]}
    assert judge(before, {one: [True] * 5, two: [False] * 5, "other": [True, False]}) == (False, True, False)


def test_changed_lists():
    saved = [{"qid": "q1", "retrieved_chunk_ids": ["a", "b"]}, {"qid": "q2", "retrieved_chunk_ids": ["c", "a"]}]
    assert changed_lists({"q1": ["a", "b", "c"], "q2": ["a", "c"]}, saved) == ["q2"]
