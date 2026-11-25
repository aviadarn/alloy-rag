import pytest

from alloy_rag.bootstrap import cluster_bootstrap, paired_bootstrap, verdict


def make_rows(papers: dict[str, list[bool | None]], prefix: str = "q") -> list[dict]:
    """One row per question, as {"qid", "paper", "correct"}. The qids run q1, q2, ... across the papers in order.

    None stands for a question where the metric has no value, like hit@10 when the gold chunk was not located.
    """
    rows = []
    for paper, results in papers.items():
        for correct in results:
            rows.append({"qid": f"{prefix}{len(rows) + 1}", "paper": paper, "correct": correct})
    return rows


def accuracy(rows: list[dict]) -> float | None:
    """The share of rows that are right, over the rows where "correct" is set. None when no row has it."""
    values = [row["correct"] for row in rows if row["correct"] is not None]
    return sum(values) / len(values) if values else None


def by_paper(row: dict) -> str:
    return row["paper"]


def by_question(row: dict) -> str:
    return row["qid"]


# Eight papers of different sizes and different accuracy, so the resamples spread out.
MIXED = make_rows(
    {
        "p1": [True, True, False],
        "p2": [True, False, False, False, True],
        "p3": [True] * 6,
        "p4": [False, False],
        "p5": [True, True, True, False],
        "p6": [False, True, False, True, False, True, False],
        "p7": [True],
        "p8": [False, False, False, True],
    }
)


def width(result: dict) -> float:
    return result["hi"] - result["lo"]


# --- cluster_bootstrap ---


def test_the_same_seed_gives_the_same_interval_and_another_seed_a_slightly_different_one():
    first = cluster_bootstrap(MIXED, accuracy, by_paper, seed=0)
    again = cluster_bootstrap(MIXED, accuracy, by_paper, seed=0)
    other = cluster_bootstrap(MIXED, accuracy, by_paper, seed=1)

    assert first == again
    assert other["point"] == first["point"]
    assert (other["lo"], other["hi"]) != (first["lo"], first["hi"])
    # Another seed moves the ends only a little: both are estimates of the same interval.
    assert abs(other["lo"] - first["lo"]) < 0.05 and abs(other["hi"] - first["hi"]) < 0.05


def test_the_result_has_the_point_the_interval_and_the_counts():
    result = cluster_bootstrap(MIXED, accuracy, by_paper)

    assert result["point"] == 18 / 32  # 2 + 2 + 6 + 0 + 3 + 3 + 1 + 1 right
    assert result["lo"] < result["point"] < result["hi"]
    assert (result["n_clusters"], result["n_rows"], result["n_skipped"]) == (8, 32, 0)


def test_with_one_paper_the_paper_level_interval_collapses_to_the_point():
    rows = make_rows({"only": [True, False, True, True]})

    result = cluster_bootstrap(rows, accuracy, by_paper)

    # Every resample draws that one paper, so every resample has the same rows.
    assert result["point"] == result["lo"] == result["hi"] == 0.75
    assert (result["n_clusters"], result["n_rows"]) == (1, 4)


def test_when_questions_of_a_paper_move_together_the_paper_level_interval_is_wider():
    # Ten papers of ten questions. A paper is either all right or all wrong, so its questions are perfectly
    # correlated: the data hold only 10 independent results, not 100.
    rows = make_rows({f"p{i}": [i % 2 == 0] * 10 for i in range(10)})

    paper_level = cluster_bootstrap(rows, accuracy, by_paper)
    question_level = cluster_bootstrap(rows, accuracy, by_question)

    assert paper_level["point"] == question_level["point"] == 0.5
    assert (paper_level["n_clusters"], question_level["n_clusters"]) == (10, 100)
    # Resampling single questions treats them as 100 independent results, so its interval is far too narrow.
    assert width(paper_level) > 2 * width(question_level)


def test_resamples_where_the_metric_is_undefined_are_skipped_and_counted():
    # Only p1 has questions with a value. A resample that misses p1 has no value at all.
    rows = make_rows({"p1": [True, False], "p2": [None, None], "p3": [None]})

    result = cluster_bootstrap(rows, accuracy, by_paper, B=2000)

    assert result["point"] == 0.5
    # A resample misses p1 with chance (2/3)^3, about 30 %.
    assert 400 < result["n_skipped"] < 800
    assert 0.0 <= result["lo"] <= result["hi"] <= 1.0


def test_a_metric_undefined_on_all_rows_has_no_point_and_no_interval():
    rows = make_rows({"p1": [None], "p2": [None, None]})

    result = cluster_bootstrap(rows, accuracy, by_paper, B=100)

    assert (result["point"], result["lo"], result["hi"]) == (None, None, None)
    assert result["n_skipped"] == 100


def test_no_rows_give_no_interval():
    result = cluster_bootstrap([], accuracy, by_paper)

    assert (result["point"], result["lo"], result["hi"]) == (None, None, None)
    assert (result["n_clusters"], result["n_rows"]) == (0, 0)


# --- paired_bootstrap ---


def test_a_run_paired_with_itself_has_diff_zero_and_the_interval_zero_to_zero():
    result = paired_bootstrap(MIXED, MIXED, accuracy, by_paper)

    assert (result["diff"], result["lo"], result["hi"]) == (0.0, 0.0, 0.0)
    assert (result["n_clusters"], result["n_rows"], result["n_dropped"]) == (8, 32, 0)


def test_the_paired_diff_is_b_minus_a():
    all_wrong = make_rows({"p1": [False, False], "p2": [False]})
    all_right = make_rows({"p1": [True, True], "p2": [True]})

    result = paired_bootstrap(all_wrong, all_right, accuracy, by_paper)

    assert (result["a"], result["b"]) == (0.0, 1.0)
    # B is right everywhere and A wrong everywhere, so every resample gives B minus A = 1.
    assert (result["diff"], result["lo"], result["hi"]) == (1.0, 1.0, 1.0)


def test_the_paired_bootstrap_draws_the_same_papers_for_both_runs():
    # B is right exactly where A is right, plus one more question in p3. With the same papers drawn for both runs,
    # B minus A is never below 0. Drawing papers apart for each run would give negative differences too.
    run_a = make_rows({"p1": [True, False], "p2": [False, False], "p3": [True, False, False]})
    run_b = make_rows({"p1": [True, False], "p2": [False, False], "p3": [True, True, False]})

    result = paired_bootstrap(run_a, run_b, accuracy, by_paper)

    assert result["diff"] == pytest.approx(1 / 7)
    assert result["lo"] == 0.0 and result["hi"] > 0.0


def test_the_paired_bootstrap_uses_only_questions_in_both_runs_and_counts_the_dropped_ones():
    run_a = make_rows({"p1": [True, True, True], "p2": [True, False, False]})  # q1 to q6
    run_b = make_rows({"p1": [False, True, True], "p2": [True]})  # q1 to q4
    run_b.append({"qid": "q7", "paper": "p2", "correct": True})  # a question that only run B has

    result = paired_bootstrap(run_a, run_b, accuracy, by_paper)

    # q5 and q6 are only in A, and q7 only in B. Over the shared q1 to q4, A is right 4 times and B 3 times.
    assert (result["n_rows"], result["n_dropped"]) == (4, 3)
    assert (result["a"], result["b"], result["diff"]) == (1.0, 0.75, -0.25)


def test_the_paired_bootstrap_refuses_a_run_with_a_question_twice():
    twice = MIXED + MIXED[:1]
    with pytest.raises(ValueError, match="q1"):
        paired_bootstrap(twice, MIXED, accuracy, by_paper)


def test_a_metric_undefined_in_one_run_has_no_paired_diff():
    run_a = make_rows({"p1": [None, None]})
    run_b = make_rows({"p1": [True, False]})

    result = paired_bootstrap(run_a, run_b, accuracy, by_paper, B=50)

    assert (result["diff"], result["lo"], result["hi"]) == (None, None, None)
    assert result["n_skipped"] == 50


# --- verdict ---


def paired(diff: float, lo: float, hi: float) -> dict:
    return {"diff": diff, "lo": lo, "hi": hi}


def test_an_interval_that_excludes_zero_and_a_diff_above_the_aa_gap_is_a_clear_difference():
    assert verdict(paired(0.10, 0.02, 0.18), aa_gap=0.05) == "clear difference"
    assert verdict(paired(-0.10, -0.18, -0.02), aa_gap=0.05) == "clear difference"


def test_without_an_aa_pair_only_the_interval_decides():
    assert verdict(paired(0.10, 0.02, 0.18), aa_gap=None) == "clear difference"
    assert verdict(paired(0.10, -0.02, 0.18), aa_gap=None) == "no clear difference"


def test_an_interval_that_includes_zero_is_no_clear_difference():
    assert verdict(paired(0.05, -0.01, 0.11), aa_gap=0.0) == "no clear difference"
    # An end exactly at 0 still includes 0.
    assert verdict(paired(0.05, 0.0, 0.11), aa_gap=0.0) == "no clear difference"
    assert verdict(paired(-0.05, -0.11, 0.0), aa_gap=0.0) == "no clear difference"


def test_an_interval_that_excludes_zero_with_a_diff_at_or_below_the_aa_gap_is_no_clear_difference():
    assert verdict(paired(0.04, 0.01, 0.07), aa_gap=0.04) == "no clear difference"
    assert verdict(paired(0.04, 0.01, 0.07), aa_gap=0.06) == "no clear difference"
    assert verdict(paired(-0.04, -0.07, -0.01), aa_gap=0.06) == "no clear difference"


def test_a_diff_that_could_not_be_measured_has_no_verdict():
    assert verdict({"diff": None, "lo": None, "hi": None}, aa_gap=0.01) == "not measurable"
