"""95 % confidence intervals by bootstrap, resampling whole papers instead of single questions (D19).

Why papers: the questions of one paper are correlated. One dev table carries 30 questions, so if the model misreads
that table, it misses many questions together. The data then hold far fewer independent results than questions,
and the test split has only 13 papers. So the unit that varies is the paper, and the bootstrap resamples papers.

The method, in plain words:

1. Group the score rows by paper. Say there are 6 papers.
2. One resample: draw 6 papers at random, with replacement. A paper drawn twice adds all of its questions twice,
   and a paper never drawn adds none. Pool the rows of the drawn papers and compute the metric on them.
   Example: the draw (p1, p1, p4, p5, p5, p5) holds every question of p1 twice, of p4 once and of p5 three times.
3. Repeat B = 2000 times. The 95 % interval is the middle 95 % of the 2000 values: from the 2.5th to the 97.5th
   percentile. This is the percentile interval.
4. A resample can have no value for the metric. For example, it may hold no unanswerable question, so it has no
   abstention accuracy. Such a resample is skipped, and the number skipped is reported.

The question-level bootstrap is the same method with each question as its own group. It treats the questions as
independent, so its interval is narrower than it should be. It is kept only for comparison, never as the headline.

A paired comparison of runs A and B on the same questions draws the same papers for both runs in each resample, and
records B minus A. Both runs find the same papers hard or easy, and drawing the same papers cancels that shared
part. So the paired interval of the difference is narrower than two separate intervals would suggest.

The random generator is numpy's default_rng with a fixed seed, so the same rows always give the same interval.

Two helpers describe what the interval cannot show:

- A rate of 0 % or 100 % gives an interval of zero width, because every resample is also 0 % or 100 %. For those,
  rate_counts gives the count (such as 14 of 14) and wilson_interval a question-level Wilson interval. The Wilson
  interval treats the questions as independent, so it ignores the paper clustering, and it is labelled that way.
- per_cluster and leave_one_out show how much single papers drive a paired difference: the difference on each paper
  alone, and the paired bootstrap again with each paper left out in turn. They describe; they decide nothing.
"""

import math
from collections.abc import Callable

import numpy as np

# A metric reads a list of score rows and gives a number, or None when the rows hold no value for it.
Metric = Callable[[list[dict]], float | None]
# The group (cluster) of a row: its paper id for the headline, or its qid for the question-level comparison.
ClusterOf = Callable[[dict], str]

# The middle 95 % of the resampled values: from the 2.5th to the 97.5th percentile.
PERCENTILES = (2.5, 97.5)
# The normal quantile of a 95 % interval, for the Wilson interval.
Z_95 = 1.959963984540054
CLEAR = "clear difference"
NOT_CLEAR = "no clear difference"


def cluster_bootstrap(rows: list[dict], metric: Metric, cluster_of: ClusterOf, B: int = 2000, seed: int = 0) -> dict:
    """The metric on all rows, with its 95 % percentile interval from B resamples of whole clusters.

    Returns {point, lo, hi, n_clusters, n_rows, n_skipped}. n_skipped counts the resamples where the metric had no
    value. lo and hi are None when no resample had a value.
    """
    groups = _groups(rows, cluster_of)
    values = [metric(_pool(groups, draw)) for draw in _draws(len(groups), B, seed)]
    return {
        "point": metric(rows),
        **_interval(values),
        "n_clusters": len(groups),
        "n_rows": len(rows),
    }


def paired_bootstrap(
    rows_a: list[dict], rows_b: list[dict], metric: Metric, cluster_of: ClusterOf, B: int = 2000, seed: int = 0
) -> dict:
    """The difference B minus A of the metric, with its 95 % interval, from resampling the same clusters for both.

    The two runs are aligned by qid. Only the questions in both runs are used, and n_dropped counts the questions
    that only one of the two runs has. The cluster of a question is read from run A's row.
    Returns {a, b, diff, lo, hi, n_clusters, n_rows, n_dropped, n_skipped}: a and b are the metric of each run on
    the shared questions. diff is None when either run has no value for the metric.
    """
    by_qid_a, by_qid_b = _by_qid(rows_a), _by_qid(rows_b)
    shared = [qid for qid in by_qid_a if qid in by_qid_b]
    shared_a = [by_qid_a[qid] for qid in shared]
    shared_b = [by_qid_b[qid] for qid in shared]
    # Group B's rows exactly like A's: the same clusters, with the same questions in the same order. Then one draw
    # pools the same questions from both runs.
    groups_a = _groups(shared_a, cluster_of)
    groups_b = [[by_qid_b[row["qid"]] for row in group] for group in groups_a]

    diffs = [
        _difference(metric, _pool(groups_a, draw), _pool(groups_b, draw)) for draw in _draws(len(groups_a), B, seed)
    ]
    return {
        "a": metric(shared_a),
        "b": metric(shared_b),
        "diff": _difference(metric, shared_a, shared_b),
        **_interval(diffs),
        "n_clusters": len(groups_a),
        "n_rows": len(shared),
        "n_dropped": len(by_qid_a.keys() ^ by_qid_b.keys()),
    }


def verdict(paired: dict, aa_gap: float | None) -> str:
    """D20: "clear difference" only when the paired interval excludes 0 and the difference is above the noise floor.

    The noise floor is the A/A gap: how far apart two runs with identical configs landed on this metric. Without an
    A/A pair (aa_gap is None), only the interval decides. An interval with an end exactly at 0 includes 0.
    Example: a diff of +4 points with interval [+1, +7] is a clear difference with no A/A pair, but not when the A/A
    gap is 4 points or more. A diff that could not be measured gives "not measurable".
    """
    if paired["diff"] is None or paired["lo"] is None:
        return "not measurable"
    excludes_zero = paired["lo"] > 0 or paired["hi"] < 0
    above_noise = aa_gap is None or abs(paired["diff"]) > aa_gap
    return CLEAR if excludes_zero and above_noise else NOT_CLEAR


def rate_counts(rows: list[dict], metric: Metric) -> tuple[int, int]:
    """The k and n behind a rate: k rows of n count as 1. Example: abstention accuracy 100 % is 14 of 14.

    The counts come from the metric itself, so no metric is defined twice. A row counts in n when the metric of that
    row alone has a value, and in k when that value is 1. This works for a metric that is the share of rows where
    something is true, over the rows where it is set, as every headline rate is. Any other metric is refused.
    """
    values = [value for value in (metric([row]) for row in rows) if value is not None]
    if any(value not in (0.0, 1.0) for value in values):
        raise ValueError("rate_counts needs a metric whose value on one row is 0 or 1")
    return int(sum(values)), len(values)


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The 95 % Wilson score interval for k successes out of n independent trials.

    Unlike the bootstrap, it has width at 0 of n and n of n. Example: 14 of 14 gives about [0.785, 1], so the true
    rate could still be as low as 78.5 %. It treats the n questions as independent, so it ignores the paper
    clustering, and with clustered questions it is too narrow too.
    """
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # At k = 0 or k = n, one end is exactly 0 or 1; rounding could otherwise leave it a hair off.
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return lo, hi


def per_cluster(rows_a: list[dict], rows_b: list[dict], metric: Metric, cluster_of: ClusterOf) -> list[dict]:
    """The metric of each cluster alone, in both runs: [{cluster, a, b, diff}], with the clusters in sorted order.

    diff is B minus A, or None when either run has no value on that cluster. Only questions in both runs are used.
    """
    by_qid_b = _by_qid(rows_b)
    shared_a = [row for row in rows_a if row["qid"] in by_qid_b]
    clusters = sorted({cluster_of(row) for row in shared_a})
    entries = []
    for cluster in clusters:
        group_a = [row for row in shared_a if cluster_of(row) == cluster]
        group_b = [by_qid_b[row["qid"]] for row in group_a]
        entries.append(
            {
                "cluster": cluster,
                "a": metric(group_a),
                "b": metric(group_b),
                "diff": _difference(metric, group_a, group_b),
            }
        )
    return entries


def leave_one_out(
    rows_a: list[dict], rows_b: list[dict], metric: Metric, cluster_of: ClusterOf, B: int = 2000, seed: int = 0
) -> list[dict]:
    """The paired bootstrap again with each cluster left out in turn: [{cluster, **paired_bootstrap result}].

    It shows whether one paper carries a difference. Example: if B minus A is +30 points with all papers, but +12
    points with one paper left out, that one paper carries more than half of the difference.
    """
    # The clusters of the questions both runs contain, as in per_cluster.
    qids_b = {row["qid"] for row in rows_b}
    clusters = sorted({cluster_of(row) for row in rows_a if row["qid"] in qids_b})
    return [
        {
            "cluster": cluster,
            **paired_bootstrap(
                [row for row in rows_a if cluster_of(row) != cluster],
                [row for row in rows_b if cluster_of(row) != cluster],
                metric,
                cluster_of,
                B,
                seed,
            ),
        }
        for cluster in clusters
    ]


def _draws(n_clusters: int, B: int, seed: int) -> np.ndarray:
    """B draws, one per row of the array. Each draw picks n_clusters cluster indices at random, with replacement.

    With no clusters there is nothing to draw, so there are no draws.
    """
    if n_clusters == 0:
        return np.empty((0, 0), dtype=int)
    return np.random.default_rng(seed).integers(0, n_clusters, size=(B, n_clusters))


def _groups(rows: list[dict], cluster_of: ClusterOf) -> list[list[dict]]:
    """The rows grouped by cluster, with the clusters in sorted order and the rows in their original order.

    Sorting the clusters makes the result independent of the order of the rows, so a seed always means the same draw.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(cluster_of(row), []).append(row)
    return [groups[cluster] for cluster in sorted(groups)]


def _pool(groups: list[list[dict]], draw: np.ndarray) -> list[dict]:
    """All rows of the drawn groups. A group drawn twice gives its rows twice."""
    return [row for index in draw for row in groups[index]]


def _difference(metric: Metric, rows_a: list[dict], rows_b: list[dict]) -> float | None:
    """The metric on B minus the metric on A, or None when either has no value."""
    value_a, value_b = metric(rows_a), metric(rows_b)
    return None if value_a is None or value_b is None else value_b - value_a


def _interval(values: list[float | None]) -> dict:
    """The 2.5th and 97.5th percentiles of the values that are set, and how many values were None (skipped)."""
    defined = [value for value in values if value is not None]
    if not defined:
        return {"lo": None, "hi": None, "n_skipped": len(values)}
    lo, hi = np.percentile(defined, PERCENTILES)
    return {"lo": float(lo), "hi": float(hi), "n_skipped": len(values) - len(defined)}


def _by_qid(rows: list[dict]) -> dict[str, dict]:
    """The rows by qid. A run that has a question twice cannot be aligned with another run, so it is refused."""
    by_qid: dict[str, dict] = {}
    for row in rows:
        if row["qid"] in by_qid:
            raise ValueError(f"question {row['qid']} is in the run twice")
        by_qid[row["qid"]] = row
    return by_qid
