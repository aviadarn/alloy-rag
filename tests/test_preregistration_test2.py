"""The test2 pre-registration must hold the v2-best settings, k = 10 and the test2 split, each in its fixed spelling."""

from pathlib import Path

from alloy_rag.retrieval_v2 import V2Settings

V2_BEST = "embedder=large,context_in=both,neighbours=1,fusion=rrf,table_rows=0,query_expansion=1"
PATH = Path(__file__).resolve().parents[1] / "analysis" / "PREREGISTRATION-test2.md"


def test_the_test2_preregistration_holds_v2_best_k_and_its_split():
    """run_slice only opens test2 for a v2 run when the file has these three things, so the file is checked here.

    The settings string must be inside one line, and "k = 10" and "split = test2" must each be a whole line.
    """
    lines = [line.strip() for line in PATH.read_text(encoding="utf-8").splitlines()]
    assert V2Settings.parse(V2_BEST).as_string() == V2_BEST
    assert any(V2_BEST in line for line in lines) and "k = 10" in lines and "split = test2" in lines
