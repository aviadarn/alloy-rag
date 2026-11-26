from alloy_rag.inspect import TEST2_BANNER, TEST_BANNER, banner
from alloy_rag.splits import SILVER_NOTE, SILVER_SPLITS, SPLITS, TEST_SPLITS, labels_of, silver_lines, split_labels


def test_test2_is_a_test_split_and_the_only_silver_one():
    assert SPLITS == ("dev", "test", "test2") and TEST_SPLITS == ("test", "test2") and SILVER_SPLITS == ("test2",)


def test_a_question_without_labels_is_litxbench():
    assert labels_of({"qid": "q0001"}) == "litxbench" and labels_of({"labels": "silver"}) == "silver"


def test_split_labels_name_the_kind_of_ground_truth():
    assert [split_labels(split) for split in SPLITS] == ["litxbench", "litxbench", "silver"]


def test_only_test2_gets_the_silver_note():
    assert silver_lines("test2") == [SILVER_NOTE] and silver_lines("test") == [] and banner("dev") is None
    assert banner("test2") == TEST2_BANNER and banner("test") == TEST_BANNER
