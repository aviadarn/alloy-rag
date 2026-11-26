"""The names of the question splits, and which of them are guarded and which are silver.

dev is the split we tune on. test is the LitXBench test split: it is guarded, so we look at it but do not tune on it.
test2 is a second test split whose questions come from papers outside LitXBench. Its ground truth was written by an
LLM and checked blind by another model, not by experts, so its labels are "silver". Every guard that protects test
protects test2 too, and every table that shows a test2 number says that it is silver, so a silver number is never
read as a LitXBench number.

Example: split_labels("test2") is "silver", and split_labels("test") is "litxbench".
"""

SPLITS = ("dev", "test", "test2")
TEST_SPLITS = ("test", "test2")
SILVER_SPLITS = ("test2",)

SILVER_NOTE = (
    "silver labels: the test2 questions come from LLM-written ground truth (Claude Opus 5.5) checked blind by "
    "GPT-6.2-Astra, not from experts; report them apart from the LitXBench numbers"
)
MIXED_WARNING = "this table mixes silver (test2) and LitXBench runs; report them apart"


def labels_of(record: dict) -> str:
    """The label kind of a question record. A record with no "labels" key is a LitXBench question."""
    return record.get("labels", "litxbench")


def split_labels(split: str) -> str:
    """ "silver" for a silver split, "litxbench" for every other one."""
    return "silver" if split in SILVER_SPLITS else "litxbench"


def silver_lines(split: str) -> list[str]:
    """The note to print under a table of this split: the silver note for a silver split, else nothing."""
    return [SILVER_NOTE] if split in SILVER_SPLITS else []
