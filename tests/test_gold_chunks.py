import alloy_rag.scoring
from alloy_rag.chunking import Chunk
from alloy_rag.gold_chunks import chunks_by_paper, locate_gold_chunks


def test_the_scorer_and_the_oracle_locate_gold_chunks_with_the_same_function():
    # The rules themselves are tested in test_scoring.py, through the scorer's import. The oracle row must use the
    # very same rules, so that its chunks are exactly the chunks the scorer counts as gold.
    assert alloy_rag.scoring.locate_gold_chunks is locate_gold_chunks


def test_a_table_source_is_located_from_this_module():
    table = Chunk("g::0001", "g", "3. Results", "table", "", "Table 2. Hardness.\n\n| Al0 | 121 |")
    text = Chunk("g::0002", "g", "3. Results", "text", "", "Table 2 shows the hardness.")
    question = {"paper_id": "g", "source_type": "table", "source": "Table 2"}
    assert locate_gold_chunks(question, {"g": [table, text]}) == ["g::0001"]


def test_chunks_by_paper_lists_each_paper_in_document_order():
    chunks = [Chunk(cid, cid.split("::")[0], "S", "text", "", "x") for cid in ("b::0001", "a::0000", "b::0000")]
    grouped = chunks_by_paper(chunks)
    assert {paper: [c.chunk_id for c in group] for paper, group in grouped.items()} == {
        "a": ["a::0000"],
        "b": ["b::0000", "b::0001"],
    }
