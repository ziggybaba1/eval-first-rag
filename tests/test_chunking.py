import pytest

from rageval.domain.models import Document
from rageval.infrastructure.chunking import WordWindowChunker


def test_windows_with_overlap_and_stable_ids():
    chunks = WordWindowChunker(size=4, overlap=2).split(
        Document("d", "w1 w2 w3 w4 w5 w6 w7 w8")
    )
    assert [chunk.text for chunk in chunks] == [
        "w1 w2 w3 w4",
        "w3 w4 w5 w6",
        "w5 w6 w7 w8",
    ]
    assert [chunk.id for chunk in chunks] == ["d::0", "d::1", "d::2"]


def test_short_document_produces_one_chunk():
    chunks = WordWindowChunker(size=10, overlap=0).split(Document("d", "one two"))
    assert len(chunks) == 1
    assert chunks[0].text == "one two"


def test_empty_document_produces_no_chunks():
    assert WordWindowChunker().split(Document("d", "   ")) == []


def test_metadata_is_copied():
    chunks = WordWindowChunker(size=2, overlap=0).split(
        Document("d", "a b", {"topic": "x"})
    )
    assert chunks[0].metadata == {"topic": "x"}


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-1, 0), (4, 4), (4, 5), (4, -1)],
)
def test_invalid_configuration(size, overlap):
    with pytest.raises(ValueError):
        WordWindowChunker(size, overlap)
