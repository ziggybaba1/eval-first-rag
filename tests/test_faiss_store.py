import pytest

faiss = pytest.importorskip("faiss")

from rageval.domain.models import Chunk, EmbeddedChunk
from rageval.infrastructure.faiss_store import FaissVectorStore


def _record(chunk_id, vector):
    return EmbeddedChunk(Chunk(chunk_id, "doc", chunk_id), tuple(vector))


def test_search_ranks_by_inner_product():
    store = FaissVectorStore(3)
    store.upsert([_record("far", [0.0, 1.0, 0.0]), _record("near", [1.0, 0.0, 0.0])])
    hits = store.search([1.0, 0.0, 0.0], 2)
    assert [hit.chunk.id for hit in hits] == ["near", "far"]
    assert hits[0].score > hits[1].score


def test_upsert_replaces_existing_record_by_id():
    store = FaissVectorStore(2)
    store.upsert([_record("a", [1.0, 0.0])])
    store.upsert([_record("a", [0.0, 1.0])])
    hits = store.search([1.0, 0.0], 1)
    assert hits[0].chunk.id == "a"
    assert hits[0].score == pytest.approx(0.0)


def test_empty_store_and_empty_upsert():
    store = FaissVectorStore(2)
    assert store.search([1.0, 0.0], 3) == []
    store.upsert([])
    assert store.search([1.0, 0.0], 3) == []


def test_dimension_and_top_k_validation():
    store = FaissVectorStore(3)
    with pytest.raises(ValueError):
        store.upsert([_record("a", [1.0, 0.0])])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], 1)
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], 0)
    with pytest.raises(ValueError):
        FaissVectorStore(0)
