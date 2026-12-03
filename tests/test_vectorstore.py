import math

import pytest

from rageval.domain.models import Chunk, EmbeddedChunk
from rageval.infrastructure.vectorstore import InMemoryVectorStore


def _record(chunk_id, vector):
    return EmbeddedChunk(Chunk(chunk_id, "doc", chunk_id), tuple(vector))


def test_search_ranks_by_similarity():
    store = InMemoryVectorStore()
    store.upsert([_record("far", [0.0, 1.0]), _record("near", [1.0, 0.0])])
    hits = store.search([1.0, 0.0], 2)
    assert [hit.chunk.id for hit in hits] == ["near", "far"]
    assert hits[0].score > hits[1].score


def test_upsert_replaces_existing_record_by_id():
    store = InMemoryVectorStore()
    store.upsert([_record("a", [1.0, 0.0])])
    store.upsert([_record("a", [0.0, 1.0])])
    hits = store.search([1.0, 0.0], 1)
    assert math.isclose(hits[0].score, 0.0, abs_tol=1e-9)


def test_top_k_limits_results_and_empty_store_returns_nothing():
    store = InMemoryVectorStore()
    assert store.search([1.0, 0.0], 3) == []
    store.upsert([_record("a", [1.0, 0.0]), _record("b", [0.0, 1.0])])
    assert len(store.search([1.0, 0.0], 1)) == 1


def test_zero_vector_scores_zero():
    store = InMemoryVectorStore()
    store.upsert([_record("a", [0.0, 0.0])])
    assert store.search([1.0, 0.0], 1)[0].score == 0.0


def test_dimension_mismatch_is_rejected():
    store = InMemoryVectorStore()
    store.upsert([_record("a", [1.0, 0.0])])
    with pytest.raises(ValueError, match="dimensions"):
        store.search([1.0, 0.0, 0.0], 1)


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        InMemoryVectorStore().search([1.0], 0)
