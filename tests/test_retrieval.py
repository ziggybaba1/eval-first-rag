import pytest

from rageval.application.ingestion import IngestionService
from rageval.application.retrieval import RetrievalService
from rageval.domain.models import Document


def test_returns_ranked_hits(chunker, embedder, store):
    IngestionService(chunker, embedder, store).ingest(
        [
            Document("a", "alpha beta gamma delta epsilon"),
            Document("b", "omega sigma tau upsilon phi"),
        ]
    )
    service = RetrievalService(embedder, store)
    hits = service.retrieve("gamma delta", 2)
    assert hits[0].chunk.document_id == "a"
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_empty_query_is_rejected(embedder, store):
    with pytest.raises(ValueError):
        RetrievalService(embedder, store).retrieve("   ", 1)


def test_invalid_top_k_is_rejected(embedder, store):
    with pytest.raises(ValueError):
        RetrievalService(embedder, store).retrieve("query", 0)
