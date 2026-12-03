from rageval.application.ingestion import IngestionService
from rageval.domain.models import Document, IngestionReport


def test_ingests_and_indexes_documents(chunker, embedder, store, document):
    report = IngestionService(chunker, embedder, store).ingest([document])
    assert report == IngestionReport(1, len(chunker.split(document)), 0)
    hits = store.search(embedder.embed(["gamma"])[0], 1)
    assert hits[0].chunk.document_id == "doc-1"


def test_rejects_duplicate_blank_id_and_blank_text(chunker, embedder, store):
    documents = [
        Document("ok", "one two three four five"),
        Document("ok", "duplicate id"),
        Document("  ", "text"),
        Document("blank", "   "),
    ]
    report = IngestionService(chunker, embedder, store).ingest(documents)
    assert (report.documents, report.rejected) == (1, 3)
    assert len(store.search(embedder.embed(["one"])[0], 10)) >= 1


def test_empty_batch(chunker, embedder, store):
    assert IngestionService(chunker, embedder, store).ingest([]) == IngestionReport(
        0, 0, 0
    )
