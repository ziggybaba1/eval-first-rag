from __future__ import annotations

from collections.abc import Sequence

from rageval.domain.models import Chunk, Document, EmbeddedChunk, IngestionReport
from rageval.domain.ports import Chunker, Embedder, VectorStore


class IngestionService:
    def __init__(
        self, chunker: Chunker, embedder: Embedder, store: VectorStore
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._store = store

    def ingest(self, documents: Sequence[Document]) -> IngestionReport:
        chunks: list[Chunk] = []
        seen: set[str] = set()
        rejected = 0

        for document in documents:
            if (
                not document.id.strip()
                or not document.text.strip()
                or document.id in seen
            ):
                rejected += 1
                continue
            seen.add(document.id)
            document_chunks = self._chunker.split(document)
            if not document_chunks:
                rejected += 1
                continue
            chunks.extend(document_chunks)

        vectors = self._embedder.embed([chunk.text for chunk in chunks])
        records = [
            EmbeddedChunk(chunk, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._store.upsert(records)
        return IngestionReport(len(seen), len(records), rejected)
