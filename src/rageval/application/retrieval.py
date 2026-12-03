from __future__ import annotations

from collections.abc import Sequence

from rageval.domain.models import RetrievalHit
from rageval.domain.ports import Embedder, VectorStore


class RetrievalService:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = self._embedder.embed([query])[0]
        return self._store.search(vector, top_k)
