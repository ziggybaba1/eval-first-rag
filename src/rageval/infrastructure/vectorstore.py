from __future__ import annotations

import math
from collections.abc import Sequence

from rageval.domain.models import EmbeddedChunk, RetrievalHit
from rageval.domain.ports import VectorStore


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._records: dict[str, EmbeddedChunk] = {}

    def upsert(self, records: Sequence[EmbeddedChunk]) -> None:
        for record in records:
            self._records[record.chunk.id] = record

    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievalHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        hits = [
            RetrievalHit(record.chunk, _cosine(vector, record.vector))
            for record in self._records.values()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.id))
        return hits[:top_k]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions do not match")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
