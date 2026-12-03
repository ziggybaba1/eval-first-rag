from __future__ import annotations

import hashlib
from collections.abc import Sequence

import faiss
import numpy as np

from rageval.domain.models import Chunk, EmbeddedChunk, RetrievalHit
from rageval.domain.ports import VectorStore


class FaissVectorStore(VectorStore):
    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        self._chunks: dict[int, Chunk] = {}

    def upsert(self, records: Sequence[EmbeddedChunk]) -> None:
        if not records:
            return
        ids = []
        for record in records:
            if len(record.vector) != self._dimension:
                raise ValueError("vector dimensions do not match the index")
            chunk_id = _stable_id(record.chunk.id)
            ids.append(chunk_id)
            self._chunks[chunk_id] = record.chunk
        vectors = np.asarray(
            [record.vector for record in records], dtype=np.float32
        )
        id_array = np.asarray(ids, dtype=np.int64)
        self._index.remove_ids(id_array)
        self._index.add_with_ids(vectors, id_array)

    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievalHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(vector) != self._dimension:
            raise ValueError("vector dimensions do not match the index")
        query = np.asarray([vector], dtype=np.float32)
        scores, ids = self._index.search(query, top_k)
        return [
            RetrievalHit(self._chunks[int(chunk_id)], float(score))
            for score, chunk_id in zip(scores[0], ids[0])
            if chunk_id != -1
        ]


def _stable_id(chunk_id: str) -> int:
    digest = hashlib.blake2b(chunk_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)
