from __future__ import annotations

import re

from rageval.domain.models import Chunk, Document
from rageval.domain.ports import Chunker

_TOKEN = re.compile(r"\S+")


class WordWindowChunker(Chunker):
    def __init__(self, size: int = 80, overlap: int = 20) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= overlap < size:
            raise ValueError("overlap must be between zero and size")
        self._size = size
        self._overlap = overlap

    def split(self, document: Document) -> list[Chunk]:
        words = _TOKEN.findall(document.text)
        if not words:
            return []
        chunks: list[Chunk] = []
        for index, start in enumerate(range(0, len(words), self._size - self._overlap)):
            text = " ".join(words[start : start + self._size])
            if (
                not text
                or (chunks and chunks[-1].text == text)
                or (chunks and len(words[start : start + self._size]) <= self._overlap)
            ):
                continue
            chunks.append(
                Chunk(
                    id=f"{document.id}::{index}",
                    document_id=document.id,
                    text=text,
                    metadata=dict(document.metadata),
                )
            )
        return chunks
