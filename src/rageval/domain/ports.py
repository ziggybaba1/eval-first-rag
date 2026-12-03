from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from rageval.domain.models import Chunk, Document, EmbeddedChunk, RetrievalHit


class Chunker(ABC):
    @abstractmethod
    def split(self, document: Document) -> list[Chunk]: ...


class Embedder(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, records: Sequence[EmbeddedChunk]) -> None: ...

    @abstractmethod
    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievalHit]: ...


class PromptBuilder(ABC):
    @abstractmethod
    def build(self, question: str, context: Sequence[Chunk]) -> str: ...


class LanguageModel(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str: ...
