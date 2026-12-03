import pytest

from rageval.bootstrap import build_pipeline
from rageval.domain.models import Document
from rageval.infrastructure.chunking import WordWindowChunker
from rageval.infrastructure.embeddings import HashingEmbedder
from rageval.infrastructure.vectorstore import InMemoryVectorStore


@pytest.fixture
def embedder():
    return HashingEmbedder(64)


@pytest.fixture
def store():
    return InMemoryVectorStore()


@pytest.fixture
def chunker():
    return WordWindowChunker(size=5, overlap=1)


@pytest.fixture
def document():
    return Document(
        "doc-1",
        "alpha beta gamma delta epsilon zeta eta theta",
        {"source": "unit"},
    )


@pytest.fixture
def pipeline():
    return build_pipeline()
