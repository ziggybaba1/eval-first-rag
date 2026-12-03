from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: Chunk
    vector: tuple[float, ...]


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]
    context: tuple[Chunk, ...]


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_chunk_ids: frozenset[str]
    top_k: int = 3

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("question must not be empty")
        if not self.expected_chunk_ids:
            raise ValueError("expected_chunk_ids must not be empty")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True)
class AnswerCase:
    answer: str
    context: tuple[Chunk, ...]


@dataclass(frozen=True)
class IngestionReport:
    documents: int
    chunks: int
    rejected: int


@dataclass(frozen=True)
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    hit_rate: float
    cases: int


@dataclass(frozen=True)
class AnswerMetrics:
    groundedness: float
    citation_coverage: float
    hallucination_rate: float
    cases: int


@dataclass(frozen=True)
class EvaluationReport:
    retrieval: RetrievalMetrics
    answers: AnswerMetrics


@dataclass(frozen=True)
class Regression:
    metric: str
    baseline: float
    candidate: float
    delta: float


@dataclass(frozen=True)
class RegressionReport:
    regressions: tuple[Regression, ...]

    @property
    def passed(self) -> bool:
        return not self.regressions
