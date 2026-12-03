from __future__ import annotations

from dataclasses import dataclass

from rageval.application.evaluation import EvaluationService
from rageval.application.generation import GenerationService
from rageval.application.ingestion import IngestionService
from rageval.application.prompting import GroundedPromptBuilder
from rageval.application.retrieval import RetrievalService
from rageval.infrastructure.chunking import WordWindowChunker
from rageval.infrastructure.embeddings import HashingEmbedder
from rageval.infrastructure.llm import ExtractiveLanguageModel
from rageval.infrastructure.vectorstore import InMemoryVectorStore


@dataclass(frozen=True)
class Pipeline:
    ingestion: IngestionService
    retrieval: RetrievalService
    generation: GenerationService
    evaluation: EvaluationService


def build_pipeline(
    dimension: int = 256,
    chunk_size: int = 80,
    chunk_overlap: int = 20,
    max_answer_sentences: int = 3,
) -> Pipeline:
    embedder = HashingEmbedder(dimension)
    store = InMemoryVectorStore()
    chunker = WordWindowChunker(chunk_size, chunk_overlap)
    prompt_builder = GroundedPromptBuilder()
    llm = ExtractiveLanguageModel(max_answer_sentences)
    return Pipeline(
        ingestion=IngestionService(chunker, embedder, store),
        retrieval=RetrievalService(embedder, store),
        generation=GenerationService(prompt_builder, llm),
        evaluation=EvaluationService(),
    )
