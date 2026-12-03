from __future__ import annotations

from collections.abc import Sequence

from rageval.domain.models import Answer, Chunk, RetrievalHit
from rageval.domain.ports import LanguageModel, PromptBuilder


class GenerationService:
    def __init__(self, prompt_builder: PromptBuilder, llm: LanguageModel) -> None:
        self._prompt_builder = prompt_builder
        self._llm = llm

    def answer(self, question: str, hits: Sequence[RetrievalHit]) -> Answer:
        if not question.strip():
            raise ValueError("question must not be empty")
        context = tuple(hit.chunk for hit in hits)
        prompt = self._prompt_builder.build(question, context)
        text = self._llm.complete(prompt)
        sources = tuple(dict.fromkeys(chunk.document_id for chunk in context))
        return Answer(text=text, sources=sources, context=context)
