from __future__ import annotations

from collections.abc import Sequence

from rageval.domain.models import Chunk
from rageval.domain.ports import PromptBuilder

INSTRUCTIONS = (
    "Answer the question using only the numbered context passages. "
    "If the context does not contain the answer, reply with \"I don't know\". "
    "Cite every claim with its passage number, e.g. [1]."
)


class GroundedPromptBuilder(PromptBuilder):
    def build(self, question: str, context: Sequence[Chunk]) -> str:
        passages = "\n".join(
            f"[{index}] {chunk.text}" for index, chunk in enumerate(context, start=1)
        )
        return (
            f"{INSTRUCTIONS}\n\nContext:\n{passages}\n\nQuestion: {question}\nAnswer:"
        )
