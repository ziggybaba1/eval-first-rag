from __future__ import annotations

import re

from rageval.domain.ports import LanguageModel

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_PASSAGE = re.compile(r"\[(\d+)\]\s*(.*)")
_ABSTENTION = "I don't know."


class ExtractiveLanguageModel(LanguageModel):
    def __init__(self, max_sentences: int = 3) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self._max_sentences = max_sentences

    def complete(self, prompt: str) -> str:
        passages, question = _parse_prompt(prompt)
        question_tokens = set(_TOKEN.findall(question.lower()))
        candidates: list[tuple[int, int, int, str]] = []

        for passage_id, text in passages:
            for position, part in enumerate(_SENTENCE.split(text)):
                sentence = part.strip()
                if not sentence:
                    continue
                overlap = len(
                    set(_TOKEN.findall(sentence.lower())) & question_tokens
                )
                if overlap:
                    candidates.append((overlap, int(passage_id), position, sentence))

        if not candidates:
            return _ABSTENTION

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        selected: list[tuple[int, int, str]] = []
        seen: set[str] = set()
        for _, passage_id, position, sentence in candidates:
            if sentence in seen:
                continue
            seen.add(sentence)
            selected.append((passage_id, position, sentence))
            if len(selected) == self._max_sentences:
                break
        selected.sort(key=lambda item: (item[0], item[1]))
        return " ".join(
            f"[{passage_id}] {sentence}" for passage_id, _, sentence in selected
        )


class OpenAILanguageModel(LanguageModel):
    def __init__(self, model: str = "gpt-4o-mini", client: object | None = None) -> None:
        self._model = model
        self._client = client

    def complete(self, prompt: str) -> str:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()


def _parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    _, marker, remainder = prompt.partition("\n\nContext:\n")
    if not marker:
        raise ValueError("prompt is missing the context section")
    context_block, marker, question_block = remainder.partition("\n\nQuestion: ")
    if not marker:
        raise ValueError("prompt is missing the question section")
    passages = [
        (match.group(1), match.group(2))
        for line in context_block.splitlines()
        if (match := _PASSAGE.match(line))
    ]
    question = question_block.removesuffix("\nAnswer:").strip()
    return passages, question
