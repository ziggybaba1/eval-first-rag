import pytest

from rageval.application.generation import GenerationService
from rageval.domain.models import Chunk, RetrievalHit
from rageval.domain.ports import LanguageModel, PromptBuilder


class StubPromptBuilder(PromptBuilder):
    def __init__(self):
        self.question = None
        self.context = None

    def build(self, question, context):
        self.question = question
        self.context = tuple(context)
        return "built prompt"


class StubLanguageModel(LanguageModel):
    def __init__(self, text):
        self.text = text
        self.prompt = None

    def complete(self, prompt):
        self.prompt = prompt
        return self.text


@pytest.fixture
def hits():
    return [
        RetrievalHit(Chunk("c1", "d1", "one"), 0.9),
        RetrievalHit(Chunk("c2", "d1", "two"), 0.8),
        RetrievalHit(Chunk("c3", "d2", "three"), 0.7),
    ]


def test_builds_prompt_and_returns_answer_with_unique_sources(hits):
    builder = StubPromptBuilder()
    llm = StubLanguageModel("answer text")
    answer = GenerationService(builder, llm).answer("Q?", hits)
    assert answer.text == "answer text"
    assert answer.sources == ("d1", "d2")
    assert builder.question == "Q?"
    assert [chunk.id for chunk in builder.context] == ["c1", "c2", "c3"]
    assert llm.prompt == "built prompt"
    assert [chunk.id for chunk in answer.context] == ["c1", "c2", "c3"]


def test_empty_question_is_rejected(hits):
    with pytest.raises(ValueError):
        GenerationService(StubPromptBuilder(), StubLanguageModel("x")).answer(
            "  ", hits
        )
