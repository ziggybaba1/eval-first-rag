from types import SimpleNamespace

import pytest

from rageval.application.prompting import GroundedPromptBuilder
from rageval.domain.models import Chunk
from rageval.infrastructure.llm import ExtractiveLanguageModel, OpenAILanguageModel


@pytest.fixture
def grounded_prompt():
    context = (
        Chunk(
            "c1",
            "d1",
            "Cosine similarity is common for dense retrieval. Other text here.",
        ),
    )
    return GroundedPromptBuilder().build(
        "What similarity is common for dense retrieval?", context
    )


def test_extractive_model_returns_relevant_sentence_with_citation(grounded_prompt):
    assert ExtractiveLanguageModel().complete(grounded_prompt) == (
        "[1] Cosine similarity is common for dense retrieval."
    )


def test_extractive_model_abstains_without_context_overlap():
    prompt = GroundedPromptBuilder().build(
        "Completely unrelated zebra question",
        (Chunk("c1", "d1", "Nothing relevant here."),),
    )
    assert ExtractiveLanguageModel().complete(prompt) == "I don't know."


def test_extractive_model_respects_max_sentences():
    prompt = GroundedPromptBuilder().build(
        "alpha beta gamma",
        (Chunk("c1", "d1", "alpha one. beta two. gamma three."),),
    )
    answer = ExtractiveLanguageModel(max_sentences=2).complete(prompt)
    assert answer.count("[1]") == 2


def test_openai_adapter_uses_injected_client():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  generated  "))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )
    model = OpenAILanguageModel(model="test-model", client=client)
    assert model.complete("prompt") == "generated"


def test_invalid_max_sentences():
    with pytest.raises(ValueError):
        ExtractiveLanguageModel(0)
