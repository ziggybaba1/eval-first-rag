from rageval.application.prompting import INSTRUCTIONS, GroundedPromptBuilder
from rageval.domain.models import Chunk


def test_prompt_contains_numbered_context_and_question():
    context = (
        Chunk("c1", "d1", "first passage"),
        Chunk("c2", "d2", "second passage"),
    )
    prompt = GroundedPromptBuilder().build("Why?", context)
    assert INSTRUCTIONS in prompt
    assert "[1] first passage" in prompt
    assert "[2] second passage" in prompt
    assert prompt.endswith("Question: Why?\nAnswer:")
