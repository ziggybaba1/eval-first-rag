import pytest

from rageval.application.evaluation import EvaluationService
from rageval.domain.models import Answer, AnswerCase, Chunk, EvalCase, RetrievalHit

_CONTEXT = (Chunk("c1", "d1", "Cosine similarity is common for dense retrieval."),)


def _hit(chunk_id):
    return RetrievalHit(Chunk(chunk_id, chunk_id.split("::")[0], chunk_id), 1.0)


def test_perfect_retrieval_scores_full_marks():
    cases = [
        EvalCase("q1", frozenset({"a::0"}), top_k=1),
        EvalCase("q2", frozenset({"b::0"}), top_k=1),
    ]

    def retrieve(question, top_k):
        return [_hit("a::0")] if question == "q1" else [_hit("b::0")]

    metrics = EvaluationService().evaluate_retrieval(cases, retrieve)
    assert (
        metrics.precision_at_k,
        metrics.recall_at_k,
        metrics.mean_reciprocal_rank,
        metrics.hit_rate,
        metrics.cases,
    ) == (1.0, 1.0, 1.0, 1.0, 2)


def test_partial_retrieval_scores_expected_metrics():
    case = EvalCase("q", frozenset({"a::0", "b::0"}), top_k=2)
    metrics = EvaluationService().evaluate_retrieval(
        [case], lambda question, top_k: [_hit("x::0"), _hit("a::0")]
    )
    assert metrics.precision_at_k == 0.5
    assert metrics.recall_at_k == 0.5
    assert metrics.mean_reciprocal_rank == 0.5
    assert metrics.hit_rate == 1.0


def test_no_relevant_results_scores_zero():
    case = EvalCase("q", frozenset({"a::0"}), top_k=2)
    metrics = EvaluationService().evaluate_retrieval(
        [case], lambda question, top_k: [_hit("x::0"), _hit("y::0")]
    )
    assert metrics.mean_reciprocal_rank == 0.0
    assert metrics.hit_rate == 0.0


def test_empty_cases_are_rejected():
    service = EvaluationService()
    with pytest.raises(ValueError):
        service.evaluate_retrieval([], lambda question, top_k: [])
    with pytest.raises(ValueError):
        service.evaluate_answers([])


def test_grounded_answer_scores_full_marks():
    case = AnswerCase(
        "[1] Cosine similarity is common for dense retrieval.", _CONTEXT
    )
    metrics = EvaluationService().evaluate_answers([case])
    assert metrics.groundedness == 1.0
    assert metrics.citation_coverage == 1.0
    assert metrics.hallucination_rate == 0.0


def test_fabricated_sentence_and_invalid_citation_are_penalized():
    case = AnswerCase(
        "[1] Cosine similarity is common for dense retrieval. "
        "[2] The moon is made of cheese.",
        _CONTEXT,
    )
    metrics = EvaluationService().evaluate_answers([case])
    assert metrics.groundedness == 0.5
    assert metrics.citation_coverage == 0.5
    assert metrics.hallucination_rate == 0.5


def test_abstention_is_not_penalized():
    metrics = EvaluationService().evaluate_answers([AnswerCase("I don't know.", ())])
    assert metrics.groundedness == 1.0
    assert metrics.citation_coverage == 1.0


def test_uncited_answer_has_zero_citation_coverage():
    case = AnswerCase("Cosine similarity is common for dense retrieval.", _CONTEXT)
    metrics = EvaluationService().evaluate_answers([case])
    assert metrics.groundedness == 1.0
    assert metrics.citation_coverage == 0.0


def test_evaluate_combines_retrieval_and_answer_metrics():
    case = EvalCase("q", frozenset({"c1"}), top_k=1)

    def retrieve(question, top_k):
        return [_hit("c1")]

    def generate(question, hits):
        return Answer("text", ("d1",), tuple(hit.chunk for hit in hits))

    report = EvaluationService().evaluate([case], retrieve, generate)
    assert report.retrieval.hit_rate == 1.0
    assert report.answers.groundedness == 0.0
    assert report.answers.cases == 1
