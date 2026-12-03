from dataclasses import replace

import pytest

from rageval.application.evaluation import EvaluationService
from rageval.domain.models import (
    AnswerMetrics,
    EvaluationReport,
    RetrievalMetrics,
)


def _report():
    return EvaluationReport(
        RetrievalMetrics(0.9, 0.9, 0.9, 1.0, 10),
        AnswerMetrics(0.95, 0.9, 0.05, 10),
    )


def test_identical_reports_pass_the_gate():
    assert EvaluationService().detect_regressions(_report(), _report()).passed


def test_detects_retrieval_metric_drop():
    baseline = _report()
    candidate = EvaluationReport(
        replace(baseline.retrieval, recall_at_k=0.8), baseline.answers
    )
    result = EvaluationService().detect_regressions(baseline, candidate)
    assert [regression.metric for regression in result.regressions] == ["recall_at_k"]
    assert not result.passed
    assert result.regressions[0].delta == pytest.approx(-0.1)


def test_detects_hallucination_increase_and_groundedness_drop():
    baseline = _report()
    candidate = EvaluationReport(
        baseline.retrieval,
        replace(baseline.answers, groundedness=0.8, hallucination_rate=0.2),
    )
    result = EvaluationService().detect_regressions(baseline, candidate)
    assert {regression.metric for regression in result.regressions} == {
        "groundedness",
        "hallucination_rate",
    }


def test_tolerance_suppresses_small_changes():
    baseline = _report()
    candidate = EvaluationReport(
        replace(baseline.retrieval, precision_at_k=0.89), baseline.answers
    )
    assert EvaluationService().detect_regressions(
        baseline, candidate, tolerance=0.02
    ).passed


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        EvaluationService().detect_regressions(_report(), _report(), tolerance=-0.01)
