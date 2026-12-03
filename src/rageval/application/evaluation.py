from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict

from rageval.domain.models import (
    Answer,
    AnswerCase,
    AnswerMetrics,
    EvaluationReport,
    EvalCase,
    Regression,
    RegressionReport,
    RetrievalHit,
    RetrievalMetrics,
)

Retriever = Callable[[str, int], Sequence[RetrievalHit]]
Generator = Callable[[str, Sequence[RetrievalHit]], Answer]

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_CITATION = re.compile(r"\[(\d+)\]")
_ABSTENTION = "i don't know"
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of",
        "and", "or", "in", "on", "for", "with", "this", "that", "it",
        "as", "at", "by", "how", "what", "which",
    }
)
_SUPPORT_THRESHOLD = 0.6
_LOWER_IS_BETTER = frozenset({"hallucination_rate"})


class EvaluationService:
    def evaluate_retrieval(
        self, cases: Sequence[EvalCase], retriever: Retriever
    ) -> RetrievalMetrics:
        if not cases:
            raise ValueError("at least one evaluation case is required")
        precisions: list[float] = []
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        successful = 0

        for case in cases:
            retrieved = [hit.chunk.id for hit in retriever(case.question, case.top_k)]
            relevant = [chunk_id in case.expected_chunk_ids for chunk_id in retrieved]
            matched = sum(relevant)
            precisions.append(matched / max(len(retrieved), 1))
            recalls.append(matched / len(case.expected_chunk_ids))
            first = next(
                (rank for rank, flag in enumerate(relevant, start=1) if flag), None
            )
            reciprocal_ranks.append(1.0 / first if first else 0.0)
            successful += int(matched > 0)

        count = len(cases)
        return RetrievalMetrics(
            precision_at_k=_mean(precisions),
            recall_at_k=_mean(recalls),
            mean_reciprocal_rank=_mean(reciprocal_ranks),
            hit_rate=successful / count,
            cases=count,
        )

    def evaluate_answers(self, cases: Sequence[AnswerCase]) -> AnswerMetrics:
        if not cases:
            raise ValueError("at least one answer case is required")
        groundedness_scores: list[float] = []
        citation_scores: list[float] = []

        for case in cases:
            context_tokens: set[str] = set()
            for chunk in case.context:
                context_tokens.update(_TOKEN.findall(chunk.text.lower()))
            answer = case.answer.strip()

            if answer.lower().startswith(_ABSTENTION):
                groundedness_scores.append(1.0)
                citation_scores.append(1.0)
                continue

            sentences = [part.strip() for part in _SENTENCE.split(answer) if part.strip()]
            if not sentences:
                groundedness_scores.append(0.0)
                citation_scores.append(0.0)
                continue

            supported = 0
            for sentence in sentences:
                content = set(_TOKEN.findall(sentence.lower())) - _STOPWORDS
                if not content or len(content & context_tokens) / len(content) >= _SUPPORT_THRESHOLD:
                    supported += 1
            groundedness_scores.append(supported / len(sentences))

            citations = [int(value) for value in _CITATION.findall(answer)]
            citation_scores.append(
                sum(1 <= value <= len(case.context) for value in citations) / len(citations)
                if citations
                else 0.0
            )

        groundedness = _mean(groundedness_scores)
        count = len(cases)
        return AnswerMetrics(
            groundedness=groundedness,
            citation_coverage=_mean(citation_scores),
            hallucination_rate=1.0 - groundedness,
            cases=count,
        )

    def evaluate(
        self,
        cases: Sequence[EvalCase],
        retriever: Retriever,
        generator: Generator,
    ) -> EvaluationReport:
        retrieval = self.evaluate_retrieval(cases, retriever)
        answer_cases = []
        for case in cases:
            hits = retriever(case.question, case.top_k)
            answer = generator(case.question, hits)
            answer_cases.append(AnswerCase(answer.text, answer.context))
        return EvaluationReport(retrieval, self.evaluate_answers(answer_cases))

    def detect_regressions(
        self,
        baseline: EvaluationReport,
        candidate: EvaluationReport,
        tolerance: float = 0.02,
    ) -> RegressionReport:
        if tolerance < 0:
            raise ValueError("tolerance must not be negative")
        base = _flatten(baseline)
        current = _flatten(candidate)
        regressions = []
        for metric in sorted(base):
            delta = current[metric] - base[metric]
            worsening = delta if metric in _LOWER_IS_BETTER else -delta
            if worsening > tolerance:
                regressions.append(
                    Regression(metric, base[metric], current[metric], delta)
                )
        return RegressionReport(tuple(regressions))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _flatten(report: EvaluationReport) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for section in asdict(report).values():
        flattened.update(
            {name: value for name, value in section.items() if name != "cases"}
        )
    return flattened
