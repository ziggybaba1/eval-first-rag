from dataclasses import replace

from rageval.bootstrap import build_pipeline
from rageval.domain.models import EvaluationReport
from rageval.infrastructure.logging import configure_logging
from examples.sample_data import CASES, DOCUMENTS


def main() -> None:
    configure_logging()
    pipeline = build_pipeline()

    ingestion = pipeline.ingestion.ingest(DOCUMENTS)
    print(f"Ingested {ingestion.documents} documents into {ingestion.chunks} chunks")

    for case in CASES:
        hits = pipeline.retrieval.retrieve(case.question, case.top_k)
        answer = pipeline.generation.answer(case.question, hits)
        print(f"\nQ: {case.question}")
        print(f"A: {answer.text}")
        print(f"   sources: {', '.join(answer.sources)}")

    report = pipeline.evaluation.evaluate(
        CASES, pipeline.retrieval.retrieve, pipeline.generation.answer
    )
    print("\nRetrieval metrics:", report.retrieval)
    print("Answer metrics:", report.answers)

    gate = pipeline.evaluation.detect_regressions
    print("\nRelease gate (same build):", gate(report, report).passed)

    degraded = EvaluationReport(
        report.retrieval,
        replace(report.answers, groundedness=0.6, hallucination_rate=0.4),
    )
    result = gate(report, degraded)
    print("Release gate (degraded build):", result.passed)
    for regression in result.regressions:
        print(
            f"  {regression.metric}: "
            f"{regression.baseline:.2f} -> {regression.candidate:.2f}"
        )


if __name__ == "__main__":
    main()
