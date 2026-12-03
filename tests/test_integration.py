from dataclasses import replace

from rageval.domain.models import Document, EvalCase, EvaluationReport


DOCUMENTS = [
    Document(
        "rag",
        "Retrieval-augmented generation grounds a language model in external "
        "documents. The retriever selects passages and the generator writes an "
        "answer from those passages.",
        {"topic": "rag"},
    ),
    Document(
        "retrieval",
        "Embeddings map text to vectors so semantically similar passages are "
        "close in vector space. Cosine similarity is a common ranking function "
        "for dense retrieval.",
        {"topic": "retrieval"},
    ),
    Document(
        "evaluation",
        "Retrieval quality is measured with precision at k, recall at k and "
        "mean reciprocal rank. Answer quality is measured with groundedness "
        "and hallucination rate.",
        {"topic": "evaluation"},
    ),
    Document(
        "ops",
        "Production LLM systems need logging, latency monitoring and regression "
        "gates in CI. Silent quality regressions are detected by comparing "
        "evaluation metrics across releases.",
        {"topic": "ops"},
    ),
]

CASES = [
    EvalCase("What is retrieval-augmented generation?", frozenset({"rag::0"}), 1),
    EvalCase(
        "What similarity is common for dense retrieval?",
        frozenset({"retrieval::0"}),
        1,
    ),
    EvalCase("How is answer quality measured?", frozenset({"evaluation::0"}), 1),
    EvalCase(
        "How are silent quality regressions detected?", frozenset({"ops::0"}), 1
    ),
]


def test_end_to_end_pipeline_and_release_gate(pipeline):
    ingestion = pipeline.ingestion.ingest(DOCUMENTS)
    assert (ingestion.documents, ingestion.chunks, ingestion.rejected) == (4, 4, 0)

    report = pipeline.evaluation.evaluate(
        CASES, pipeline.retrieval.retrieve, pipeline.generation.answer
    )
    assert report.retrieval.precision_at_k == 1.0
    assert report.retrieval.recall_at_k == 1.0
    assert report.retrieval.mean_reciprocal_rank == 1.0
    assert report.retrieval.hit_rate == 1.0
    assert report.answers.groundedness == 1.0
    assert report.answers.citation_coverage == 1.0
    assert report.answers.hallucination_rate == 0.0

    gate = pipeline.evaluation.detect_regressions
    assert gate(report, report).passed

    degraded = EvaluationReport(
        report.retrieval,
        replace(report.answers, groundedness=0.5, hallucination_rate=0.5),
    )
    result = gate(report, degraded)
    assert not result.passed
    assert {regression.metric for regression in result.regressions} == {
        "groundedness",
        "hallucination_rate",
    }
