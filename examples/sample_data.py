from rageval.domain.models import Document, EvalCase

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
