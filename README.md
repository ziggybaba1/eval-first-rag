# eval-first-rag

A small, production-style retrieval-augmented generation (RAG) pipeline where **evaluation is a first-class feature**. It answers questions from a document corpus, scores retrieval and answer quality, and blocks a release when quality regresses.

Built as a portfolio piece for a Senior/Lead AI & ML Engineer role: simple enough to read in one sitting, structured like a system you would actually ship.

## Why this project

Most RAG demos stop at "it returns an answer". This one treats the answer as a claim that must be measured:

- **Retrieval quality** — precision@k, recall@k, MRR, hit rate against labelled cases.
- **Answer quality** — groundedness, citation coverage, hallucination rate.
- **Release safety** — a baseline in `baselines/latest.json` plus `detect_regressions()` gates CI when a model, index or data change makes any metric worse.

Everything runs locally and deterministically by default (feature-hashed embeddings and an extractive, citation-producing LLM), so results are reproducible without API keys. The same ports let you drop in OpenAI or another provider without touching application logic.

## What it demonstrates

| Role requirement | Where it lives |
| --- | --- |
| RAG, vector search, knowledge retrieval | `application/ingestion.py`, `application/retrieval.py`, `infrastructure/vectorstore.py` |
| LLM prompting strategy | `application/prompting.py` (`GroundedPromptBuilder`) |
| Open- and closed-source models | `infrastructure/llm.py` (`ExtractiveLanguageModel`, `OpenAILanguageModel`) |
| Evaluation for grounding, hallucination, retrieval quality | `application/evaluation.py` |
| Detection of silent quality regressions | `detect_regressions()` + `examples/quality_gate.py` in CI |
| Data quality and validation | ingestion rejects blank/duplicate documents; dimension checks in the store |
| CI/CD, containers, reproducible environments | `.github/workflows/ci.yml`, `Dockerfile`, committed metric baseline |
| Engineering standards and test coverage | 50 tests across unit, adapter and end-to-end layers |

## Architecture

```
Documents ──► Chunker ──► Embedder ──► VectorStore
                                            │
Query ──► Embedder ──► VectorStore ──► Chunks ──► PromptBuilder ──► LLM ──► Answer
                                                                             │
                              EvaluationService ◄── labelled cases ──────────┘
                                     │
                                     ▼
                          metrics ──► regression gate ──► CI pass/fail
```

- `domain/` — immutable models and abstract ports (no framework or I/O dependencies).
- `application/` — use-case services: ingestion, retrieval, generation, prompting, evaluation.
- `infrastructure/` — adapters: chunking, embeddings, vector store, LLMs, logging.
- `bootstrap.py` — the single composition root that wires adapters into services.

## SOLID in practice

- **Single Responsibility** — one service per use case; evaluation does not retrieve, retrieval does not generate.
- **Open/Closed** — add a new embedder, store or LLM by implementing a port; no service changes.
- **Liskov Substitution** — every adapter honours its port contract, which is why stubs work in unit tests.
- **Interface Segregation** — five small interfaces instead of one "AI client".
- **Dependency Inversion** — application code imports domain ports; infrastructure implements them; `bootstrap.py` injects the concrete objects.

## Quick start

```bash
pip install -e ".[dev]"

pytest                          # 50 tests
python -m examples.demo         # end-to-end walkthrough
python -m examples.quality_gate # CI-style quality gate

docker build -t rageval .
docker run --rm rageval
```

Example output:

```
Ingested 4 documents into 4 chunks

Q: What is retrieval-augmented generation?
A: [1] Retrieval-augmented generation grounds a language model in external documents.
   sources: rag

Retrieval metrics: RetrievalMetrics(precision_at_k=1.0, recall_at_k=1.0,
                   mean_reciprocal_rank=1.0, hit_rate=1.0, cases=4)
Answer metrics: AnswerMetrics(groundedness=1.0, citation_coverage=1.0,
                hallucination_rate=0.0, cases=4)

Release gate (same build): True
Release gate (degraded build): False
  groundedness: 1.00 -> 0.60
  hallucination_rate: 0.00 -> 0.40
```

## Using a real LLM

The local model exists so the project is runnable and testable without keys. To use a hosted model, swap one adapter in the composition root:

```python
from dataclasses import replace

from rageval import build_pipeline
from rageval.application.generation import GenerationService
from rageval.application.prompting import GroundedPromptBuilder
from rageval.infrastructure.llm import OpenAILanguageModel

pipeline = build_pipeline()
pipeline = replace(
    pipeline,
    generation=GenerationService(
        GroundedPromptBuilder(), OpenAILanguageModel("gpt-4o-mini")
    ),
)
```

Evaluation, retrieval and ingestion are unchanged — which is the point of the design.

## Project layout

```
src/rageval/
├── domain/          models.py, ports.py
├── application/     ingestion.py, retrieval.py, prompting.py,
│                    generation.py, evaluation.py
├── infrastructure/  chunking.py, embeddings.py, vectorstore.py,
│                    llm.py, logging.py
└── bootstrap.py     composition root
tests/               50 unit, adapter and integration tests
examples/            demo.py, sample_data.py, quality_gate.py
baselines/latest.json  committed evaluation baseline
```

## Tests

`pytest` covers chunking strategies, embedding determinism and normalisation, vector-store ranking and validation, ingestion data quality, prompt construction, both LLM adapters (including a fake OpenAI client), every metric, regression detection, and a full ingest-retrieve-generate-evaluate flow with a release-gate check.
