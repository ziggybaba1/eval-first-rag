# eval-first-rag

A small, production-style retrieval-augmented generation (RAG) pipeline where **evaluation is a first-class feature**. It answers questions from a document corpus, scores retrieval and answer quality, and blocks a release when quality regresses.

Compact enough to read end to end, structured like a system you would actually ship.

## Why this project

Most RAG demos stop at "it returns an answer". This one treats the answer as a claim that must be measured:

- **Retrieval quality** — precision@k, recall@k, MRR, hit rate against labelled cases.
- **Answer quality** — groundedness, citation coverage, hallucination rate.
- **Release safety** — a baseline in `baselines/latest.json` plus `detect_regressions()` gates CI when a model, index or data change makes any metric worse.

Everything runs locally and deterministically by default (feature-hashed embeddings and an extractive, citation-producing LLM), so results are reproducible without API keys. A real `sentence-transformers` embedding model and a FAISS index sit behind the same ports and are used for the measured results below.

## What's inside

| Capability | Where it lives |
| --- | --- |
| RAG, vector search, knowledge retrieval | `application/ingestion.py`, `application/retrieval.py`, `infrastructure/vectorstore.py` |
| Real neural embeddings and vector index | `infrastructure/sentence_embeddings.py`, `infrastructure/faiss_store.py` |
| LLM prompting strategy | `application/prompting.py` (`GroundedPromptBuilder`) |
| Open- and closed-source models | `infrastructure/llm.py` (`ExtractiveLanguageModel`, `OpenAILanguageModel`) |
| Evaluation for grounding, hallucination, retrieval quality | `application/evaluation.py` |
| Detection of silent quality regressions | `detect_regressions()` + `examples/quality_gate.py` in CI |
| Data quality and validation | ingestion rejects blank/duplicate documents; dimension checks in the store |
| CI/CD, containers, reproducible environments | `.github/workflows/ci.yml`, `Dockerfile`, committed metric baseline |
| Latency and cost measurement | `benchmarks/benchmark.py`, `benchmarks/results.json` |
| Engineering standards and test coverage | 57 tests across unit, adapter and end-to-end layers |

## Measured results

Run with `pip install -e ".[benchmark]"` then `python -m benchmarks.benchmark`. Raw output is committed in `benchmarks/results.json`.

**Performance** — 1,000 documents, 200 queries, `top_k=3`, single-query sequential path (embed + search):

| Metric | Result |
| --- | ---: |
| Index build (embedding + FAISS insert) | 15.1 s |
| Query latency, mean | 13.7 ms |
| Query latency, p50 | 13.2 ms |
| Query latency, p95 | 16.8 ms |
| Throughput | 73.2 queries/s |
| Estimated compute cost | $0.158 per 1M queries |

**Scope and limits**

- **Corpus** — the 1,000 documents are synthetically generated from deterministic templates (adjective + noun + tool + purpose), not real user or enterprise data. Document length and vocabulary differ from a production corpus, so these latencies should not be extrapolated to real content.
- **Index size** — a flat FAISS index over 1,000 exact vectors is cheap to search; query time here is dominated by embedding the query, not by retrieval. This is not a scaling result at 10k or 100k documents.
- **Load** — the measurement is a single-query sequential path. There is no concurrency or load test; 73.2 queries/s is a serial baseline, not a capacity estimate under real user load.
- **Correctness** — the 4-case labelled sample in `examples/demo.py` is a smoke test that the pipeline is wired correctly, not a quality benchmark. It is deliberately excluded from these results; the 57-test suite covers behaviour.

Measured 2026-12-03 on macOS 15.8.1, Intel Core i5-1038NG7 @ 2.00 GHz, Python 3.11.9. Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Index: `faiss.IndexIDMap2(faiss.IndexFlatIP)`. Query latency covers embedding one query and searching the 1,000-document index; index build time includes embedding all documents. Figures are from a warm run — a cold first run was roughly twice as slow, so re-run on the target hardware before relying on them.

Cost is an **infrastructure estimate, not billed API spend** — no API keys were used. It divides the published AWS EC2 `t3.medium` on-demand rate of $0.0416/hour ([source](https://instances.vantage.sh/aws/ec2/t3.medium)) by the measured throughput. Extrapolating laptop throughput to a cloud instance is an assumption; re-run the benchmark on the target instance to get a deployment-specific figure.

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

pytest                          # 57 tests
python -m examples.demo         # end-to-end walkthrough
python -m examples.quality_gate # CI-style quality gate

pip install -e ".[benchmark]"   # real model + vector index
python -m benchmarks.benchmark  # regenerates benchmarks/results.json

docker build -t rageval .
docker run --rm rageval
```

Example output:

```
Ingested 4 documents into 4 chunks

Q: What is retrieval-augmented generation?
A: [1] Retrieval-augmented generation grounds a language model in external documents.
   sources: rag

Release gate (same build): True
Release gate (degraded build): False
  groundedness: 1.00 -> 0.60
  hallucination_rate: 0.00 -> 0.40
```

## Using production components

The local model exists so the project is runnable and testable without keys. Real embeddings and a real vector index are already implemented as adapters; they compose the same way as a hosted LLM:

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

The benchmark instead builds the graph directly with `SentenceTransformerEmbedder` and `FaissVectorStore`. Evaluation, retrieval and ingestion are unchanged — which is the point of the design.

## Project layout

```
src/rageval/
├── domain/          models.py, ports.py
├── application/     ingestion.py, retrieval.py, prompting.py,
│                    generation.py, evaluation.py
├── infrastructure/  chunking.py, embeddings.py, vectorstore.py,
│                    sentence_embeddings.py, faiss_store.py,
│                    llm.py, logging.py
└── bootstrap.py     composition root
tests/               57 unit, adapter and integration tests
examples/            demo.py, sample_data.py, quality_gate.py
benchmarks/          benchmark.py, results.json
baselines/latest.json  committed evaluation baseline
```

## Tests

`pytest` covers chunking strategies, embedding determinism and normalisation, both vector stores (ranking, id replacement, validation), ingestion data quality, prompt construction, both LLM adapters (including a fake OpenAI client), the sentence-transformer adapter via an injected fake model, every metric, regression detection, and a full ingest-retrieve-generate-evaluate flow with a release-gate check.
