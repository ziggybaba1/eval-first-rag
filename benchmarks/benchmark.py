from __future__ import annotations

import json
import math
import os
import platform
import random
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import faiss
import numpy as np

from rageval.application.evaluation import EvaluationService
from rageval.application.ingestion import IngestionService
from rageval.application.retrieval import RetrievalService
from rageval.domain.models import (
    AnswerMetrics,
    EvaluationReport,
    EvalCase,
    RetrievalMetrics,
)
from rageval.domain.ports import Embedder
from rageval.infrastructure.chunking import WordWindowChunker
from rageval.infrastructure.embeddings import HashingEmbedder
from rageval.infrastructure.faiss_store import FaissVectorStore
from rageval.infrastructure.sentence_embeddings import (
    DEFAULT_MODEL,
    SentenceTransformerEmbedder,
)
from benchmarks.corpus import ADJECTIVES, NOUNS, build_corpus, build_labelled_cases

RESULTS_PATH = Path(__file__).with_name("results.json")
CORPUS_SIZE = 1_000
QUERY_COUNT = 200
PERFORMANCE_TOP_K = 3
LABELLED_TOP_K = 5
SCALING_SIZES = (10_000, 100_000)
SCALING_QUERIES = 200
SCALING_K = 10
INSTANCE_HOURLY_USD = 0.0416
PRICE_SOURCE = "https://instances.vantage.sh/aws/ec2/t3.medium"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def cost_per_million(queries_per_second: float) -> float:
    return (INSTANCE_HOURLY_USD / 3600) / queries_per_second * 1_000_000


def environment() -> dict[str, str]:
    try:
        import subprocess

        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.processor() or "unknown"
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "faiss_cpu": version("faiss-cpu"),
        "sentence_transformers": version("sentence-transformers"),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def latency_stats(latencies: list[float]) -> dict[str, float]:
    mean_ms = statistics.fmean(latencies)
    queries_per_second = 1000 / mean_ms
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "queries_per_second": round(queries_per_second, 1),
        "cost_usd_per_million_queries": round(cost_per_million(queries_per_second), 3),
    }


def indexed_corpus(
    embedder: Embedder, chunker: WordWindowChunker, documents: list
) -> tuple[FaissVectorStore, float]:
    store = FaissVectorStore(embedder.dimension)
    ingestion = IngestionService(chunker, embedder, store)
    started = time.perf_counter()
    ingestion.ingest(documents)
    build_ms = (time.perf_counter() - started) * 1000
    return store, build_ms


def measure_latency(
    embedder: Embedder, store: FaissVectorStore, questions: list[str], top_k: int
) -> dict[str, float]:
    retriever = RetrievalService(embedder, store)
    latencies = []
    for question in questions:
        started = time.perf_counter()
        retriever.retrieve(question, top_k)
        latencies.append((time.perf_counter() - started) * 1000)
    return latency_stats(latencies)


def evaluate_stack(
    name: str,
    embedder: Embedder,
    chunker: WordWindowChunker,
    documents: list,
    cases: list[EvalCase],
) -> tuple[dict, RetrievalMetrics]:
    store, build_ms = indexed_corpus(embedder, chunker, documents)
    retrieval = RetrievalService(embedder, store)
    metrics = EvaluationService().evaluate_retrieval(cases, retrieval.retrieve)
    perf = measure_latency(embedder, store, [case.question for case in cases], LABELLED_TOP_K)
    result = {
        "embedding": name,
        "embedding_dimension": embedder.dimension,
        "index_build_ms": round(build_ms, 1),
        **perf,
        **{key: round(value, 3) for key, value in asdict(metrics).items()},
    }
    return result, metrics


def report(metrics: RetrievalMetrics, cases: int) -> EvaluationReport:
    return EvaluationReport(metrics, AnswerMetrics(0.0, 0.0, 0.0, cases))


def scaling_vectors(count: int, dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def scaling_run(count: int, dimension: int) -> dict:
    vectors = scaling_vectors(count, dimension, 41)
    queries = scaling_vectors(SCALING_QUERIES, dimension, 42)

    flat = faiss.IndexFlatIP(dimension)
    flat.add(vectors)
    _, exact = flat.search(queries, SCALING_K)

    nlist = 64 if count <= 10_000 else 256
    nprobe = nlist // 2
    quantizer = faiss.IndexFlatIP(dimension)
    ivf = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(vectors)
    ivf.add(vectors)
    ivf.nprobe = nprobe
    _, approximate = ivf.search(queries, SCALING_K)

    recall = statistics.fmean(
        len(set(exact[row]) & set(approximate[row])) / SCALING_K
        for row in range(SCALING_QUERIES)
    )

    def search_latency(index: faiss.Index) -> dict[str, float]:
        latencies = []
        for row in range(SCALING_QUERIES):
            started = time.perf_counter()
            index.search(queries[row : row + 1], SCALING_K)
            latencies.append((time.perf_counter() - started) * 1000)
        return {"p50_ms": round(statistics.median(latencies), 2),
                "p95_ms": round(percentile(latencies, 0.95), 2)}

    return {
        "vectors": count,
        "dimension": dimension,
        "flat": search_latency(flat),
        "ivf": {**search_latency(ivf), "nlist": nlist, "nprobe": nprobe,
                "recall_at_10_vs_flat": round(recall, 3)},
    }


def main() -> None:
    chunker = WordWindowChunker(size=64, overlap=0)
    documents = build_corpus(CORPUS_SIZE)

    minilm = SentenceTransformerEmbedder(batch_size=64)
    minilm.embed(["warm up"] * 8)

    corpus_store, index_ms = indexed_corpus(minilm, chunker, documents)
    rng = random.Random(11)
    performance_questions = [
        f"How does the {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} work?"
        for _ in range(QUERY_COUNT)
    ]
    performance = {
        "index_build_ms": round(index_ms, 1),
        **measure_latency(minilm, corpus_store, performance_questions, PERFORMANCE_TOP_K),
    }

    cases = build_labelled_cases(documents, chunker, LABELLED_TOP_K)
    hashed = HashingEmbedder(dimension=256)
    hashed_result, hashed_metrics = evaluate_stack(
        "hashing-baseline", hashed, chunker, documents, cases
    )
    minilm_result, minilm_metrics = evaluate_stack(
        DEFAULT_MODEL, minilm, chunker, documents, cases
    )

    gate = EvaluationService().detect_regressions(
        report(minilm_metrics, len(cases)),
        report(hashed_metrics, len(cases)),
        tolerance=0.01,
    )

    results = {
        "environment": environment(),
        "stack": {
            "vector_index": "faiss.IndexIDMap2(faiss.IndexFlatIP)",
            "corpus_documents": CORPUS_SIZE,
            "corpus_source": "synthetic templated documents",
            "labelled_cases": len(cases),
            "labelled_top_k": LABELLED_TOP_K,
            "performance_query_samples": QUERY_COUNT,
            "performance_top_k": PERFORMANCE_TOP_K,
        },
        "performance": performance,
        "comparison": {"hashed_baseline": hashed_result, "minilm": minilm_result},
        "regression_gate": {
            "baseline": DEFAULT_MODEL,
            "candidate": "hashing-baseline (deliberate degradation)",
            "tolerance": 0.01,
            "passed": gate.passed,
            "regressions": [asdict(item) for item in gate.regressions],
        },
        "scaling": {
            "vector_search_only": True,
            "source": "synthetic unit vectors; embedding time excluded",
            "runs": [scaling_run(count, 384) for count in SCALING_SIZES],
        },
        "cost_basis": {
            "instance_hourly_usd": INSTANCE_HOURLY_USD,
            "source": PRICE_SOURCE,
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
