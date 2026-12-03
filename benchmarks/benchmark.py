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

from rageval.application.evaluation import EvaluationService
from rageval.application.generation import GenerationService
from rageval.application.ingestion import IngestionService
from rageval.application.prompting import GroundedPromptBuilder
from rageval.application.retrieval import RetrievalService
from rageval.domain.models import Document
from rageval.infrastructure.chunking import WordWindowChunker
from rageval.infrastructure.faiss_store import FaissVectorStore
from rageval.infrastructure.llm import ExtractiveLanguageModel
from rageval.infrastructure.sentence_embeddings import (
    DEFAULT_MODEL,
    SentenceTransformerEmbedder,
)
from examples.sample_data import CASES, DOCUMENTS

RESULTS_PATH = Path(__file__).with_name("results.json")
CORPUS_SIZE = 1_000
QUERY_COUNT = 200
TOP_K = 3
INSTANCE_HOURLY_USD = 0.0416
PRICE_SOURCE = "https://instances.vantage.sh/aws/ec2/t3.medium"

ADJECTIVES = [
    "calibrated", "portable", "automated", "modular", "industrial",
    "compact", "rugged", "precision", "digital", "thermal",
    "optical", "magnetic", "acoustic", "wireless", "adaptive",
    "integrated", "mobile", "remote", "static", "dynamic",
    "hybrid", "field", "laboratory", "clinical", "marine",
    "airborne", "solar", "battery", "manual", "robotic",
    "highspeed", "lowcost", "elastic", "inert", "sealed",
    "shielded", "duplex", "analog", "ceramic", "polymer",
]
NOUNS = [
    "spectrometer", "microscope", "thermometer", "oscilloscope", "manometer",
    "gyroscope", "barometer", "rangefinder", "sensor", "encoder",
    "actuator", "transducer", "analyzer", "monitor", "controller",
    "recorder", "detector", "emitter", "receiver", "amplifier",
    "scanner", "projector", "radiometer", "chronometer", "datalogger",
    "calibrator", "inverter", "regulator", "filter", "coupler",
    "resonator", "interferometer", "polarimeter", "photometer", "tachometer",
    "flowmeter", "hygrometer", "anemometer", "seismometer", "magnetometer",
]
TOOLS = [
    "laser alignment", "reference cell", "calibration rig", "signal generator",
    "test fixture", "reference standard", "diagnostic probe", "bench supply",
]
PURPOSES = [
    "measure ambient conditions", "verify instrument accuracy",
    "record field observations", "monitor equipment health",
    "support routine inspection", "validate sample readings",
    "track environmental changes", "calibrate the sensing element",
]


def build_corpus(size: int) -> list[Document]:
    documents = []
    for index in range(size):
        adjective = ADJECTIVES[index % len(ADJECTIVES)]
        noun = NOUNS[(index // len(ADJECTIVES)) % len(NOUNS)]
        tool = TOOLS[index % len(TOOLS)]
        purpose = PURPOSES[(index // 7) % len(PURPOSES)]
        text = (
            f"The {adjective} {noun} uses a {tool} to {purpose}. "
            f"The {adjective} {noun} is deployed in field operations. "
            f"Maintenance of the {noun} requires a {tool} check."
        )
        documents.append(Document(f"doc-{index:04d}", text))
    return documents


def build_queries(count: int) -> list[str]:
    rng = random.Random(11)
    return [
        f"How does the {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} work?"
        for _ in range(count)
    ]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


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
        "faiss_cpu": version("faiss-cpu"),
        "sentence_transformers": version("sentence-transformers"),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    embedder = SentenceTransformerEmbedder(batch_size=64)
    chunker = WordWindowChunker(size=64, overlap=0)
    corpus_store = FaissVectorStore(embedder.dimension)
    corpus_pipeline = IngestionService(chunker, embedder, corpus_store)
    embedder.embed(["warm up"] * 8)

    corpus = build_corpus(CORPUS_SIZE)
    started = time.perf_counter()
    ingestion = corpus_pipeline.ingest(corpus)
    index_ms = (time.perf_counter() - started) * 1000

    retriever = RetrievalService(embedder, corpus_store)
    latencies = []
    for query in build_queries(QUERY_COUNT):
        started = time.perf_counter()
        retriever.retrieve(query, TOP_K)
        latencies.append((time.perf_counter() - started) * 1000)

    mean_ms = statistics.fmean(latencies)
    queries_per_second = 1000 / mean_ms
    cost_per_million = (INSTANCE_HOURLY_USD / 3600) / queries_per_second * 1_000_000

    quality_store = FaissVectorStore(embedder.dimension)
    quality_ingestion = IngestionService(chunker, embedder, quality_store)
    quality_ingestion.ingest(DOCUMENTS)
    quality_retriever = RetrievalService(embedder, quality_store)
    generator = GenerationService(
        GroundedPromptBuilder(), ExtractiveLanguageModel()
    )
    quality = EvaluationService().evaluate(
        CASES, quality_retriever.retrieve, generator.answer
    )

    results = {
        "environment": environment(),
        "stack": {
            "embedding_model": DEFAULT_MODEL,
            "embedding_dimension": embedder.dimension,
            "vector_index": "faiss.IndexIDMap2(faiss.IndexFlatIP)",
            "corpus_documents": ingestion.documents,
            "corpus_chunks": ingestion.chunks,
            "top_k": TOP_K,
            "query_samples": QUERY_COUNT,
        },
        "performance": {
            "index_build_ms": round(index_ms, 1),
            "query_mean_ms": round(mean_ms, 2),
            "query_p50_ms": round(statistics.median(latencies), 2),
            "query_p95_ms": round(percentile(latencies, 0.95), 2),
            "queries_per_second": round(queries_per_second, 1),
            "cost_usd_per_million_queries": round(cost_per_million, 3),
            "cost_basis": {
                "instance_hourly_usd": INSTANCE_HOURLY_USD,
                "source": PRICE_SOURCE,
            },
        },
        "quality": {
            "retrieval": asdict(quality.retrieval),
            "answers": asdict(quality.answers),
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
