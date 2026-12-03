from __future__ import annotations

import random

from rageval.domain.models import Document, EvalCase
from rageval.domain.ports import Chunker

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

EXACT_CASES = 25
TOOL_CASES = 25
PURPOSE_CASES = 30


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
        documents.append(
            Document(
                f"doc-{index:04d}",
                text,
                {
                    "adjective": adjective,
                    "noun": noun,
                    "tool": tool,
                    "purpose": purpose,
                },
            )
        )
    return documents


def build_labelled_cases(
    documents: list[Document], chunker: Chunker, top_k: int, seed: int = 23
) -> list[EvalCase]:
    rng = random.Random(seed)
    chunk_ids = {
        document.id: frozenset(chunk.id for chunk in chunker.split(document))
        for document in documents
    }
    cases: list[EvalCase] = []

    for document in rng.sample(documents, EXACT_CASES):
        question = (
            f"How does the {document.metadata['adjective']} "
            f"{document.metadata['noun']} work?"
        )
        cases.append(EvalCase(question, chunk_ids[document.id], top_k))

    for _ in range(TOOL_CASES):
        anchor = rng.choice(documents)
        noun = anchor.metadata["noun"]
        tool = anchor.metadata["tool"]
        matches = [
            document
            for document in documents
            if document.metadata["noun"] == noun
            and document.metadata["tool"] == tool
        ]
        expected = frozenset(
            chunk_id for document in matches for chunk_id in chunk_ids[document.id]
        )
        cases.append(EvalCase(f"Which {noun} uses a {tool}?", expected, top_k))

    for _ in range(PURPOSE_CASES):
        anchor = rng.choice(documents)
        noun = anchor.metadata["noun"]
        purpose = anchor.metadata["purpose"]
        matches = [
            document
            for document in documents
            if document.metadata["noun"] == noun
            and document.metadata["purpose"] == purpose
        ]
        expected = frozenset(
            chunk_id for document in matches for chunk_id in chunk_ids[document.id]
        )
        cases.append(
            EvalCase(f"Which {noun} is used to {purpose}?", expected, top_k)
        )

    return cases
