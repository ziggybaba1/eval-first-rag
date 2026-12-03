import json
from dataclasses import asdict
from pathlib import Path

from rageval.bootstrap import build_pipeline
from rageval.domain.models import AnswerMetrics, EvaluationReport, RetrievalMetrics
from examples.sample_data import CASES, DOCUMENTS

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baselines" / "latest.json"


def _load(path: Path) -> EvaluationReport:
    data = json.loads(path.read_text())
    return EvaluationReport(
        RetrievalMetrics(**data["retrieval"]),
        AnswerMetrics(**data["answers"]),
    )


def _save(report: EvaluationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "retrieval": asdict(report.retrieval),
        "answers": asdict(report.answers),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    pipeline = build_pipeline()
    pipeline.ingestion.ingest(DOCUMENTS)
    current = pipeline.evaluation.evaluate(
        CASES, pipeline.retrieval.retrieve, pipeline.generation.answer
    )

    if not BASELINE_PATH.exists():
        _save(current, BASELINE_PATH)
        print(f"Baseline created at {BASELINE_PATH}")
        return 0

    gate = pipeline.evaluation.detect_regressions(
        _load(BASELINE_PATH), current, tolerance=0.01
    )
    if gate.passed:
        print("Quality gate: PASS")
        return 0

    print("Quality gate: FAIL")
    for regression in gate.regressions:
        print(
            f"  {regression.metric}: "
            f"{regression.baseline:.3f} -> {regression.candidate:.3f}"
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
