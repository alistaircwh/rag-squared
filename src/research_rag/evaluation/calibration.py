"""Calibration evaluation for confidence labels.

Per-claim, we have:
    label  ∈ {strong, moderate, mixed}     (predicted by the agent)
    correct ∈ {0, 1}                       (from faithfulness eval — claim
                                            was 'ok' AND, where gold claims
                                            exist, semantically matches one)

We map each label to a probability proxy (strong→0.9, moderate→0.7, mixed→0.4
— initial defaults; tune empirically) and compute:

- Expected Calibration Error (ECE) with 10 equal-width bins.
- Per-bucket accuracy (reliability diagram data).
- Maximum Calibration Error (MCE).
- Brier score.

A well-calibrated agent: 'strong' claims should be correct ~90% of the time
in the eval set. If 'strong' claims are only 60% correct, the model is
overconfident — flagged in the eval report.
"""

from __future__ import annotations

from pydantic import BaseModel

from research_rag.synthesis.schemas import Confidence

LABEL_TO_PROB: dict[Confidence, float] = {
    Confidence.STRONG: 0.9,
    Confidence.MODERATE: 0.7,
    Confidence.MIXED: 0.4,
}


class Bucket(BaseModel):
    label: Confidence
    n: int
    accuracy: float
    expected: float


class CalibrationReport(BaseModel):
    ece: float
    mce: float
    brier: float
    buckets: list[Bucket]


def expected_calibration_error(probs: list[float], correct: list[int], n_bins: int = 10) -> float:
    raise NotImplementedError


def brier_score(probs: list[float], correct: list[int]) -> float:
    raise NotImplementedError


def evaluate(labels: list[Confidence], correct: list[int]) -> CalibrationReport:
    raise NotImplementedError


def reliability_diagram(report: CalibrationReport, out_path: str) -> None:
    """Render a reliability diagram (matplotlib) to disk."""
    raise NotImplementedError
