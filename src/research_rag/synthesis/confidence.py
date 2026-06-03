"""Optional post-hoc confidence recalibration.

The agent assigns a confidence label directly via the rubric in prompts.py.
This module exists for the calibration ablation in the eval suite: after a
batch of reports, fit a mapping from (claim features) -> empirical accuracy
and compare against the agent's self-assigned labels.

Features (initial set):
- num_citations
- num_distinct_papers_cited
- max chunk score from retrieval
- mean chunk score from retrieval
- whether any citation comes from an abstract vs. body
- whether quote tokens overlap heavily with claim tokens (overfit risk)
"""

from __future__ import annotations

from research_rag.synthesis.schemas import CitedClaim, Confidence


def features(claim: CitedClaim, retrieval_scores: dict[str, float]) -> dict[str, float]:
    raise NotImplementedError


def recalibrate(claim: CitedClaim, retrieval_scores: dict[str, float]) -> Confidence:
    """Return a re-derived confidence label (for eval comparison only)."""
    raise NotImplementedError
