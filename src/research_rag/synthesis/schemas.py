"""Pydantic schemas for the agent's structured output.

The `finalize_report` tool's input_schema is derived from `ResearchReport`
(via `build_finalize_tool`) so the Anthropic SDK's tool-use mechanism gives
us guaranteed-structured output without a fragile second JSON-parsing step.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Confidence(str, Enum):
    STRONG = "strong"
    MODERATE = "moderate"
    MIXED = "mixed"


class Citation(BaseModel):
    chunk_id: str = Field(..., description="ID of a chunk returned by search_papers/read_chunk")
    quote: str = Field(
        ...,
        description="Verbatim span from the chunk that supports the claim. "
        "Used by the faithfulness eval — must appear in the chunk text.",
    )


class CitedClaim(BaseModel):
    text: str = Field(..., description="A single declarative claim, ideally quantitative.")
    citations: list[Citation] = Field(..., min_length=1)
    confidence: Confidence
    rationale: str = Field(
        ...,
        description="One-sentence reason for the confidence label. "
        "Reference the rubric (e.g. '3 papers concur, no contradictions').",
    )


class ResearchReport(BaseModel):
    question: str
    summary: str = Field(..., description="2-4 sentence executive summary.")
    claims: list[CitedClaim] = Field(..., min_length=1)
    open_questions: list[str] = Field(default_factory=list)
    limitations: str = Field(
        default="",
        description="What the corpus does NOT cover that would be needed for a "
        "more complete answer. Be explicit when evidence is thin.",
    )


def build_finalize_tool() -> dict[str, Any]:
    """Build the Anthropic tool schema for finalize_report from ResearchReport."""
    return {
        "name": "finalize_report",
        "description": (
            "Submit the final structured research report. Call this exactly once "
            "when you have enough evidence to answer (or to honestly admit you "
            "cannot). After calling this, the agent loop ends."
        ),
        "input_schema": ResearchReport.model_json_schema(),
    }
