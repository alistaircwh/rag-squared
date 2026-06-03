"""Smoke tests for Pydantic schemas — these are the data contracts between modules."""

from __future__ import annotations

from research_rag.synthesis.schemas import (
    Citation,
    CitedClaim,
    Confidence,
    ResearchReport,
    build_finalize_tool,
)


def test_research_report_minimal():
    report = ResearchReport(
        question="What is RAG?",
        summary="Retrieval-augmented generation combines retrieval and generation.",
        claims=[
            CitedClaim(
                text="RAG improves factual accuracy.",
                citations=[Citation(chunk_id="2310.11511::abstract::0", quote="improves factual accuracy")],
                confidence=Confidence.MODERATE,
                rationale="Single supporting paper; no contradicting evidence retrieved.",
            )
        ],
    )
    assert report.claims[0].confidence == Confidence.MODERATE


def test_finalize_tool_schema_shape():
    tool = build_finalize_tool()
    assert tool["name"] == "finalize_report"
    assert "input_schema" in tool
    assert tool["input_schema"]["type"] == "object"
