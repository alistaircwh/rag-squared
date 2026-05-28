"""Pydantic models for corpus objects.

A `Paper` is one arXiv entry (metadata only).
A `Section` is a parsed top-level section of a paper's full text.
A `Chunk` is a retrievable passage — the unit indexed by FAISS / BM25 and
the unit returned by tool calls to the agent. Every chunk carries enough
provenance (paper id, section, char offsets) for citation faithfulness checks.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class Relevance(str, Enum):
    """LLM-assigned label for a paper's relationship to RAG.

    Set after the cheap keyword/category filter narrows the candidate pool;
    downstream retrieval typically restricts to PRIMARY + APPLIED.
    """

    PRIMARY = "primary"
    APPLIED = "applied"
    RELATED = "related"
    UNRELATED = "unrelated"


class Paper(BaseModel):
    arxiv_id: str = Field(..., description="e.g. '2310.11511'")
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: date
    updated: date | None = None
    pdf_url: str
    primary_category: str
    comments: str | None = Field(
        default=None,
        description="Author-submitted 'Comments:' line — venue, page count, revision notes.",
    )
    relevance: Relevance | None = Field(
        default=None,
        description="LLM classification; None means not-yet-classified.",
    )


class Section(BaseModel):
    paper_id: str
    index: int
    heading: str
    text: str


class Reference(BaseModel):
    """One bibliography entry of a citing paper.

    `cite_key` is the token that appears inside `[[CITE:...]]` markers in
    `Section.text` — for the pandoc path it's the bibtex key; for the GROBID
    path it's synthesized from author + year (see grobid_parser). Keys are
    paper-local, so cross-paper collisions don't matter — the PK is
    (paper_id, cite_key).
    """

    paper_id: str
    cite_key: str
    raw: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = Field(
        default=None,
        description="arXiv id of the *referenced* paper, if it is itself on arXiv.",
    )


class Chunk(BaseModel):
    chunk_id: str = Field(..., description="stable id, e.g. '<arxiv_id>::<section>::<idx>'")
    paper_id: str
    section_heading: str | None
    text: str
    char_start: int
    char_end: int
    token_count: int
    source: str = Field(..., description="'abstract' | 'body'")
