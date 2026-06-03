"""Shared retrieval types."""

from __future__ import annotations

from pydantic import BaseModel

from research_rag.corpus.schemas import Chunk


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    source: str  # 'dense' | 'bm25' | 'hybrid' | 'rerank'
