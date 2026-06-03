"""Optional reranker stage applied to fused hybrid results.

Two interchangeable backends:
    1. Voyage rerank API (`voyageai.Client.rerank`) — same provider as
       embeddings, no extra infra.
    2. LLM rerank — ask Claude to score query-passage pairs. Slower / pricier
       but useful as an ablation in the eval suite.

Both implement `Reranker.rerank(query, candidates, k) -> list[RetrievalResult]`.
"""

from __future__ import annotations

from typing import Protocol

from research_rag.retrieval.types import RetrievalResult


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[RetrievalResult], k: int
    ) -> list[RetrievalResult]: ...


class VoyageReranker:
    def __init__(self, model: str = "rerank-2") -> None:
        raise NotImplementedError

    def rerank(
        self, query: str, candidates: list[RetrievalResult], k: int
    ) -> list[RetrievalResult]:
        raise NotImplementedError


class ClaudeReranker:
    """Score query-passage relevance with Claude. Used as an eval ablation."""

    def __init__(self, model: str | None = None) -> None:
        raise NotImplementedError

    def rerank(
        self, query: str, candidates: list[RetrievalResult], k: int
    ) -> list[RetrievalResult]:
        raise NotImplementedError
