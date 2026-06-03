"""Hybrid retrieval via reciprocal rank fusion (RRF).

RRF score for a doc d:  sum over retrievers r of  1 / (k_rrf + rank_r(d))
with k_rrf = 60 (the canonical Cormack et al. 2009 value).

We fuse dense + BM25 lists rather than learn weights — RRF is parameter-light
and a known-strong baseline for hybrid retrieval. A learned reranker (see
reranker.py) is applied on top of the fused list when latency budget allows.
"""

from __future__ import annotations

from research_rag.retrieval.bm25 import BM25Retriever
from research_rag.retrieval.dense import DenseRetriever
from research_rag.retrieval.types import RetrievalResult

RRF_K = 60


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        candidate_k: int = 50,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.candidate_k = candidate_k

    def search(self, query: str, k: int = 20) -> list[RetrievalResult]:
        """Run dense + BM25, fuse via RRF, return top-k."""
        raise NotImplementedError
