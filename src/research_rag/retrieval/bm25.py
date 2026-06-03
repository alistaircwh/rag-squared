"""BM25 sparse retrieval.

Uses `rank_bm25.BM25Okapi`. The index holds a list of tokenized chunks and
a parallel list of chunk rowids that align with sqlite (and FAISS). Tokens
are produced by a simple lower+split tokenizer; we deliberately don't lemmatize
so that exact term matches (model names, acronyms like "RAG", "DPR") stay sharp.

Persisted as a single pickle at settings.bm25_path. Rebuild from sqlite on
demand — pickled BM25 is small (~MB) at this corpus size.
"""

from __future__ import annotations

from pathlib import Path

from research_rag.indexing.metadata_store import MetadataStore
from research_rag.retrieval.types import RetrievalResult


def tokenize(text: str) -> list[str]:
    """Lowercase + split on non-alphanumeric. No stemming."""
    raise NotImplementedError


class BM25Retriever:
    def __init__(self, store: MetadataStore) -> None:
        self.store = store
        # TODO: self.bm25: BM25Okapi | None = None
        # TODO: self.rowids: list[int] = []
        raise NotImplementedError

    def build(self) -> None:
        """Read all chunks from sqlite, tokenize, build BM25Okapi."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def search(self, query: str, k: int = 20) -> list[RetrievalResult]:
        raise NotImplementedError
