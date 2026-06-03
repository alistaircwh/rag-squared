"""Dense retrieval over the FAISS index."""

from __future__ import annotations

from research_rag.indexing.faiss_index import FaissIndex
from research_rag.indexing.metadata_store import MetadataStore
from research_rag.indexing.embedder import VoyageEmbedder
from research_rag.retrieval.types import RetrievalResult


class DenseRetriever:
    def __init__(
        self,
        embedder: VoyageEmbedder,
        index: FaissIndex,
        store: MetadataStore,
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.store = store

    def search(self, query: str, k: int = 20) -> list[RetrievalResult]:
        """Embed the query, search FAISS, hydrate chunks from sqlite."""
        raise NotImplementedError
