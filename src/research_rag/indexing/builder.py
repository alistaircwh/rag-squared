"""End-to-end index builder.

Pipeline:
    processed sections + paper metadata
        → make_chunks
        → embed (Voyage, batched)
        → FaissIndex.add (in same order)
        → MetadataStore.insert_chunks (rowids must align with FAISS ids)
        → also build BM25 over the same chunks (research_rag.retrieval.bm25)

Idempotency: if the sqlite store already contains a chunk_id, skip it
(both FAISS and BM25 rebuild from the sqlite source of truth so the three
stores stay in lockstep).
"""

from __future__ import annotations


def build() -> None:
    raise NotImplementedError
