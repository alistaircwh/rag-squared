"""Voyage AI embedding wrapper.

Responsibilities:
- Batch chunks up to Voyage's batch size and token limits.
- Use `input_type="document"` at index time, `input_type="query"` at query time.
- Retry on transient errors (tenacity).
- Cache embeddings on disk keyed by (model, sha256(text)) so re-indexing
  during development doesn't burn the API.
"""

from __future__ import annotations

import numpy as np


class VoyageEmbedder:
    """Thin wrapper around the voyageai client."""

    def __init__(self, model: str | None = None) -> None:
        # TODO: init voyageai.Client with settings.voyage_api_key
        raise NotImplementedError

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a (N, D) float32 array. Use input_type='document'."""
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (D,) float32 array. Use input_type='query'."""
        raise NotImplementedError
