"""FAISS dense index management.

Design:
- Index type: IndexFlatIP (exact inner-product search). With ~2.5k papers
  and likely <100k chunks, exact search is fast and avoids tuning ANN.
- Vectors are L2-normalized before insertion so inner product == cosine.
- FAISS row id == sqlite chunk rowid; the metadata store is the source of
  truth for chunk text and provenance.
- Index lives at settings.faiss_index_path; written atomically (write to
  .tmp, then rename) so a crash mid-build doesn't corrupt the index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class FaissIndex:
    def __init__(self, dim: int) -> None:
        # TODO: faiss.IndexFlatIP(dim)
        raise NotImplementedError

    def add(self, vectors: np.ndarray) -> None:
        """Append L2-normalized vectors. Returns nothing — order matches input."""
        raise NotImplementedError

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, ids) for top-k results."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> FaissIndex:
        raise NotImplementedError
