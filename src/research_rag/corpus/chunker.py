"""Chunk parsed sections into retrievable passages.

Strategy (section-aware sliding window):
- Each abstract becomes one chunk (`source="abstract"`).
- Body sections are split into ~512-token windows with ~64-token overlap.
- A chunk never crosses section boundaries — losing local context is worse
  than under-packing a chunk.
- Token counts use a simple tiktoken-style approximation; for Voyage embeddings
  we cap at the model's input limit.

`make_chunks` is deterministic so chunk_ids stay stable across rebuilds.
"""

from __future__ import annotations

from research_rag.corpus.schemas import Chunk, Paper, Section

CHUNK_TARGET_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64


def chunk_abstract(paper: Paper) -> Chunk:
    """Wrap an abstract as a single Chunk."""
    raise NotImplementedError


def chunk_section(paper_id: str, section: Section) -> list[Chunk]:
    """Sliding-window chunks for one section, never crossing section bounds."""
    raise NotImplementedError


def make_chunks(paper: Paper, sections: list[Section]) -> list[Chunk]:
    """Produce all chunks for one paper: abstract + body sections."""
    raise NotImplementedError
