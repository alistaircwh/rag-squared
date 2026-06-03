"""Shared citation-marker format used by both LaTeX and GROBID parsers.

Citation markers are kept *inline* inside `Section.text` as `[[CITE:<key>]]`
so chunks retain citation positions for audit. Both parser backends emit
this exact format so downstream code (chunker, embedder, faithfulness
checker) only ever sees one shape.

The embedder should strip markers before encoding via `strip_markers`;
the faithfulness checker reads the raw form to ground claims to references.

Known edge case: a marker can be split across chunk boundaries by a naive
character-window chunker. The chunker should snap chunk edges to whitespace
*outside* a `[[CITE:...]]` span. That refinement is deferred until it
actually causes a problem in practice.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

CITATION_RE = re.compile(r"\[\[CITE:([^\]]+)\]\]")


def format_marker(cite_key: str) -> str:
    """Render a citation key as the canonical inline marker."""
    return f"[[CITE:{cite_key}]]"


def format_markers(cite_keys: Iterable[str]) -> str:
    """Render multiple keys as adjacent markers (no spacing)."""
    return "".join(format_marker(k) for k in cite_keys)


def strip_markers(text: str) -> str:
    """Remove all citation markers from `text` (for embedding/display)."""
    return CITATION_RE.sub("", text)


def extract_cite_keys(text: str) -> list[str]:
    """Return all cite keys in document order, including duplicates."""
    return CITATION_RE.findall(text)
