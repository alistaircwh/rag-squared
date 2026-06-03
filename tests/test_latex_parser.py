"""Tests for the LaTeX e-print parser (requires pandoc on PATH)."""

from __future__ import annotations

from pathlib import Path
from shutil import which

import pytest

from research_rag.config import settings
from research_rag.corpus.latex_parser import parse_eprint

TARBALL = Path("data/raw/eprints/2201.05880.tar.gz")

pytestmark = pytest.mark.skipif(
    which(settings.pandoc_bin) is None or not TARBALL.exists(),
    reason="needs pandoc on PATH and the 2201.05880 e-print on disk",
)


def test_parses_multiple_sections():
    sections, _ = parse_eprint("2201.05880", TARBALL)
    assert len(sections) >= 4
    headings = {s.heading.lower() for s in sections}
    assert any("introduction" in h for h in headings)


def test_drops_abstract_and_references_sections():
    sections, _ = parse_eprint("2201.05880", TARBALL)
    headings_lower = [s.heading.lower() for s in sections]
    assert "abstract" not in headings_lower
    assert "references" not in headings_lower
    assert "bibliography" not in headings_lower


def test_emits_citation_markers():
    sections, _ = parse_eprint("2201.05880", TARBALL)
    joined = "\n".join(s.text for s in sections)
    assert "[[CITE:" in joined


def test_references_loaded():
    _, refs = parse_eprint("2201.05880", TARBALL)
    assert len(refs) >= 10
    assert all(r.cite_key for r in refs)


def test_section_indices_zero_based_contiguous():
    sections, _ = parse_eprint("2201.05880", TARBALL)
    assert [s.index for s in sections] == list(range(len(sections)))
