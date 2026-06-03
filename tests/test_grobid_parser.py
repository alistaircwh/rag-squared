"""Tests for the GROBID TEI XML parser (offline: uses a static fixture)."""

from __future__ import annotations

from pathlib import Path

from research_rag.corpus.grobid_parser import parse_tei

FIXTURE = Path(__file__).parent / "fixtures" / "sample.tei.xml"


def test_parses_top_level_sections():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    headings = [s.heading for s in sections]
    assert headings == ["Introduction", "Method"]


def test_drops_acknowledgments_and_references_sections():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    headings_lower = [s.heading.lower() for s in sections]
    assert "acknowledgments" not in headings_lower
    assert "references" not in headings_lower


def test_subheading_folded_into_parent_as_bold():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    method = next(s for s in sections if s.heading == "Method")
    assert "**Encoder**" in method.text


def test_inline_cite_markers_use_synthesized_keys():
    sections, refs = parse_tei("test", FIXTURE.read_bytes())
    keys = {r.cite_key for r in refs}
    assert keys == {"karpukhin2020", "lewis2020"}
    intro = next(s for s in sections if s.heading == "Introduction")
    assert "[[CITE:karpukhin2020]]" in intro.text
    assert "[[CITE:lewis2020]]" in intro.text


def test_formula_rendered_as_dollar_tex():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    intro = next(s for s in sections if s.heading == "Introduction")
    assert "$L = -\\log p(y|x)$" in intro.text


def test_figure_caption_emitted_as_placeholder():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    method = next(s for s in sections if s.heading == "Method")
    assert "[FIGURE: Architecture diagram.]" in method.text


def test_references_extracted_with_doi_and_arxiv():
    _, refs = parse_tei("test", FIXTURE.read_bytes())
    by_key = {r.cite_key: r for r in refs}
    assert by_key["karpukhin2020"].doi == "10.18653/v1/2020.emnlp-main.550"
    assert by_key["lewis2020"].arxiv_id == "2005.11401"
    assert by_key["karpukhin2020"].year == 2020
    assert "Karpukhin" in by_key["karpukhin2020"].authors[0]


def test_section_indices_are_zero_based_and_contiguous():
    sections, _ = parse_tei("test", FIXTURE.read_bytes())
    assert [s.index for s in sections] == list(range(len(sections)))
