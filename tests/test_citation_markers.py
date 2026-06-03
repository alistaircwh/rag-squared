"""Roundtrip tests for the shared citation-marker format."""

from __future__ import annotations

from research_rag.corpus.citation_markers import (
    CITATION_RE,
    extract_cite_keys,
    format_marker,
    format_markers,
    strip_markers,
)


def test_format_marker_canonical():
    assert format_marker("smith2020") == "[[CITE:smith2020]]"


def test_multi_cite_adjacency():
    assert format_markers(["a", "b", "c"]) == "[[CITE:a]][[CITE:b]][[CITE:c]]"


def test_extract_returns_keys_in_order():
    text = "See [[CITE:foo]] and [[CITE:bar]] and again [[CITE:foo]]."
    assert extract_cite_keys(text) == ["foo", "bar", "foo"]


def test_strip_removes_markers_only():
    text = "Prior work [[CITE:smith2020]] proposed X."
    assert strip_markers(text) == "Prior work  proposed X."


def test_regex_matches_format_marker():
    text = format_marker("kebab-key_2024")
    assert CITATION_RE.findall(text) == ["kebab-key_2024"]


def test_roundtrip_format_then_extract():
    keys = ["a", "smith2020", "joshi-et-al-17"]
    text = format_markers(keys)
    assert extract_cite_keys(text) == keys
    assert strip_markers(text) == ""
