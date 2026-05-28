"""Settings load and derived paths."""

from __future__ import annotations

from research_rag.config import settings


def test_paths_derive_from_data_dir():
    assert settings.faiss_index_path.parent == settings.index_dir
    assert settings.sqlite_path.parent == settings.index_dir
    assert settings.pdf_dir.parent == settings.raw_dir


def test_arxiv_categories_parse():
    cats = settings.arxiv_category_list
    assert "cs.CL" in cats
    assert all("," not in c for c in cats)
