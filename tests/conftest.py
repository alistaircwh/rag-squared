"""Shared pytest fixtures.

Most fixtures here build small in-memory versions of the index / store so unit
tests run without external API calls or large data files. Tests that need the
real corpus or live APIs should be marked `@pytest.mark.integration` and
skipped by default.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def tmp_data_dir(tmp_path):
    """A clean data root for an isolated test run."""
    (tmp_path / "raw" / "pdfs").mkdir(parents=True)
    (tmp_path / "raw" / "metadata").mkdir(parents=True)
    (tmp_path / "processed").mkdir(parents=True)
    (tmp_path / "index").mkdir(parents=True)
    return tmp_path
