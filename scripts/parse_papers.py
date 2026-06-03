"""One-shot: parse all relevant papers' LaTeX e-prints (and PDF fallbacks) into
processed sections + structured references.

Inputs:
    - SQLite metadata + relevance labels (from `populate_papers.py` + `classify_corpus.py`)
    - Eprint tarballs under `settings.eprint_dir` (from `fetch_sources.py`)
    - PDFs under `settings.pdf_dir` (from `fetch_sources.py`, fallback only —
      written only when the e-print fetch fails for a paper)

Outputs:
    - `data/processed/<arxiv_id>.sections.jsonl` per paper
    - `references_` rows in SQLite per paper

Prerequisites: pandoc on PATH; GROBID running on `settings.grobid_url` *only
if* any relevant paper lacks an e-print. Run via:
    uv run python scripts/parse_papers.py [--limit N] [--force]
"""

from __future__ import annotations

import argparse

from research_rag.config import settings
from research_rag.corpus.parse_router import (
    check_grobid,
    check_pandoc,
    needs_grobid,
    parse_all,
)
from research_rag.indexing.metadata_store import MetadataStore


def main(limit: int | None = None, force: bool = False) -> None:
    store = MetadataStore(settings.sqlite_path)
    papers = list(store.iter_relevant_papers(("primary", "applied")))
    print(
        f"loaded {len(papers):,} relevant papers from {settings.sqlite_path}",
        flush=True,
    )
    if limit:
        papers = papers[:limit]
        print(f"limit applied: parsing first {len(papers)}", flush=True)

    check_pandoc()
    if needs_grobid(papers):
        check_grobid()

    parse_all(papers, store, force=force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-parse even if done")
    args = parser.parse_args()
    main(limit=args.limit, force=args.force)
