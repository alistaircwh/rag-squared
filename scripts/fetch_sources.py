"""One-shot: download a source document per primary + applied paper.

Tries the LaTeX e-print tarball first (preferred for downstream parsing —
explicit section boundaries via `\\section{}`, structured citations via
`\\cite{key}`, clean math, no broken hyphens/ligatures). Only if the
e-print fetch fails (typically because the paper is a PDF-only submission
and the e-print endpoint returns `application/pdf`) do we fall back to
downloading the PDF for that specific paper.

Reads `papers ⨝ relevance` from SQLite (labels in {"primary", "applied"})
and writes:
    - e-prints              → `settings.eprint_dir/<arxiv_id>.tar.gz`
    - PDF fallbacks (only)  → `settings.pdf_dir/<arxiv_id>.pdf`

Polite-use: bursts of 4 requests per second with a 1-second sleep
between bursts, applied independently to each pass. Idempotent — existing
non-empty files are skipped, so re-runs only fetch what's missing.

Requires `populate_papers.py` and `classify_corpus.py` to have run first.

Run via:  uv run python scripts/fetch_sources.py
"""

from __future__ import annotations

import asyncio

from research_rag.config import settings
from research_rag.corpus.source_downloader import download_sources
from research_rag.indexing.metadata_store import MetadataStore


async def main() -> None:
    store = MetadataStore(settings.sqlite_path)
    papers = list(store.iter_relevant_papers(("primary", "applied")))
    print(
        f"fetching sources for {len(papers):,} papers "
        f"(eprints → {settings.eprint_dir}; pdf fallbacks → {settings.pdf_dir})",
        flush=True,
    )
    result = await download_sources(papers, settings.eprint_dir, settings.pdf_dir)
    print(
        f"done: {result.eprints_downloaded} eprints new, "
        f"{result.eprints_skipped} eprints skipped, "
        f"{result.pdfs_downloaded} pdf fallbacks new, "
        f"{result.pdfs_skipped} pdf fallbacks skipped, "
        f"{len(result.failures)} no source available",
        flush=True,
    )
    if result.failures:
        print("no source available (eprint AND pdf both failed):", flush=True)
        for arxiv_id, reason in result.failures[:50]:
            print(f"  {arxiv_id}: {reason}", flush=True)
        if len(result.failures) > 50:
            print(f"  ... and {len(result.failures) - 50} more", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
