"""One-shot: classify the full RAG-candidate corpus via the Batches API.

Reads `Paper` rows from the SQLite `papers` table (populated by
`populate_papers.py`) and submits the whole set as a single Anthropic
message batch (50% off vs sync; eventual within 24h, usually minutes for
a few-thousand-paper batch).

Requires `populate_papers.py` to have run first — that's the stage that
streams the 4.9 GB dump and writes filter survivors into `papers`. Doing
the streaming once and persisting means this script (and any re-runs
with a tweaked prompt or model) avoids paying the streaming cost again.

Crash-safe: the in-flight batch id is written to a sidecar file the moment
the API accepts the submission, and the `relevance` table doubles as the
resume log. Re-running picks up where it left off — already-classified
papers are filtered out before submission.

Run via:  uv run python scripts/classify_corpus.py
"""

from __future__ import annotations

import asyncio

from research_rag.config import settings
from research_rag.corpus.relevance import classify_batch_via_api
from research_rag.indexing.metadata_store import MetadataStore


async def main() -> None:
    store = MetadataStore(settings.sqlite_path)
    papers = list(store.iter_papers())
    print(f"loaded {len(papers):,} papers from {settings.sqlite_path}", flush=True)
    await classify_batch_via_api(papers, store)


if __name__ == "__main__":
    asyncio.run(main())
