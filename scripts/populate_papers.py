"""One-shot: persist `Paper` rows for every filter survivor into SQLite.

Streams the Kaggle arXiv dump once, runs `filters.matches`, builds a
`Paper` via `to_paper`, and upserts each survivor into the `papers` table.
After this runs, downstream stages (PDF fetch, parse, chunk, index) can
read Paper objects from SQLite instead of re-streaming the 4.9 GB dump.

Idempotent — re-runs overwrite existing rows via INSERT … ON CONFLICT.

Run via:  uv run python scripts/populate_papers.py
"""

from __future__ import annotations

from research_rag.config import settings
from research_rag.corpus.metadata_dump import stream_dump, to_paper
from research_rag.corpus.filters import matches
from research_rag.indexing.metadata_store import MetadataStore

DUMP_PATH = settings.metadata_dir / "arxiv-metadata-oai-snapshot.json"
PROGRESS_EVERY = 200_000


def main() -> None:
    store = MetadataStore(settings.sqlite_path)
    print(f"streaming {DUMP_PATH} — upserting Paper rows for survivors...", flush=True)
    upserted = 0
    for i, row in enumerate(stream_dump(DUMP_PATH), start=1):
        if i % PROGRESS_EVERY == 0:
            print(f"  scanned {i:,} rows, {upserted:,} upserted...", flush=True)
        if not matches(row):
            continue
        store.upsert_paper(to_paper(row))
        upserted += 1
    print(f"done: {upserted:,} papers in {settings.sqlite_path}", flush=True)


if __name__ == "__main__":
    main()
