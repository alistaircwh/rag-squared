"""Preview the classifier on 100 random filter survivors before the full batch.

Reads `Paper` rows from the SQLite `papers` table (populated by
`populate_papers.py`), takes a uniform random sample of N_SAMPLE,
classifies each via `relevance.classify`, persists labels to the
`relevance` table, then prints the stored rows.

Sync classify (immediate feedback) rather than the Batches API — use this
to tune the prompt before committing budget to `classify_corpus.py`.

Run via:
    uv run python scripts/classify_sample.py
"""

from __future__ import annotations

import random
import sys

from research_rag.config import settings
from research_rag.corpus.relevance import classify
from research_rag.indexing.metadata_store import MetadataStore

N_SAMPLE = 100


def sample_and_classify() -> None:
    print(f"=== Classify {N_SAMPLE} random filter survivors ===")
    print(f"(reading from {settings.sqlite_path}; rows persist for the full batch run)\n")
    sys.stdout.flush()

    store = MetadataStore(settings.sqlite_path)
    population = list(store.iter_papers())
    if not population:
        sys.exit(
            f"No papers in {settings.sqlite_path}. "
            "Run scripts/populate_papers.py first."
        )

    rng = random.Random()
    sample = rng.sample(population, min(N_SAMPLE, len(population)))
    print(f"sampled {len(sample)} of {len(population):,} papers\n")
    sys.stdout.flush()
    if len(sample) < N_SAMPLE:
        print(
            f"WARNING: only {len(sample)} papers available, wanted {N_SAMPLE}",
            file=sys.stderr,
        )

    for n, paper in enumerate(sample, start=1):
        result = classify(paper)
        store.set_relevance(paper.arxiv_id, result.label, result.reason)
        print(f"--- {n}/{len(sample)}: {paper.arxiv_id} ---")
        print(f"title:  {paper.title}")
        print(f"label:  {result.label.value}")
        print(f"reason: {result.reason}")
        print()
        sys.stdout.flush()

    print("=== stored rows ===")
    cur = store.conn.execute("SELECT * FROM relevance")
    print(" | ".join(c[0] for c in cur.description))
    for row in cur:
        print(" | ".join(str(v) for v in row))
    sys.stdout.flush()


if __name__ == "__main__":
    sample_and_classify()
