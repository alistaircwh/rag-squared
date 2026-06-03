"""Smoke check: confirm the Kaggle arXiv dump streams, filters, and adapts.

Two stages by default:
    1. Stream sanity — print the first 3 raw rows' keys + id/title to confirm
       the file is where we think it is and the schema matches assumptions.
    2. Pipeline sanity — stream the whole file, run `filters.matches`, and
       build a `Paper` via `to_paper` for the first few survivors. Validates
       the full stream → filter → adapt chain.

With `--count`: skip the staged checks and instead do a full pass over the
dump, reporting total survivors of `filters.matches`. Useful for sizing the
LLM budget for the relevance classifier downstream.

For previewing the classifier on real data before the full batch run, see
`scripts/classify_sample.py`.

Run via:
    uv run python scripts/check_dump.py
    uv run python scripts/check_dump.py --count
    uv run python scripts/check_dump.py path/to/other-dump.json.gz
"""

from __future__ import annotations

import sys
from itertools import islice
from pathlib import Path

from research_rag.corpus.metadata_dump import stream_dump, to_paper
from research_rag.corpus.filters import matches

DEFAULT_PATH = Path("data/raw/metadata/arxiv-metadata-oai-snapshot.json")
N_RAW_ROWS = 3
N_MATCHES = 10
PROGRESS_EVERY = 100_000


def check_stream(dump_path: Path) -> None:
    print("=== Stage 1: first 3 raw rows ===")
    for row in islice(stream_dump(dump_path), N_RAW_ROWS):
        print(sorted(row.keys()))
        print(row["id"], "|", row["title"][:80].replace("\n", " "))
        print()
    sys.stdout.flush()


def check_pipeline(dump_path: Path) -> None:
    print(f"=== Stage 2: first {N_MATCHES} filter survivors → Paper ===")
    print("(scanning the full dump; pre-2022 rows are skipped — may take a few minutes)\n")
    matched = 0
    for i, row in enumerate(stream_dump(dump_path), start=1):
        if i % PROGRESS_EVERY == 0:
            print(f"  scanned {i:,} rows, {matched} matches...", file=sys.stderr)
        if not matches(row):
            continue
        paper = to_paper(row)
        print(f"--- match {matched + 1} ---")
        print(f"arxiv_id:         {paper.arxiv_id}")
        print(f"title:            {paper.title}")
        print(f"authors:          {paper.authors[:3]}{' ...' if len(paper.authors) > 3 else ''}")
        print(f"primary_category: {paper.primary_category}")
        print(f"categories:       {paper.categories}")
        print(f"published:        {paper.published}")
        print(f"updated:          {paper.updated}")
        print(f"pdf_url:          {paper.pdf_url}")
        print(f"comments:         {paper.comments}")
        print(f"abstract[:200]:   {paper.abstract[:200]}")
        print()
        matched += 1
        if matched >= N_MATCHES:
            return
    print(f"WARNING: scanned entire dump, only {matched} matches found.", file=sys.stderr)


def count_matches(dump_path: Path) -> None:
    print("=== Full-dump match count ===")
    sys.stdout.flush()
    matched = 0
    scanned = 0
    for scanned, row in enumerate(stream_dump(dump_path), start=1):
        if scanned % PROGRESS_EVERY == 0:
            print(f"  scanned {scanned:,} rows, {matched:,} matches...", file=sys.stderr)
        if matches(row):
            matched += 1
    print(f"\nTotal: {matched:,} matches in {scanned:,} rows "
          f"({matched / scanned:.2%} of dump).")


def main(dump_path: Path, count_only: bool) -> None:
    if not dump_path.exists():
        sys.exit(f"Dump not found: {dump_path}")
    if count_only:
        count_matches(dump_path)
    else:
        check_stream(dump_path)
        check_pipeline(dump_path)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--count"]
    count_only = "--count" in sys.argv
    path = Path(args[0]) if args else DEFAULT_PATH
    main(path, count_only)
