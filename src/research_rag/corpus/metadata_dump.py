"""Stream the Kaggle arXiv metadata dump and adapt rows to `Paper` objects.

Source: the Kaggle arXiv metadata dump (JSONL of raw records). We stream it
rather than hitting the live arXiv API — the dump is one file, reproducible,
and avoids polite-use rate limits across long ingestion runs.

Used by:
    - `populate_papers.py`: stream → `filters.matches` → upsert survivors
      into the `papers` table.
    - `check_dump.py`: smoke-check the stream + adapter chain.

For downloading the actual paper sources (PDF / e-print), see `source_downloader`.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from research_rag.corpus.schemas import Paper


def stream_dump(dump_path: Path) -> Iterable[dict[str, Any]]:
    """Yield raw dict rows from the Kaggle arXiv metadata JSONL dump.

    Despite the .json extension, the file is JSONL (one JSON object per line).
    Streamed line-by-line so the full ~5GB never sits in memory. Gzipped
    variants (.json.gz) are handled transparently. A malformed line aborts
    iteration with a ValueError naming the line number — silent skipping
    would hide a corrupted download as a "successful" partial ingestion.
    """
    opener = gzip.open if dump_path.suffix == ".gz" else open
    with opener(dump_path, mode="rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Malformed JSON at line {line_num} of {dump_path}: "
                    f"{line[:120]!r}"
                ) from e


def _normalize(text: str) -> str:
    """Collapse arXiv's soft line-wrap whitespace in titles and abstracts."""
    return " ".join(text.split())


def _format_author(parsed: list[str]) -> str:
    """`authors_parsed` rows are [last, first, suffix]; render as 'First Last [Suffix]'."""
    last, first, *rest = parsed
    suffix = rest[0] if rest and rest[0] else ""
    name = f"{first} {last}".strip()
    return f"{name} {suffix}".strip() if suffix else name


def to_paper(row: dict[str, Any]) -> Paper:
    """Build a Paper from a Kaggle dump row (post-filter).

    Assumes `filters.matches` has already validated row shape (categories,
    title, abstract, update_date present). Derives fields the dump doesn't
    carry directly: pdf_url from `id`, primary_category from `categories[0]`,
    published from the first entry of `versions` (original submission date).
    """
    arxiv_id = row["id"]
    categories = row["categories"].split()
    comments = row["comments"]
    return Paper(
        arxiv_id=arxiv_id,
        title=_normalize(row["title"]),
        authors=[_format_author(a) for a in row["authors_parsed"]],
        abstract=_normalize(row["abstract"]),
        categories=categories,
        published=parsedate_to_datetime(row["versions"][0]["created"]).date(),
        updated=date.fromisoformat(row["update_date"]),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        primary_category=categories[0],
        comments=_normalize(comments) if comments else None,
    )
