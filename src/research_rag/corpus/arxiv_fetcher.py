"""Fetch arXiv papers matching the corpus criteria.

Source: the Kaggle arXiv metadata dump (JSONL of raw records). We stream it
rather than hitting the live arXiv API — the dump is one file, reproducible,
and avoids polite-use rate limits across long ingestion runs.

Pipeline (each step is a separate script under scripts/):
    1. `populate_papers.py`: stream Kaggle dump → `filters.matches` →
       upsert survivors into the `papers` table.
    2. `classify_corpus.py`: read `papers` → LLM classify → write labels
       into the `relevance` table.
    3. `fetch_eprints.py`: read `papers ⨝ relevance` → download LaTeX
       source tarballs (preferred — gives section structure + citation
       keys + clean math).
    4. `fetch_pdfs.py`: same papers, but PDFs — used as a fallback for
       the small fraction of papers that have no e-print source.

Downloads go through export.arxiv.org (the bulk-data subdomain) and follow
the published polite-use schedule: bursts of 4 requests per second with a
1-second sleep between bursts.
"""

from __future__ import annotations

import asyncio
import gzip
import json
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_rag.corpus.schemas import Paper

DOWNLOAD_HOST = "export.arxiv.org"
BURST_SIZE = 4
BURST_SLEEP_SEC = 1.0
PDF_MAGIC = b"%PDF"
GZIP_MAGIC = b"\x1f\x8b"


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


_RETRY = retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.RequestError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=2, max=30),
    reraise=True,
)


def _pdf_url(paper: Paper) -> str:
    """Route the canonical pdf_url through export.arxiv.org for bulk downloads."""
    return paper.pdf_url.replace("arxiv.org/pdf", f"{DOWNLOAD_HOST}/pdf", 1)


def _eprint_url(paper: Paper) -> str:
    """arXiv e-print endpoint: returns the LaTeX source tarball (no extension)."""
    return f"https://{DOWNLOAD_HOST}/e-print/{paper.arxiv_id}"


@_RETRY
async def download_pdf(paper: Paper, out_dir: Path, client: httpx.AsyncClient) -> bool:
    """Download one PDF to `out_dir/<arxiv_id>.pdf`. Returns True if downloaded.

    Idempotent: a non-empty existing file is left alone and the function
    returns False. Writes to a `.tmp` sibling first and renames on success,
    so a crash mid-download never leaves a partial file masquerading as a
    completed one. Verifies the `%PDF` magic so an HTML error page from
    arXiv (e.g. withdrawn paper) isn't silently persisted as a PDF.
    """
    target = out_dir / f"{paper.arxiv_id}.pdf"
    if target.exists() and target.stat().st_size > 0:
        return False
    response = await client.get(_pdf_url(paper), follow_redirects=True)
    response.raise_for_status()
    body = response.content
    if not body.startswith(PDF_MAGIC):
        raise ValueError(f"{paper.arxiv_id}: response is not a PDF (first bytes: {body[:8]!r})")
    _atomic_write(target, body)
    return True


@_RETRY
async def download_eprint(paper: Paper, out_dir: Path, client: httpx.AsyncClient) -> bool:
    """Download one e-print tarball to `out_dir/<arxiv_id>.tar.gz`.

    arXiv ships LaTeX source as a gzip stream (commonly a tarball, occasionally
    a single gzipped .tex for one-file submissions — both start with the same
    1f 8b magic). PDF-only submissions return application/pdf instead, which
    is rejected here and surfaced as a failure so the caller can fall back to
    `download_pdf` for those papers.

    Idempotent and crash-safe via the same `.tmp` rename pattern as the PDF
    downloader.
    """
    target = out_dir / f"{paper.arxiv_id}.tar.gz"
    if target.exists() and target.stat().st_size > 0:
        return False
    response = await client.get(_eprint_url(paper), follow_redirects=True)
    response.raise_for_status()
    body = response.content
    if not body.startswith(GZIP_MAGIC):
        ct = response.headers.get("content-type", "?")
        raise ValueError(
            f"{paper.arxiv_id}: e-print is not gzip "
            f"(content-type={ct}, first bytes={body[:8]!r})"
        )
    _atomic_write(target, body)
    return True


def _atomic_write(target: Path, body: bytes) -> None:
    """Write `body` to `target` via a sibling tmp file + rename. Crash-safe."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(body)
    tmp.rename(target)


async def _download_batched(
    papers: Sequence[Paper],
    out_dir: Path,
    one: Callable[[Paper, Path, httpx.AsyncClient], Awaitable[bool]],
    burst_size: int,
    burst_sleep: float,
    progress_every: int,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Run `one(paper, out_dir, client)` for every paper in bursts.

    Sends `burst_size` concurrent requests, awaits the burst, sleeps
    `burst_sleep` seconds, repeats. With the defaults (4 + 1s) the sustained
    rate is 4 req/sec — what the arXiv bulk-data page allows.

    Returns (downloaded, skipped, failures); failures are logged rather than
    aborting the run so a few bad papers don't waste a multi-thousand-paper job.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = skipped = 0
    failures: list[tuple[str, str]] = []
    timeout = httpx.Timeout(60.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for i in range(0, len(papers), burst_size):
            burst = papers[i : i + burst_size]
            results = await asyncio.gather(
                *(one(p, out_dir, client) for p in burst),
                return_exceptions=True,
            )
            for paper, result in zip(burst, results, strict=True):
                if isinstance(result, BaseException):
                    failures.append((paper.arxiv_id, f"{type(result).__name__}: {result}"))
                elif result:
                    downloaded += 1
                else:
                    skipped += 1
            done = i + len(burst)
            if done % progress_every < burst_size:
                print(
                    f"  {done}/{len(papers)}: {downloaded} new, {skipped} skipped, "
                    f"{len(failures)} failed",
                    flush=True,
                )
            if done < len(papers):
                await asyncio.sleep(burst_sleep)
    return downloaded, skipped, failures


async def download_pdfs(
    papers: Sequence[Paper],
    out_dir: Path,
    burst_size: int = BURST_SIZE,
    burst_sleep: float = BURST_SLEEP_SEC,
    progress_every: int = 100,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Bulk PDF download via the polite-use burst schedule."""
    return await _download_batched(
        papers, out_dir, download_pdf, burst_size, burst_sleep, progress_every
    )


async def download_eprints(
    papers: Sequence[Paper],
    out_dir: Path,
    burst_size: int = BURST_SIZE,
    burst_sleep: float = BURST_SLEEP_SEC,
    progress_every: int = 100,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Bulk e-print (LaTeX source) download via the polite-use burst schedule."""
    return await _download_batched(
        papers, out_dir, download_eprint, burst_size, burst_sleep, progress_every
    )
