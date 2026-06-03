"""Download arXiv paper sources (LaTeX e-print preferred, PDF fallback).

Used by `fetch_sources.py` after `papers ⨝ relevance` is populated. For each
relevant paper, tries the e-print endpoint first (better for downstream parsing —
explicit `\\section{}`, structured `\\cite{}`, clean math, no broken hyphens),
falling back to PDF only when the e-print endpoint returns application/pdf
(PDF-only submissions).

Downloads go through export.arxiv.org (the bulk-data subdomain) and follow
the published polite-use schedule: bursts of 4 requests per second with a
1-second sleep between bursts.

For streaming the offline Kaggle metadata dump, see `metadata_dump`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_rag.corpus.schemas import Paper

DOWNLOAD_HOST = "export.arxiv.org"
BURST_SIZE = 4
BURST_SLEEP_SEC = 1.0
PDF_MAGIC = b"%PDF"
GZIP_MAGIC = b"\x1f\x8b"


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


class FetchSourcesResult(NamedTuple):
    eprints_downloaded: int
    eprints_skipped: int
    pdfs_downloaded: int
    pdfs_skipped: int
    failures: list[tuple[str, str]]


async def download_sources(
    papers: Sequence[Paper],
    eprint_dir: Path,
    pdf_dir: Path,
    burst_size: int = BURST_SIZE,
    burst_sleep: float = BURST_SLEEP_SEC,
    progress_every: int = 100,
) -> FetchSourcesResult:
    """Download a source document per paper: LaTeX e-print preferred, PDF on fallback.

    Two passes, each independently respecting the polite-use burst schedule:
      1. Try `download_eprint` for every paper. Most succeed; the rest are
         usually PDF-only submissions (the e-print endpoint returns
         application/pdf, which is rejected by `download_eprint`).
      2. For the pass-1 failures only, try `download_pdf`.

    A paper appears in `failures` only if both passes failed.
    """
    eprints_downloaded, eprints_skipped, eprint_failures = await _download_batched(
        papers, eprint_dir, download_eprint, burst_size, burst_sleep, progress_every
    )
    if not eprint_failures:
        return FetchSourcesResult(
            eprints_downloaded, eprints_skipped, 0, 0, []
        )

    failed_ids = {arxiv_id for arxiv_id, _ in eprint_failures}
    fallback_papers = [p for p in papers if p.arxiv_id in failed_ids]
    print(
        f"e-print pass: {len(fallback_papers)} failed; "
        f"falling back to PDF for those",
        flush=True,
    )
    pdfs_downloaded, pdfs_skipped, pdf_failures = await _download_batched(
        fallback_papers, pdf_dir, download_pdf, burst_size, burst_sleep, progress_every
    )
    return FetchSourcesResult(
        eprints_downloaded, eprints_skipped, pdfs_downloaded, pdfs_skipped, pdf_failures
    )
