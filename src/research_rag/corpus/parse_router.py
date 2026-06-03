"""Orchestrator: route each paper to the LaTeX or GROBID parser, persist output.

Routing:
    - eprint tar.gz exists      → LaTeX path (preferred).
    - LaTeX path raises          → fall back to PDF if available.
    - no eprint, pdf exists      → PDF path.
    - neither                    → FAIL (logged, paper skipped).

Per-paper errors are caught and logged so a handful of pathological
LaTeX sources or oversize PDFs can't abort a 5000-paper run.

Resume contract: a paper is "done" iff
    1. `<id>.sections.jsonl` exists under `settings.processed_dir`, AND
    2. The `references_` table has at least one row for it.

Both must hold so a partial state (sections written, refs DB write
interrupted) is re-processed on the next run rather than silently skipped.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from shutil import which

from research_rag.config import settings
from research_rag.corpus.grobid_parser import is_alive, parse_pdf
from research_rag.corpus.latex_parser import parse_eprint
from research_rag.corpus.schemas import Paper, Reference, Section
from research_rag.indexing.metadata_store import MetadataStore

PROGRESS_EVERY = 100


class PandocMissingError(RuntimeError):
    pass


class GrobidUnreachableError(RuntimeError):
    pass


def check_pandoc() -> None:
    if which(settings.pandoc_bin) is None:
        raise PandocMissingError(
            f"pandoc not found on PATH (looked for '{settings.pandoc_bin}'). "
            "Install with: brew install pandoc"
        )


def check_grobid() -> None:
    if not is_alive(settings.grobid_url):
        raise GrobidUnreachableError(
            f"GROBID not reachable at {settings.grobid_url}. Start it with:\n"
            "  docker run --rm -d -p 8070:8070 --name grobid lfoppiano/grobid:0.8.0"
        )


def parse_paper(arxiv_id: str, store: MetadataStore, force: bool = False) -> bool:
    """Parse one paper end-to-end. Returns True iff this call did the work.

    False means "already done" (resume skip) OR "failed and was logged".
    Distinguishing those would force callers to handle two return shapes;
    instead, failures print a line and are counted by the caller via its
    own bookkeeping.
    """
    out = settings.processed_dir / f"{arxiv_id}.sections.jsonl"
    if not force and out.exists() and store.has_references(arxiv_id):
        return False

    eprint = settings.eprint_dir / f"{arxiv_id}.tar.gz"
    pdf = settings.pdf_dir / f"{arxiv_id}.pdf"

    try:
        sections, refs = _route(arxiv_id, eprint, pdf)
    except Exception as e:
        print(f"  FAIL {arxiv_id}: {type(e).__name__}: {e}", flush=True)
        return False

    _atomic_write_jsonl(out, [s.model_dump() for s in sections])
    store.upsert_references(arxiv_id, refs)
    return True


def _route(
    arxiv_id: str, eprint: Path, pdf: Path
) -> tuple[list[Section], list[Reference]]:
    if eprint.exists():
        try:
            return parse_eprint(arxiv_id, eprint)
        except Exception as e_latex:
            if not pdf.exists():
                raise
            print(
                f"  LaTeX failed for {arxiv_id} ({type(e_latex).__name__}: {e_latex}); "
                f"falling back to PDF",
                flush=True,
            )
            return parse_pdf(arxiv_id, pdf, settings.grobid_url)
    if pdf.exists():
        return parse_pdf(arxiv_id, pdf, settings.grobid_url)
    raise FileNotFoundError(f"no source for {arxiv_id} (no eprint, no pdf)")


def parse_all(
    papers: Sequence[Paper], store: MetadataStore, force: bool = False
) -> tuple[int, int, int]:
    """Parse every paper in `papers`. Returns (done, skipped, failed)."""
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    for i, paper in enumerate(papers, start=1):
        try:
            did_work = parse_paper(paper.arxiv_id, store, force=force)
        except Exception as e:
            print(f"  FAIL {paper.arxiv_id}: {type(e).__name__}: {e}", flush=True)
            failed += 1
            continue
        if did_work:
            out = settings.processed_dir / f"{paper.arxiv_id}.sections.jsonl"
            if out.exists() and store.has_references(paper.arxiv_id):
                done += 1
            else:
                failed += 1
        else:
            # didn't write anything — either resume-skip or a logged failure
            out = settings.processed_dir / f"{paper.arxiv_id}.sections.jsonl"
            if out.exists() and store.has_references(paper.arxiv_id):
                skipped += 1
            else:
                failed += 1
        if i % PROGRESS_EVERY == 0:
            print(
                f"  {i}/{len(papers)}: {done} new, {skipped} skipped, {failed} failed",
                flush=True,
            )
    print(
        f"done: {done} new, {skipped} skipped, {failed} failed "
        f"(total {len(papers)})",
        flush=True,
    )
    return done, skipped, failed


def needs_grobid(papers: Sequence[Paper]) -> bool:
    """True iff any paper lacks an e-print (so the PDF/GROBID path will run)."""
    for p in papers:
        eprint = settings.eprint_dir / f"{p.arxiv_id}.tar.gz"
        pdf = settings.pdf_dir / f"{p.arxiv_id}.pdf"
        if not eprint.exists() and pdf.exists():
            return True
    return False


def _atomic_write_jsonl(target: Path, rows: list[dict]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.rename(target)
