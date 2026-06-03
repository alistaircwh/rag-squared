"""Parse a paper's bibliography into structured `Reference` records.

For LaTeX source we prefer `.bib` (canonical, structured) over `.bbl`
(typeset, regex-only). For GROBID we parse TEI `<biblStruct>` blocks
in `grobid_parser` directly — this module only handles file-based bib data.

Parsing is best-effort: on any failure, store the raw entry text and
leave structured fields null. Downstream code must tolerate missing
authors/year/venue, since real-world `.bbl` files include exotic bibstyles
(ACM, IEEEtran, anthology) that no single regex covers.
"""

from __future__ import annotations

import re
from pathlib import Path

import bibtexparser

from research_rag.corpus.schemas import Reference

_ARXIV_RE = re.compile(r"arXiv[:\s]*([0-9]{4}\.[0-9]{4,5})", re.IGNORECASE)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}")


def parse_bib_file(paper_id: str, bib_path: Path) -> list[Reference]:
    """Parse a BibTeX `.bib` file into `Reference` records."""
    try:
        text = bib_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_bib_string(paper_id, text)


def parse_bib_string(paper_id: str, text: str) -> list[Reference]:
    try:
        library = bibtexparser.parse_string(text)
    except Exception:
        return []
    out: list[Reference] = []
    for entry in library.entries:
        fields = {k: v.value for k, v in entry.fields_dict.items()}
        title = _clean(fields.get("title"))
        authors = _split_authors(fields.get("author"))
        year = _to_int(fields.get("year"))
        venue = _clean(
            fields.get("journal")
            or fields.get("booktitle")
            or fields.get("publisher")
        )
        doi = _clean(fields.get("doi"))
        raw_arxiv = fields.get("eprint") or fields.get("archiveprefix")
        ref_arxiv = _extract_arxiv(raw_arxiv) or _extract_arxiv(title)
        out.append(
            Reference(
                paper_id=paper_id,
                cite_key=entry.key,
                raw=_render_entry(entry.key, fields),
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                doi=doi,
                arxiv_id=ref_arxiv,
            )
        )
    return out


def parse_bbl_file(paper_id: str, bbl_path: Path) -> list[Reference]:
    """Parse a typeset `.bbl` bibliography (LaTeX output of bibtex).

    Best-effort regex split on `\\bibitem{key}` — fields are extracted
    heuristically from the entry text. On failure, the entry's raw text is
    preserved with structured fields null.
    """
    try:
        text = bbl_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_bbl_string(paper_id, text)


def parse_bbl_string(paper_id: str, text: str) -> list[Reference]:
    matches = list(_BIBITEM_RE.finditer(text))
    if not matches:
        return []
    out: list[Reference] = []
    for i, m in enumerate(matches):
        key = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        body_clean = _strip_latex(body)
        out.append(
            Reference(
                paper_id=paper_id,
                cite_key=key,
                raw=body,
                title=None,
                authors=[],
                year=_extract_year(body_clean),
                venue=None,
                doi=_extract_doi(body_clean),
                arxiv_id=_extract_arxiv(body_clean),
            )
        )
    return out


def _split_authors(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [_clean(part) or "" for part in raw.split(" and ")]


def _to_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = _YEAR_RE.search(raw)
    return int(m.group(0)) if m else None


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    s = value.replace("{", "").replace("}", "").strip()
    s = " ".join(s.split())
    return s or None


def _render_entry(key: str, fields: dict[str, str]) -> str:
    parts = [f"  {k} = {{{v}}}" for k, v in fields.items()]
    return "@misc{" + key + ",\n" + ",\n".join(parts) + "\n}"


def _strip_latex(text: str) -> str:
    text = re.sub(r"\\newblock", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = text.replace("{", "").replace("}", "")
    return " ".join(text.split())


def _extract_year(text: str) -> int | None:
    m = _YEAR_RE.search(text)
    return int(m.group(0)) if m else None


def _extract_doi(text: str) -> str | None:
    m = _DOI_RE.search(text)
    return m.group(0) if m else None


def _extract_arxiv(text: str | None) -> str | None:
    if not text:
        return None
    m = _ARXIV_RE.search(text)
    return m.group(1) if m else None
