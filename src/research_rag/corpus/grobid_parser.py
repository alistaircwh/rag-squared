"""Parse a PDF into sections + references via a running GROBID server.

Used as the ~5% fallback for papers with no LaTeX e-print on arXiv. The
output contract matches `latex_parser.parse_eprint` exactly so the chunker
and downstream pipeline don't know or care which backend produced a
given paper's `.sections.jsonl`.

Caller responsibilities:
- Start a GROBID container before calling this module:
    docker run --rm -d -p 8070:8070 --name grobid lfoppiano/grobid:0.8.0
- Use `is_alive()` for the orchestrator startup probe.

The TEI walk mirrors the LaTeX path's section rules: drop abstract,
references, and acknowledgments; fold sub-headings into bold lines;
emit `[[CITE:...]]` markers inline; render formulas as `$...$`.
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
from lxml import etree

from research_rag.corpus.citation_markers import format_marker
from research_rag.corpus.schemas import Reference, Section

GROBID_TIMEOUT_SEC = 300

_TEI_NS = "http://www.tei-c.org/ns/1.0"
_NSMAP = {"tei": _TEI_NS}
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

_DROP_HEADINGS = {
    "abstract",
    "references",
    "bibliography",
    "acknowledgments",
    "acknowledgements",
    "acknowledgement",
    "acknowledgment",
}

_HEAD_NUMBER_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+|[A-Z]\.\s+)")


def is_alive(grobid_url: str, timeout: float = 5.0) -> bool:
    try:
        resp = httpx.get(f"{grobid_url.rstrip('/')}/api/isalive", timeout=timeout)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def parse_pdf(
    paper_id: str,
    pdf_path: Path,
    grobid_url: str,
    consolidate_citations: bool = True,
) -> tuple[list[Section], list[Reference]]:
    """POST `pdf_path` to GROBID's processFulltextDocument and parse the TEI.

    `consolidate_citations` enriches refs with CrossRef DOIs; worth the
    latency on real runs, disable in unit tests.
    """
    xml_bytes = _post_pdf(pdf_path, grobid_url, consolidate_citations)
    return parse_tei(paper_id, xml_bytes)


def _post_pdf(pdf_path: Path, grobid_url: str, consolidate: bool) -> bytes:
    with open(pdf_path, "rb") as fh:
        files = {"input": (pdf_path.name, fh, "application/pdf")}
        data = {
            "consolidateCitations": "1" if consolidate else "0",
            "includeRawCitations": "1",
        }
        resp = httpx.post(
            f"{grobid_url.rstrip('/')}/api/processFulltextDocument",
            files=files,
            data=data,
            timeout=GROBID_TIMEOUT_SEC,
        )
    resp.raise_for_status()
    return resp.content


def parse_tei(paper_id: str, xml_bytes: bytes) -> tuple[list[Section], list[Reference]]:
    root = etree.fromstring(xml_bytes)
    refs, ref_id_map = _parse_references(paper_id, root)
    sections = _parse_body(paper_id, root, ref_id_map)
    return sections, refs


def _parse_references(
    paper_id: str, root: etree._Element
) -> tuple[list[Reference], dict[str, str]]:
    """Walk `<listBibl>/<biblStruct>` and build (references, xml_id → cite_key)."""
    refs: list[Reference] = []
    ref_id_map: dict[str, str] = {}
    seen_keys: set[str] = set()
    bibs = root.findall(
        ".//tei:back//tei:listBibl/tei:biblStruct", namespaces=_NSMAP
    )
    for i, bib in enumerate(bibs):
        xml_id = bib.get(_XML_ID, f"b{i}")
        authors = _bib_authors(bib)
        year = _bib_year(bib)
        title = _bib_title(bib)
        venue = _bib_venue(bib)
        doi = _bib_id(bib, "DOI")
        ref_arxiv = _bib_id(bib, "arXiv") or _arxiv_from_text(_text_of(bib))
        cite_key = _synthesize_key(authors, year, i, seen_keys)
        seen_keys.add(cite_key)
        ref_id_map[xml_id] = cite_key
        raw = etree.tostring(bib, encoding="unicode")
        refs.append(
            Reference(
                paper_id=paper_id,
                cite_key=cite_key,
                raw=raw,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                doi=doi,
                arxiv_id=ref_arxiv,
            )
        )
    return refs, ref_id_map


def _parse_body(
    paper_id: str, root: etree._Element, ref_id_map: dict[str, str]
) -> list[Section]:
    divs = root.findall(".//tei:text/tei:body/tei:div", namespaces=_NSMAP)
    out: list[Section] = []
    idx = 0
    for div in divs:
        head_el = div.find("tei:head", namespaces=_NSMAP)
        heading = _strip_head_numbering(_text_of(head_el)) if head_el is not None else ""
        if not heading or heading.strip().lower() in _DROP_HEADINGS:
            continue
        parts: list[str] = []
        seen_first_head = False
        for child in div:
            tag = etree.QName(child.tag).localname
            if tag == "head" and not seen_first_head:
                seen_first_head = True
                continue
            text = _render_block(child, ref_id_map)
            if text.strip():
                parts.append(text)
        body = "\n\n".join(parts)
        if not body.strip():
            continue
        out.append(Section(paper_id=paper_id, index=idx, heading=heading, text=body))
        idx += 1
    return out


def _render_block(el: etree._Element, ref_id_map: dict[str, str]) -> str:
    tag = etree.QName(el.tag).localname
    if tag == "p":
        return _render_inline(el, ref_id_map)
    if tag == "formula":
        return f"${_text_of(el)}$"
    if tag == "figure":
        cap = el.find("tei:figDesc", namespaces=_NSMAP)
        caption = _text_of(cap) if cap is not None else ""
        # GROBID also uses <figure type="table"> for tables
        if el.get("type") == "table":
            return f"[TABLE: {caption}]" if caption else "[TABLE]"
        return f"[FIGURE: {caption}]" if caption else "[FIGURE]"
    if tag == "head":
        sub = _strip_head_numbering(_text_of(el))
        return f"**{sub}**" if sub else ""
    if tag == "div":
        parts = [_render_block(c, ref_id_map) for c in el]
        return "\n\n".join(p for p in parts if p.strip())
    return _text_of(el)


def _render_inline(el: etree._Element, ref_id_map: dict[str, str]) -> str:
    """Render a `<p>` (or similar) preserving inline `<ref>` and `<formula>`."""
    out: list[str] = []
    if el.text:
        out.append(el.text)
    for child in el:
        tag = etree.QName(child.tag).localname
        if tag == "ref" and child.get("type") == "bibr":
            target = (child.get("target") or "").lstrip("#")
            key = ref_id_map.get(target)
            if key:
                out.append(format_marker(key))
            elif child.text:
                out.append(child.text)
        elif tag == "formula":
            out.append(f"${_text_of(child)}$")
        else:
            if child.text:
                out.append(child.text)
            # nested inline elements
            for sub in child:
                out.append(_render_inline_child(sub, ref_id_map))
        if child.tail:
            out.append(child.tail)
    return "".join(out)


def _render_inline_child(el: etree._Element, ref_id_map: dict[str, str]) -> str:
    tag = etree.QName(el.tag).localname
    if tag == "ref" and el.get("type") == "bibr":
        target = (el.get("target") or "").lstrip("#")
        key = ref_id_map.get(target)
        return format_marker(key) if key else (el.text or "")
    if tag == "formula":
        return f"${_text_of(el)}$"
    return _text_of(el)


def _text_of(el: etree._Element | None) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def _bib_authors(bib: etree._Element) -> list[str]:
    out: list[str] = []
    for author in bib.findall(
        ".//tei:analytic/tei:author", namespaces=_NSMAP
    ) or bib.findall(".//tei:monogr/tei:author", namespaces=_NSMAP):
        surname = author.find(".//tei:surname", namespaces=_NSMAP)
        forename = author.find(".//tei:forename", namespaces=_NSMAP)
        parts = [
            _text_of(forename) if forename is not None else "",
            _text_of(surname) if surname is not None else "",
        ]
        name = " ".join(p for p in parts if p)
        if name:
            out.append(name)
    return out


def _bib_year(bib: etree._Element) -> int | None:
    date_el = bib.find(".//tei:imprint/tei:date", namespaces=_NSMAP)
    if date_el is not None:
        when = date_el.get("when") or _text_of(date_el)
        m = re.search(r"(19|20)\d{2}", when)
        if m:
            return int(m.group(0))
    return None


def _bib_title(bib: etree._Element) -> str | None:
    t = bib.find(".//tei:analytic/tei:title", namespaces=_NSMAP)
    if t is None:
        t = bib.find(".//tei:monogr/tei:title", namespaces=_NSMAP)
    text = _text_of(t)
    return text or None


def _bib_venue(bib: etree._Element) -> str | None:
    monogr_title = bib.find(".//tei:monogr/tei:title", namespaces=_NSMAP)
    analytic_title = bib.find(".//tei:analytic/tei:title", namespaces=_NSMAP)
    if monogr_title is not None and analytic_title is not None:
        return _text_of(monogr_title) or None
    publisher = bib.find(".//tei:imprint/tei:publisher", namespaces=_NSMAP)
    return _text_of(publisher) or None


def _bib_id(bib: etree._Element, kind: str) -> str | None:
    for idno in bib.findall(".//tei:idno", namespaces=_NSMAP):
        if (idno.get("type") or "").lower() == kind.lower():
            text = _text_of(idno)
            return text or None
    return None


def _arxiv_from_text(text: str) -> str | None:
    m = re.search(r"(\d{4}\.\d{4,5})", text)
    return m.group(1) if m else None


def _synthesize_key(
    authors: list[str], year: int | None, i: int, seen: set[str]
) -> str:
    surname = ""
    if authors:
        surname = authors[0].split()[-1].lower()
        surname = re.sub(r"[^a-z]", "", surname)
    if surname and year:
        base = f"{surname}{year}"
    elif surname:
        base = surname
    else:
        base = f"bgrobid{i}"
    key = base
    n = 2
    while key in seen:
        key = f"{base}{chr(ord('a') + n - 2)}" if n < 27 else f"{base}_{n}"
        n += 1
    return key


def _strip_head_numbering(text: str) -> str:
    return _HEAD_NUMBER_RE.sub("", text).strip()
