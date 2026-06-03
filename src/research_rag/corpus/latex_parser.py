r"""Parse an arXiv e-print (LaTeX source) into sections + references via pandoc.

Pipeline:
    tar.gz → extract to tempdir → find root .tex → pandoc -t json →
    walk AST blocks → emit `list[Section]` + `list[Reference]`.

Why pandoc, not a LaTeX-native parser: pandoc already handles the macro
soup (`\input`, `\cite`, `\section`, `\subsection`, math, figures) and
emits a typed JSON AST with explicit `Header`, `Cite`, `Math` nodes —
exactly the structure we need for citation-faithfulness grounding.

Section rules are enforced here AND in `grobid_parser` so the chunker
sees one shape regardless of source. See module docstring of
`citation_markers` for the marker format.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from research_rag.config import settings
from research_rag.corpus.citation_markers import format_marker, format_markers
from research_rag.corpus.references import parse_bbl_file, parse_bib_file
from research_rag.corpus.schemas import Reference, Section

PANDOC_TIMEOUT_SEC = 120

_DROP_HEADINGS = {
    "abstract",
    "references",
    "bibliography",
    "acknowledgments",
    "acknowledgements",
    "acknowledgement",
    "acknowledgment",
}


class LatexParseError(Exception):
    """Raised when the LaTeX source can't be parsed into sections."""


def parse_eprint(paper_id: str, tarball: Path) -> tuple[list[Section], list[Reference]]:
    """Parse one arXiv e-print tarball. Returns (sections, references)."""
    with tempfile.TemporaryDirectory() as tmp:
        extract_dir = Path(tmp)
        _extract(tarball, extract_dir)
        root = _find_root_tex(extract_dir)
        ast = _run_pandoc(root, extract_dir)
        sections = _walk_blocks(paper_id, ast.get("blocks", []))
        refs = _load_references(paper_id, extract_dir)
    return sections, refs


def _extract(tarball: Path, dest: Path) -> None:
    """Extract a tarball; fall back to gzip-stream-as-single-tex for arXiv's
    rare one-file submissions."""
    try:
        with tarfile.open(tarball, "r:gz") as tar:
            tar.extractall(dest, filter="data")
        return
    except tarfile.TarError:
        pass
    with gzip.open(tarball, "rb") as f:
        body = f.read()
    (dest / "main.tex").write_bytes(body)


def _find_root_tex(extract_dir: Path) -> Path:
    candidates = list(extract_dir.rglob("*.tex"))
    if not candidates:
        raise LatexParseError(f"no .tex files in {extract_dir}")
    rooted = [
        p
        for p in candidates
        if r"\documentclass" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    if len(rooted) == 1:
        return rooted[0]
    if len(rooted) > 1:
        return max(rooted, key=lambda p: p.stat().st_size)
    if len(candidates) == 1:
        return candidates[0]
    raise LatexParseError(
        f"could not identify root .tex among {len(candidates)} candidates in {extract_dir}"
    )


def _run_pandoc(root_tex: Path, extract_dir: Path) -> dict:
    proc = subprocess.run(
        [
            settings.pandoc_bin,
            "-f",
            "latex",
            "-t",
            "json",
            "--resource-path",
            str(extract_dir),
            str(root_tex),
        ],
        cwd=str(extract_dir),
        capture_output=True,
        check=False,
        timeout=PANDOC_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")[:500]
        raise LatexParseError(f"pandoc failed (rc={proc.returncode}): {stderr}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise LatexParseError(f"pandoc produced non-JSON output: {e}") from e


def _walk_blocks(paper_id: str, blocks: list[dict]) -> list[Section]:
    """Convert the pandoc block list into a list of Section records.

    Level-1 `Header` blocks open a new section. Lower-level headings fold
    in as `**Heading**` bold lines. Abstract / References / Acknowledgments
    sections are dropped — the abstract is already on `Paper`, references
    are persisted separately.
    """
    sections: list[tuple[str, list[str]]] = []  # (heading, buffer)
    current_heading: str | None = None
    current_buffer: list[str] = []

    def flush() -> None:
        nonlocal current_heading, current_buffer
        if current_heading is not None:
            sections.append((current_heading, current_buffer))
        current_heading = None
        current_buffer = []

    for block in blocks:
        btype = block.get("t")
        if btype == "Header":
            level, _attr, inlines = block["c"]
            heading = _inlines_to_text(inlines).strip()
            if level == 1:
                flush()
                current_heading = heading
            else:
                if current_heading is not None and heading:
                    current_buffer.append(f"**{heading}**")
        else:
            text = _block_to_text(block)
            if text and current_heading is not None:
                current_buffer.append(text)

    flush()

    out: list[Section] = []
    idx = 0
    for heading, buf in sections:
        if heading.strip().lower() in _DROP_HEADINGS:
            continue
        body = "\n\n".join(s for s in buf if s.strip())
        if not body.strip():
            continue
        out.append(Section(paper_id=paper_id, index=idx, heading=heading, text=body))
        idx += 1
    return out


def _block_to_text(block: dict) -> str:
    """Render one block-level pandoc node to plain text + citation markers."""
    btype = block.get("t")
    c = block.get("c")
    if btype in {"Para", "Plain"}:
        return _inlines_to_text(c)
    if btype == "BlockQuote":
        return "\n\n".join(_block_to_text(b) for b in c)
    if btype == "BulletList":
        items = ["- " + "\n\n".join(_block_to_text(b) for b in item) for item in c]
        return "\n".join(items)
    if btype == "OrderedList":
        _, items = c[0], c[1]
        rendered = ["1. " + "\n\n".join(_block_to_text(b) for b in item) for item in items]
        return "\n".join(rendered)
    if btype == "DefinitionList":
        out = []
        for term, defs in c:
            term_txt = _inlines_to_text(term)
            def_txt = "\n".join(
                "\n\n".join(_block_to_text(b) for b in d) for d in defs
            )
            out.append(f"{term_txt}: {def_txt}")
        return "\n".join(out)
    if btype == "CodeBlock":
        _, code = c[0], c[1]
        return code
    if btype == "RawBlock":
        return ""
    if btype == "Figure":
        # `c` = [attr, caption, body]
        caption = _inlines_to_text(c[1][1]) if len(c) >= 2 else ""
        return f"[FIGURE: {caption}]" if caption else "[FIGURE]"
    if btype == "Table":
        # pandoc Table is complex; just emit a placeholder with its caption
        caption = ""
        try:
            cap_inlines = c[1][1]
            caption = _inlines_to_text(cap_inlines)
        except (IndexError, KeyError, TypeError):
            pass
        return f"[TABLE: {caption}]" if caption else "[TABLE]"
    if btype == "Div":
        _, inner = c[0], c[1]
        return "\n\n".join(_block_to_text(b) for b in inner)
    if btype == "LineBlock":
        return "\n".join(_inlines_to_text(line) for line in c)
    if btype == "HorizontalRule":
        return ""
    if btype == "Null":
        return ""
    return ""


def _inlines_to_text(inlines: list[dict]) -> str:
    out: list[str] = []
    for inline in inlines:
        out.append(_inline_to_text(inline))
    return "".join(out)


def _inline_to_text(inline: dict) -> str:
    itype = inline.get("t")
    c = inline.get("c")
    if itype == "Str":
        return c
    if itype == "Space":
        return " "
    if itype == "SoftBreak":
        return " "
    if itype == "LineBreak":
        return "\n"
    if itype in {"Emph", "Strong", "Underline", "Strikeout", "Subscript", "Superscript",
                  "SmallCaps"}:
        return _inlines_to_text(c)
    if itype == "Quoted":
        _, inner = c[0], c[1]
        return '"' + _inlines_to_text(inner) + '"'
    if itype == "Cite":
        citations, _inner = c[0], c[1]
        keys = [cit.get("citationId", "") for cit in citations if cit.get("citationId")]
        return format_markers(keys) if len(keys) > 1 else (
            format_marker(keys[0]) if keys else ""
        )
    if itype == "Code":
        _, code = c[0], c[1]
        return code
    if itype == "Math":
        # c = [{"t": "InlineMath"|"DisplayMath"}, "<tex>"]
        _, tex = c[0], c[1]
        return f"${tex}$"
    if itype == "RawInline":
        return ""
    if itype == "Link":
        _, inner, _target = c[0], c[1], c[2]
        return _inlines_to_text(inner)
    if itype == "Image":
        return ""
    if itype == "Note":
        return ""
    if itype == "Span":
        _, inner = c[0], c[1]
        return _inlines_to_text(inner)
    return ""


def _load_references(paper_id: str, extract_dir: Path) -> list[Reference]:
    """Prefer `.bib` over `.bbl`; merge when both exist (bib keys win)."""
    bib_files = list(extract_dir.rglob("*.bib"))
    bbl_files = list(extract_dir.rglob("*.bbl"))
    refs_by_key: dict[str, Reference] = {}
    for bbl in bbl_files:
        for r in parse_bbl_file(paper_id, bbl):
            refs_by_key.setdefault(r.cite_key, r)
    for bib in bib_files:
        for r in parse_bib_file(paper_id, bib):
            refs_by_key[r.cite_key] = r
    return list(refs_by_key.values())
