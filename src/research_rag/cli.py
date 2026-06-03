"""CLI entry points.

Subcommands:
    fetch-corpus   download arXiv metadata and PDFs
    parse-pdfs     extract text from downloaded PDFs
    build-index    chunk, embed, and index the corpus
    ask            run the agent against a single question
    eval           run the evaluation suite
"""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(add_completion=False, help="ResearchRAG CLI")
console = Console()


@app.command("fetch-corpus")
def fetch_corpus() -> None:
    """Download arXiv metadata + PDFs into data/raw/."""
    raise NotImplementedError("Wire up corpus.source_downloader.download_sources()")


@app.command("parse-pdfs")
def parse_pdfs() -> None:
    """Parse downloaded PDFs into normalized text under data/processed/."""
    raise NotImplementedError("Wire up corpus.parse_router.parse_all()")


@app.command("build-index")
def build_index() -> None:
    """Chunk processed text, embed via Voyage, write FAISS + sqlite."""
    raise NotImplementedError("Wire up indexing.builder.build()")


@app.command("ask")
def ask(question: str = typer.Argument(..., help="Research question")) -> None:
    """Run the agent end-to-end on a single question and print the report."""
    raise NotImplementedError("Wire up agent.orchestrator.answer(question)")


@app.command("eval")
def eval_(
    suite: str = typer.Option("default", help="Eval suite name under eval/questions/"),
) -> None:
    """Run the evaluation suite and write results under eval/results/."""
    raise NotImplementedError("Wire up evaluation.runner.run_suite(suite)")


if __name__ == "__main__":
    app()
