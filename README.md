# ResearchRAG

> **Status: under active development — not complete.**
> The corpus pipeline (metadata ingest → filter → LLM relevance classification → source download → LaTeX/GROBID parsing) is implemented. Chunking, indexing, retrieval, the agent loop, synthesis, and evaluation are scaffolded with interfaces and docstrings but are not yet wired up. There is no end-to-end `ask` path yet. Treat this README as a description of the intended system, with a clearly-marked progress section below.

An agentic research-synthesis system over a corpus of ~5,300 retrieval-augmented generation (RAG) papers from arXiv (the `primary` + `applied` slice of ~6,100 LLM-classified filter survivors). Given a research question, it will return a structured synthesis where every claim is grounded in retrieved evidence and tagged with a calibrated confidence label (`strong` / `moderate` / `mixed`).

The project is built on the Anthropic Python SDK directly (no LangChain / LlamaIndex orchestration) and centers on two hard problems:

1. **Citation faithfulness** — every claim in the output must be supported by the cited passages, verified post-hoc by an entailment-style check.
2. **Calibrated uncertainty** — confidence labels must track the empirical accuracy of the underlying claims (measured via reliability diagrams and expected calibration error).

## Architecture (target)

```
question
   │
   ▼
┌──────────────────┐    tools     ┌──────────────────────┐
│  Agent           │ ───────────► │  search_papers       │
│  (Anthropic SDK, │              │  read_chunk          │
│   tool-use loop) │              │  get_paper_metadata  │
│                  │ ◄─────────── │  finalize_report     │
└──────────────────┘   evidence   └──────────────────────┘
   │
   ▼
┌──────────────────┐
│  Structured      │  ResearchReport { claims: [CitedClaim {text, citations, confidence}] }
│  synthesis       │
└──────────────────┘
   │
   ▼
┌──────────────────┐
│  Evaluation      │  citation faithfulness · calibration (ECE) · retrieval metrics
└──────────────────┘
```

## Stack

- **Language / runtime**: Python 3.11+, `uv` for env + deps
- **LLM**: Anthropic Claude (via `anthropic` SDK) with prompt caching, structured tool use, and the Batches API for bulk classification
- **Embeddings**: Voyage AI (`voyage-3-large`) *(planned)*
- **Vector index**: FAISS (dense) + BM25 (sparse), fused via reciprocal-rank fusion *(planned)*
- **Metadata store**: SQLite (papers, relevance labels, references; chunks once indexing lands)
- **Source parsing**: pandoc on LaTeX e-prints (preferred — clean section/citation structure); GROBID on PDFs as fallback
- **Validation**: Pydantic v2

## Corpus pipeline

The corpus is built from the [Kaggle arXiv metadata snapshot](https://www.kaggle.com/datasets/Cornell-University/arxiv) (~4.9 GB JSONL), not the arXiv API. A single streaming pass over the dump produces filter survivors; everything downstream reads from SQLite.

```
arxiv-metadata-oai-snapshot.json   (Kaggle, ~4.9 GB)
   │  stream once
   ▼
filters.matches            high-recall regex pre-filter
   │
   ▼
papers table (SQLite)      every survivor persisted
   │
   ▼
relevance classifier       LLM via Anthropic Batches API (50% off)
                           → {primary, applied, related, unrelated}
   │  primary + applied only
   ▼
source_downloader          async fetch: e-print tarball preferred,
                           PDF only when e-print is unavailable
   │
   ▼
parse_router               LaTeX (pandoc)  →  sections + references
                           PDF (GROBID)    →  sections + references   (fallback)
   │
   ▼
data/processed/<arxiv_id>.sections.jsonl
references_ table in SQLite
```

## Project layout

```
src/research_rag/
  corpus/         ✅ metadata dump, filters, relevance classifier,
                     source downloader, latex/grobid parsers, parse router,
                     references, citation markers, schemas
                  🚧 chunker (stub)
  indexing/       ✅ metadata_store (SQLite)
                  🚧 builder, embedder, faiss_index (stubs)
  retrieval/      🚧 dense, bm25, hybrid, reranker (stubs)
  agent/          🚧 tools, orchestrator, prompts (schemas defined; loop stub)
  synthesis/      ✅ schemas (Pydantic)
                  🚧 confidence (stub)
  evaluation/     🚧 faithfulness, calibration, retrieval_metrics, runner (stubs)
  cli.py          🚧 subcommands stubbed; use the scripts/ entry points below

scripts/          one-shot runners for each pipeline stage:
                    populate_papers.py    stream dump → SQLite
                    classify_corpus.py    LLM relevance via Batches API
                    fetch_sources.py      async e-print + PDF download
                    parse_papers.py       LaTeX/GROBID → sections + references
                    build_index.py        (stub)
                    run_eval.py           (stub)

data/             raw sources, processed sections, SQLite, index files (gitignored)
eval/             eval questions and run outputs
tests/            unit + integration tests
```

## Getting started

```bash
# install deps
uv sync

# configure secrets
cp .env.example .env
# edit .env: ANTHROPIC_API_KEY=..., VOYAGE_API_KEY=...

# download the Kaggle arXiv metadata dump into data/metadata/
#   https://www.kaggle.com/datasets/Cornell-University/arxiv
```

Run the corpus pipeline stage-by-stage. Each stage is idempotent and reads its input from SQLite or disk, so re-runs only do new work:

```bash
# 1. stream the dump, persist filter survivors as Paper rows
uv run python scripts/populate_papers.py

# 2. LLM relevance classification (Anthropic Batches API; eventual within 24h)
uv run python scripts/classify_corpus.py

# 3. download e-prints (preferred) with PDF fallback for primary+applied papers
uv run python scripts/fetch_sources.py

# 4. parse LaTeX via pandoc; PDF via GROBID where needed
#    requires:  brew install pandoc
#    requires:  docker run --rm -d -p 8070:8070 lfoppiano/grobid:0.8.0
#               (only if any paper lacks an e-print)
uv run python scripts/parse_papers.py

# 5. chunk + embed + index   (not implemented yet)
uv run python scripts/build_index.py

# 6. ask a question          (not implemented yet)
uv run python -m research_rag.cli ask "How does query rewriting affect retrieval recall in RAG?"

# 7. eval suite              (not implemented yet)
uv run python scripts/run_eval.py
```

## Progress

**Done**
- Streaming ingest of the 4.9 GB Kaggle arXiv dump with high-recall regex filtering.
- SQLite metadata store: papers, relevance labels, references; idempotent upserts; crash-safe resume.
- LLM relevance classifier with tool-forced JSON output and grounded reasons, submitted via the Anthropic Batches API.
- Async source downloader: e-print tarballs preferred, PDF fallback per-paper; polite rate limiting; resume-on-rerun.
- LaTeX parser (pandoc) and GROBID parser, with a router that prefers LaTeX and falls back to PDF on failure.
- Reference extraction into a normalized SQLite table; citation-marker handling for grounding claims back to passages.
- Pydantic schemas for `Paper`, `Section`, `Reference`, `Chunk`, `ResearchReport`, `CitedClaim`.
- Unit tests for schemas, LaTeX parsing, GROBID parsing, citation markers, and calibration math.

**In progress / next**
- Section-aware chunker.
- Voyage embedder + FAISS index + BM25; hybrid retrieval with reciprocal-rank fusion.
- Agent tool-use loop (`search_papers`, `read_chunk`, `get_paper_metadata`, `finalize_report`) with structured-output validation.
- Synthesis: claim extraction and confidence labelling (`strong` / `moderate` / `mixed`).
- Evaluation harness: citation faithfulness (entailment check), calibration (ECE + reliability diagrams), retrieval metrics.
- Wiring CLI subcommands once the underlying modules land.
