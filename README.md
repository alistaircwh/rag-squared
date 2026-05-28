# ResearchRAG

An agentic research-synthesis system over a corpus of ~2,500 retrieval-augmented generation (RAG) papers from arXiv. Given a research question, it returns a structured synthesis where every claim is grounded in retrieved evidence and tagged with a calibrated confidence label (`strong` / `moderate` / `mixed`).

The project is built on the Anthropic Python SDK directly (no LangChain / LlamaIndex orchestration). It is designed as a portfolio piece around two hard problems:

1. **Citation faithfulness** — every claim in the output must be supported by the cited passages, verified post-hoc by an entailment-style check.
2. **Calibrated uncertainty** — confidence labels must track the empirical accuracy of the underlying claims (measured via reliability diagrams and expected calibration error).

## Architecture

```
question
   │
   ▼
┌──────────────────┐    tools     ┌──────────────────────┐
│  Agent           │ ───────────► │  search_papers       │
│  (Anthropic SDK, │              │  read_chunk          │
│   tool-use loop) │              │  search_by_author    │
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
- **LLM**: Anthropic Claude (via `anthropic` SDK) with prompt caching + structured tool use
- **Embeddings**: Voyage AI (`voyage-3` or `voyage-3-large`)
- **Vector index**: FAISS (dense) + `rank_bm25` (sparse), fused via reciprocal-rank fusion
- **Metadata store**: SQLite (paper metadata + chunk text, joined to FAISS row IDs)
- **PDF parsing**: PyMuPDF
- **Validation**: Pydantic v2

## Project layout

```
src/research_rag/
  corpus/         # arXiv fetch, PDF parsing, chunking
  indexing/       # Voyage embedder, FAISS index, sqlite metadata
  retrieval/      # dense / BM25 / hybrid / rerank
  agent/          # tool definitions, orchestrator loop, prompts
  synthesis/      # claim extraction, confidence labels, output schemas
  evaluation/     # faithfulness, calibration, retrieval metrics
  cli.py          # entry points

data/             # raw PDFs + metadata, processed chunks, index files (gitignored)
eval/             # eval questions and run outputs
scripts/          # one-shot scripts: fetch_corpus, build_index, run_eval
tests/            # unit + integration tests
notebooks/        # exploration only
```

## Getting started

```bash
# install deps
uv sync

# configure secrets
cp .env.example .env
# edit .env: ANTHROPIC_API_KEY=..., VOYAGE_API_KEY=...

# build the corpus and index (long-running)
uv run python -m research_rag.cli fetch-corpus
uv run python -m research_rag.cli build-index

# ask a question
uv run python -m research_rag.cli ask "How does query rewriting affect retrieval recall in RAG?"

# run the eval suite
uv run python -m research_rag.cli eval
```

## Status

Skeleton only. Modules are stubbed with interfaces and TODOs — no working pipeline yet.
