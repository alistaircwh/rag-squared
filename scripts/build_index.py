"""One-shot: build FAISS + sqlite + BM25 indexes from processed corpus."""

from research_rag.indexing.builder import build

if __name__ == "__main__":
    build()
