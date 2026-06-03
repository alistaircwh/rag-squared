"""Tool definitions exposed to the Claude agent.

Each tool is a pair: (Anthropic tool schema, Python handler). The orchestrator
parses tool_use blocks from the model response, dispatches to the handler,
and feeds back a tool_result block.

Tools:
    search_papers(query, k, filters?)   hybrid retrieval; returns top-k chunks
                                        with chunk_id, paper title, snippet
    read_chunk(chunk_id)                full text of one chunk (when snippet
                                        isn't enough) + neighboring chunks
    get_paper_metadata(arxiv_id)        title, authors, year, abstract
    finalize_report(report)             terminal tool — Claude calls this with
                                        the structured ResearchReport JSON;
                                        orchestrator validates against the
                                        Pydantic schema and ends the loop
"""

from __future__ import annotations

from typing import Any

# Anthropic tool schemas (input_schema is JSON Schema)
SEARCH_PAPERS_TOOL: dict[str, Any] = {
    "name": "search_papers",
    "description": (
        "Hybrid (dense + BM25) search over the RAG paper corpus. "
        "Returns up to k chunks with their chunk_id, parent paper title, "
        "and a short snippet. Call read_chunk to get the full passage."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer", "minimum": 1, "maximum": 25, "default": 10},
            "year_min": {"type": "integer"},
            "year_max": {"type": "integer"},
        },
        "required": ["query"],
    },
}

READ_CHUNK_TOOL: dict[str, Any] = {
    "name": "read_chunk",
    "description": (
        "Return the full text of a chunk by chunk_id, plus the chunk before "
        "and after it in the same paper (for local context)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"chunk_id": {"type": "string"}},
        "required": ["chunk_id"],
    },
}

GET_PAPER_METADATA_TOOL: dict[str, Any] = {
    "name": "get_paper_metadata",
    "description": "Get title, authors, publication year, and abstract for an arxiv_id.",
    "input_schema": {
        "type": "object",
        "properties": {"arxiv_id": {"type": "string"}},
        "required": ["arxiv_id"],
    },
}

# The terminal tool. Its input_schema mirrors ResearchReport so the model is
# forced to produce structured output to end the loop. Filled in by
# synthesis.schemas.build_finalize_tool() at runtime — kept dynamic so the
# schema stays in sync with the Pydantic model.
FINALIZE_REPORT_TOOL_NAME = "finalize_report"


ALL_TOOL_SCHEMAS = [
    SEARCH_PAPERS_TOOL,
    READ_CHUNK_TOOL,
    GET_PAPER_METADATA_TOOL,
    # finalize_report is appended by the orchestrator at runtime
]


class ToolHandler:
    """Dispatches tool_use blocks to the retrieval / metadata stack."""

    def __init__(self, hybrid_retriever, metadata_store) -> None:  # noqa: ANN001 — wiring TBD
        self.retriever = hybrid_retriever
        self.store = metadata_store

    def handle(self, name: str, arguments: dict[str, Any]) -> Any:
        """Return JSON-serializable tool result for the given tool name."""
        raise NotImplementedError

    def search_papers(self, query: str, k: int = 10, **filters: Any) -> Any:
        raise NotImplementedError

    def read_chunk(self, chunk_id: str) -> Any:
        raise NotImplementedError

    def get_paper_metadata(self, arxiv_id: str) -> Any:
        raise NotImplementedError
