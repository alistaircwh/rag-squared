"""Anthropic agentic loop.

Flow:
    while True:
        response = client.messages.create(
            model=settings.anthropic_model,
            system=[{"type": "text", "text": SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            tools=ALL_TOOL_SCHEMAS + [finalize_tool],
            messages=conversation,
        )
        if stop_reason == "end_turn":
            break  # model gave up without finalizing — treat as failure
        for block in response.content:
            if block.type == "tool_use":
                if block.name == "finalize_report":
                    return ResearchReport.model_validate(block.input)
                result = handler.handle(block.name, block.input)
                conversation.append(tool_result(block.id, result))

Safeguards:
- Max iterations (e.g. 20) to bound spend.
- Per-tool call timeout.
- If finalize_report payload fails Pydantic validation, push the validation
  error back as a tool_result so the model can fix and resubmit.
- Log the full transcript (messages + tool results) for eval reproducibility.
"""

from __future__ import annotations

from research_rag.synthesis.schemas import ResearchReport

MAX_ITERATIONS = 20


class Orchestrator:
    def __init__(self, client, handler) -> None:  # noqa: ANN001 — wiring TBD
        self.client = client
        self.handler = handler

    def answer(self, question: str) -> ResearchReport:
        """Run the tool-use loop until finalize_report or iteration cap."""
        raise NotImplementedError
