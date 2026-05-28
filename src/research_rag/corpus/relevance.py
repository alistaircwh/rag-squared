"""LLM classifier: assign a `Relevance` label + grounded reason to a `Paper`.

Runs after `filters.matches` has narrowed the corpus to plausibly-RAG papers.
The cheap regex pre-filter is high-recall / low-precision; this stage is the
precision gate that decides what we actually retrieve from.

The model is forced (via `tool_choice`) to call `classify_paper`, which
returns a {reason, label} object. The `reason` must paraphrase or quote a
specific phrase from the abstract — that's the tool description's contract,
and it both improves classification quality (the model has to ground its
decision) and gives us an auditable trail in the `relevance` table.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, NamedTuple

from anthropic import Anthropic, APIError, AsyncAnthropic
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_rag.config import settings
from research_rag.corpus.schemas import Paper, Relevance
from research_rag.indexing.metadata_store import MetadataStore


class Classification(NamedTuple):
    label: Relevance
    reason: str


SYSTEM = """You are a careful paper classifier.

Task: classify each paper's relationship to retrieval-augmented generation (RAG).

Labels:
- "primary" if RAG/retrieval-augmented methods are the paper's main contribution
- "applied" if the paper uses RAG as a tool for some other primary contribution
- "related" if RAG is discussed but is not the focus (e.g., only in related work)
- "unrelated" if the paper has no real connection to retrieval-augmented generation

<examples>
<example>
Title: A Survey on Retrieval-Augmented Text Generation
Abstract: Recently, retrieval-augmented text generation attracted increasing attention. We review representative methods covering retrieval components, generation components, and training strategies, and discuss applications across knowledge-intensive NLP tasks.
reason: "Reviews 'representative methods covering retrieval components, generation components, and training strategies' — RAG itself is the entire subject of the survey."
label: primary
</example>

<example>
Title: Improving Clinical Note Summarization with Retrieved Patient Histories
Abstract: We present a system for summarizing physician notes that augments a base LLM with relevant retrieved patient history from the same patient's prior visits. We evaluate on MIMIC-III and show substantial gains in factual accuracy of summaries.
reason: "Contribution is a 'system for summarizing physician notes'; retrieval-augmented generation is described as the means, not what is being studied."
label: applied
</example>

<example>
Title: HiMA: A Fast and Scalable History-based Memory Access Engine for Differentiable Neural Computer
Abstract: Memory-augmented neural networks (MANNs) provide better inference with the help of an external memory. The recently developed differentiable neural computer (DNC) is a MANN that uses a content-addressable memory matrix...
reason: "The 'external memory' is a content-addressable matrix inside a differentiable neural computer (DNC) — a neural architecture, not retrieval over a document corpus."
label: related
</example>

<example>
Title: SleepPPG-Net: a deep learning algorithm for robust sleep staging from continuous photoplethysmography
Abstract: Sleep staging is an essential component in the diagnosis of sleep disorders and management of sleep health. We propose a deep learning algorithm trained on the SHHS database...
reason: "A 'deep learning algorithm' for sleep staging from photoplethysmography signals — no retrieval and no text generation involved."
label: unrelated
</example>
</examples>

Use the `classify_paper` tool to record your classification."""

USER_TEMPLATE = """Title: {title}
Abstract: {abstract}"""

CLASSIFY_TOOL: dict[str, Any] = {
    "name": "classify_paper",
    "description": (
        "Classify the paper's relationship to retrieval-augmented generation "
        "(RAG) and record a one-sentence justification grounded in the abstract."
    ),
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reason": {
                "type": "string",
                "maxLength": 280,
                "description": (
                    "A single sentence quoting or paraphrasing a specific phrase "
                    "from the abstract that determines the label. Avoid generic "
                    "statements like 'this paper is about RAG' — point to specific words."
                ),
            },
            "label": {
                "type": "string",
                "enum": ["primary", "applied", "related", "unrelated"],
                "description": (
                    "primary: RAG/retrieval-augmented methods are the paper's main contribution. "
                    "applied: the paper uses RAG as a tool for some other primary contribution. "
                    "related: touches retrieval or knowledge but RAG is not the focus "
                    "(knowledge-grounded dialogue, neural memory, ODQA without retrieval). "
                    "unrelated: no meaningful connection to retrieval-augmented generation."
                ),
            },
        },
        "required": ["reason", "label"],
    },
}

# Cache the static system block + tool definition. They're identical across
# the ~6k per-paper calls, so they're the natural prefix to cache. The cache
# breakpoint goes on the tools block (the last cached element); the system
# block is implicitly cached because it's before the breakpoint.
# NOTE: prompt caching needs the cached prefix to clear a per-model minimum —
# 2048 tokens for Haiku, 1024 for Sonnet/Opus. Our prefix is ~800 tokens, so
# on Haiku the marker is parsed but the cache won't actually activate. To
# realize the savings either expand examples to clear the threshold or use
# the Message Batches API (50% off, no minimum).
_SYSTEM_BLOCKS = [{"type": "text", "text": SYSTEM}]
_TOOLS = [{**CLASSIFY_TOOL, "cache_control": {"type": "ephemeral"}}]
_TOOL_CHOICE = {"type": "tool", "name": CLASSIFY_TOOL["name"]}


def _arxiv_to_custom_id(arxiv_id: str) -> str:
    """Map an arXiv id to a Batches API `custom_id`.

    The API restricts custom_id to `[a-zA-Z0-9_-]{1,64}`, but new-style
    arXiv ids contain a dot (`2201.00136`). Substituting `.` with `_` is
    invertible because arXiv ids never themselves contain an underscore.
    """
    return arxiv_id.replace(".", "_")


def _custom_id_to_arxiv(custom_id: str) -> str:
    return custom_id.replace("_", ".")

_client: Anthropic | None = None
_aclient: AsyncAnthropic | None = None


def _get_client() -> Anthropic:
    """Lazy-init a module-level Anthropic client so tests can patch before first use."""
    global _client
    if _client is None:
        _client = Anthropic(api_key=settings.anthropic_api_key)
    return _client


def _get_aclient() -> AsyncAnthropic:
    """Async sibling of `_get_client`, used by `classify_batch`."""
    global _aclient
    if _aclient is None:
        _aclient = AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _aclient


def build_prompt(paper: Paper) -> str:
    """Render the per-paper user message. The static rules + examples live in SYSTEM."""
    return USER_TEMPLATE.format(title=paper.title, abstract=paper.abstract)


def _extract_classification(response: Any, paper_id: str) -> Classification:
    """Pull the `classify_paper` tool call out of the response.

    `tool_choice` forces the model to invoke the tool, so a missing tool_use
    block means the contract is broken (model returned plain text, or hit an
    unrelated tool) — raise rather than guess.
    """
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == CLASSIFY_TOOL["name"]:
            return Classification(
                label=Relevance(block.input["label"]),
                reason=block.input["reason"],
            )
    raise ValueError(
        f"Classifier did not produce a `{CLASSIFY_TOOL['name']}` tool call for "
        f"{paper_id!r}; got {response.content!r}"
    )


@retry(
    retry=retry_if_exception_type(APIError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=10),
    reraise=True,
)
def classify(paper: Paper) -> Classification:
    """Sync: classify one paper. Returns (label, reason)."""
    response = _get_client().messages.create(
        model=settings.anthropic_classifier_model,
        max_tokens=200,
        system=_SYSTEM_BLOCKS,
        tools=_TOOLS,
        tool_choice=_TOOL_CHOICE,
        messages=[{"role": "user", "content": build_prompt(paper)}],
    )
    return _extract_classification(response, paper.arxiv_id)


@retry(
    retry=retry_if_exception_type(APIError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=10),
    reraise=True,
)
async def aclassify(paper: Paper) -> Classification:
    """Async: classify one paper. Used by `classify_batch` for concurrency."""
    response = await _get_aclient().messages.create(
        model=settings.anthropic_classifier_model,
        max_tokens=200,
        system=_SYSTEM_BLOCKS,
        tools=_TOOLS,
        tool_choice=_TOOL_CHOICE,
        messages=[{"role": "user", "content": build_prompt(paper)}],
    )
    return _extract_classification(response, paper.arxiv_id)


async def classify_batch(
    papers: Iterable[Paper],
    store: MetadataStore,
    concurrency: int = 5,
) -> None:
    """Classify `papers` concurrently and persist each label + reason as it lands.

    Crash recovery: the `relevance` table is the resume log — papers whose
    label is already stored are skipped, so re-invoking with the same inputs
    after a crash continues where the previous run stopped. Worst-case loss
    on crash is the in-flight set (≤ `concurrency` papers), since each label
    is committed before the next paper proceeds.

    Failure mode: aborts on the first unrecoverable error (missing tool call
    or exhausted retries) via TaskGroup, which cancels siblings. Better to
    halt and inspect than burn budget on a broken prompt across thousands of
    calls.
    """
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def _one(paper: Paper) -> None:
        nonlocal done
        if store.has_relevance(paper.arxiv_id):
            done += 1
            return
        async with sem:
            result = await aclassify(paper)
        store.set_relevance(paper.arxiv_id, result.label, result.reason)
        done += 1
        if done % 100 == 0:
            print(f"classified {done}", flush=True)

    async with asyncio.TaskGroup() as tg:
        for paper in papers:
            tg.create_task(_one(paper))


async def classify_batch_via_api(
    papers: Iterable[Paper],
    store: MetadataStore,
    poll_interval: float = 30.0,
) -> None:
    """Classify `papers` via Anthropic's Message Batches API (50% off, async).

    Best fit for the full ~6k corpus: submit once, poll, persist labels +
    reasons as results stream in. Trade-off: completion is "within 24h" —
    usually a few minutes for a small batch, but no latency SLA. For
    interactive use prefer `classify` or `aclassify`.

    Crash recovery: the batch ID is written to a sidecar file the moment the
    API accepts it. On restart the in-flight batch is resumed (we poll the
    saved ID instead of submitting again), so the worst case on crash is some
    duplicate polling — never duplicate billing. Combined with the `relevance`
    resume log, an invocation after completion just no-ops.

    Resume semantics: a resumed run processes only the originally-submitted
    papers. New papers added between submission and resume are picked up by
    re-invoking after the in-flight batch finishes.

    Failure mode: bad per-request results (errored / canceled / expired /
    missing tool call) are logged and skipped; successful ones are persisted.
    Aborts only if every result failed — that signals a broken prompt or
    model contract.
    """
    aclient = _get_aclient()
    batch_id_file = settings.metadata_dir / "in_flight_classification_batch.txt"

    if batch_id_file.exists():
        batch_id = batch_id_file.read_text().strip()
        print(f"resuming in-flight batch {batch_id}", flush=True)
    else:
        todo = [p for p in papers if not store.has_relevance(p.arxiv_id)]
        if not todo:
            print("nothing to classify", flush=True)
            return
        print(f"submitting batch of {len(todo)} papers", flush=True)
        batch = await aclient.messages.batches.create(
            requests=[
                {
                    "custom_id": _arxiv_to_custom_id(p.arxiv_id),
                    "params": {
                        "model": settings.anthropic_classifier_model,
                        "max_tokens": 200,
                        "system": _SYSTEM_BLOCKS,
                        "tools": _TOOLS,
                        "tool_choice": _TOOL_CHOICE,
                        "messages": [{"role": "user", "content": build_prompt(p)}],
                    },
                }
                for p in todo
            ]
        )
        batch_id_file.parent.mkdir(parents=True, exist_ok=True)
        batch_id_file.write_text(batch.id)
        batch_id = batch.id
        print(f"batch {batch_id} submitted", flush=True)

    while True:
        batch = await aclient.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        c = batch.request_counts
        print(
            f"batch {batch_id}: {c.succeeded} ok, {c.processing} in flight, "
            f"{c.errored} errored",
            flush=True,
        )
        await asyncio.sleep(poll_interval)

    ok = 0
    failed = 0
    async for r in await aclient.messages.batches.results(batch_id):
        arxiv_id = _custom_id_to_arxiv(r.custom_id)
        if r.result.type != "succeeded":
            print(f"  {arxiv_id}: {r.result.type}", flush=True)
            failed += 1
            continue
        try:
            result = _extract_classification(r.result.message, arxiv_id)
        except (ValueError, KeyError) as e:
            print(f"  extract failure for {arxiv_id}: {e}", flush=True)
            failed += 1
            continue
        store.set_relevance(arxiv_id, result.label, result.reason)
        ok += 1

    batch_id_file.unlink(missing_ok=True)
    print(f"batch {batch_id} done: {ok} classified, {failed} failed", flush=True)
    if ok == 0 and failed > 0:
        raise RuntimeError(
            f"All {failed} batch results failed — prompt or model contract is broken."
        )
