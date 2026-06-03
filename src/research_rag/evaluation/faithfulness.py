"""Citation faithfulness evaluation.

For every CitedClaim in a ResearchReport:
    1. Verify each `citation.quote` is a verbatim substring of the cited chunk
       (cheap, deterministic — fails fast if the model hallucinates a quote).
    2. LLM-judge entailment: does the union of cited quotes entail the claim?
       Use Claude as the judge with a strict rubric and tool-use output:
           {entailed: bool, reason: str, severity: "ok"|"partial"|"unsupported"}
    3. Aggregate to (a) per-claim faithfulness label and (b) report-level
       faithfulness score = fraction of claims that are "ok".

Why LLM-judge over a fine-tuned NLI model: domain shift. Most NLI models are
trained on news/Wikipedia; arXiv abstracts about retrieval architectures are
out-of-distribution. Claude with a clear rubric is the pragmatic baseline;
we can ablate against a fine-tuned NLI model later.
"""

from __future__ import annotations

from pydantic import BaseModel

from research_rag.synthesis.schemas import CitedClaim, ResearchReport


class ClaimVerdict(BaseModel):
    claim_text: str
    quote_matches: list[bool]  # one per citation; verbatim presence check
    entailed: bool
    severity: str  # 'ok' | 'partial' | 'unsupported'
    judge_reason: str


class FaithfulnessReport(BaseModel):
    report_question: str
    verdicts: list[ClaimVerdict]
    score: float  # fraction of claims with severity == 'ok'


def verify_quote_presence(quote: str, chunk_text: str) -> bool:
    """Loose verbatim check (whitespace-collapsed)."""
    raise NotImplementedError


def judge_entailment(claim: CitedClaim, chunks: dict[str, str]) -> ClaimVerdict:
    """LLM-judge a single claim against its cited chunks."""
    raise NotImplementedError


def evaluate_report(report: ResearchReport, chunks: dict[str, str]) -> FaithfulnessReport:
    """Run faithfulness eval over every claim in a report."""
    raise NotImplementedError
