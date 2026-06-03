"""End-to-end eval runner.

For a suite:
    1. Load EvalQuestions.
    2. For each question, run the agent → ResearchReport.
       Persist full transcript (messages, tool calls, retrieved chunks) for
       reproducibility under eval/results/<run_id>/transcripts/<q_id>.json.
    3. Compute retrieval metrics (on intermediate search_papers calls).
    4. Compute faithfulness for each report.
    5. Compute calibration over all claims.
    6. Write aggregate eval/results/<run_id>/summary.json and a
       markdown summary under eval/results/<run_id>/REPORT.md.

The run is reproducible: <run_id> includes the model id, embed model id,
and a git sha so different runs can be compared cleanly.
"""

from __future__ import annotations


def run_suite(suite: str) -> str:
    """Run a suite end-to-end. Returns the run_id (also the results dir name)."""
    raise NotImplementedError
