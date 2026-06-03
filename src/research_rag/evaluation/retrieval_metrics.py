"""Retrieval quality metrics.

For each EvalQuestion with `expected_papers`, run search_papers and compute:
- recall@k        fraction of expected papers present in top-k
- precision@k     fraction of top-k that are in expected set
- mrr             1 / rank of first expected paper hit
- ndcg@k          standard nDCG with binary relevance

These metrics are computed per-question and aggregated (mean ± 95% bootstrap CI).
Output is written to eval/results/<run_id>/retrieval.json.
"""

from __future__ import annotations


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    raise NotImplementedError


def precision_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    raise NotImplementedError


def mrr(retrieved: list[str], expected: list[str]) -> float:
    raise NotImplementedError


def ndcg_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    raise NotImplementedError
