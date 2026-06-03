"""Eval question loading.

Format under eval/questions/<suite>.jsonl:
    {"id": "q001",
     "question": "How does ...",
     "expected_papers": ["2310.11511", "2305.14283"],   # optional gold set
     "expected_claims": [                                 # optional gold claims
        {"text": "...", "supporting_papers": ["..."]}
     ],
     "tags": ["retrieval", "reranking"]}
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class GoldClaim(BaseModel):
    text: str
    supporting_papers: list[str]


class EvalQuestion(BaseModel):
    id: str
    question: str
    expected_papers: list[str] = []
    expected_claims: list[GoldClaim] = []
    tags: list[str] = []


def load_suite(suite: str) -> list[EvalQuestion]:
    raise NotImplementedError


def list_suites(dir_: Path) -> list[str]:
    raise NotImplementedError
