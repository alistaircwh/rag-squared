"""Cheap pre-filter for the Kaggle arXiv metadata dump.

Operates on raw dict rows (not Pydantic `Paper`s) so we can stream millions
of records and drop ~99% before paying validation cost. Surviving rows are
then upgraded to `Paper` objects and sent to the LLM relevance classifier.

Row shape expected (Kaggle dump):
    {
        "id": "2310.11511",
        "title": "...",
        "abstract": "...",
        "categories": "cs.CL cs.LG",   # space-separated string
        "update_date": "2024-03-12",   # ISO date string
        ...
    }
"""

from __future__ import annotations

import re
from email.utils import parsedate_to_datetime
from typing import Any

from research_rag.config import settings

KW_PATTERNS = [
    # Core canonical signals
    r"retrieval[-\s]augment\w*",           # retrieval-augmented, retrieval augmentation
    r"\brag\b",                             # standalone "RAG" (word-boundaried)

    # Alternative phrasings of the same concept
    r"retrieval[-\s]based generat\w*",     # retrieval-based generation/generator/generative
    r"knowledge[-\s]grounded",              # knowledge-grounded generation
    r"retriev\w* and generat\w*",          # "retriever and generator", "retrieval and generation"

    # Application areas where RAG dominates post-2022
    r"open[-\s]domain (?:question|qa)",    # open-domain QA
    r"in[-\s]context retriev\w*",          # in-context retrieval

    # External-source phrasings (REALM/Atlas lineage)
    r"external (?:knowledge|memory|corpus|database)\w*",
    r"non[-\s]parametric memory",
    r"passage retriev\w* for generat\w*",
]
KW_RE = re.compile("|".join(KW_PATTERNS), re.IGNORECASE)


def matches(paper: dict[str, Any]) -> bool:
    """True if a raw Kaggle row clears the category + keyword + year gate.

    Year is the original-submission year (from `versions[0].created`), not
    `update_date` — otherwise a pre-2022 paper with a minor revision in our
    window would slip through.
    """
    cats = set(paper["categories"].split())
    if not cats & set(settings.arxiv_category_list):
        return False
    text = paper["title"] + " " + paper["abstract"]
    if not KW_RE.search(text):
        return False
    year = parsedate_to_datetime(paper["versions"][0]["created"]).year
    return settings.arxiv_year_start <= year <= settings.arxiv_year_end
