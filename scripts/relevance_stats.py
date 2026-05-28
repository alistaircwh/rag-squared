"""Print the label distribution in the `relevance` table.

Counts rows in `data/index/metadata.sqlite` — the same DB that
`classify_corpus.py` writes into — so this reflects the current state of
the LLM-classified corpus.

Run via:  uv run python scripts/relevance_stats.py
"""

from __future__ import annotations

import sqlite3

from research_rag.config import settings


def main() -> None:
    conn = sqlite3.connect(settings.sqlite_path)
    rows = conn.execute(
        "SELECT label, COUNT(*) FROM relevance GROUP BY label ORDER BY COUNT(*) DESC"
    ).fetchall()
    total = conn.execute("SELECT COUNT(*) FROM relevance").fetchone()[0]
    if total == 0:
        print(f"relevance table is empty at {settings.sqlite_path}")
        return
    print(f"{settings.sqlite_path}\n")
    print(f"{'label':<10} {'count':>6} {'pct':>7}")
    for label, count in rows:
        print(f"{label:<10} {count:>6} {count / total:>7.2%}")
    print(f"{'total':<10} {total:>6}")


if __name__ == "__main__":
    main()
