"""SQLite metadata store.

Schema (kept intentionally small — denormalized for read speed):

    papers(arxiv_id PK, title, authors_json, abstract, categories_json,
           published, updated, pdf_url, primary_category, comments)
        — authors_json / categories_json are JSON-serialized lists;
          published / updated are ISO-8601 date strings.

    chunks(rowid INTEGER PK,        -- aligns with FAISS row id
           chunk_id TEXT UNIQUE,    -- stable string id
           paper_id TEXT REFERENCES papers(arxiv_id),
           section_heading TEXT,
           text TEXT,
           char_start INTEGER,
           char_end INTEGER,
           token_count INTEGER,
           source TEXT)             -- 'abstract' | 'body'

    relevance(arxiv_id PK, label, reason, classified_at)  -- LLM labels +
        a grounded one-sentence reason, written per-paper by
        `relevance.classify_batch*`. Doubles as the resume log so a crashed
        classification run can pick up where it left off.

Indexes:
    CREATE INDEX chunks_paper_id ON chunks(paper_id);
    CREATE INDEX papers_primary_category ON papers(primary_category);

The FAISS row id == sqlite chunk rowid is the contract that lets us join
nearest-neighbor results back to chunk text + provenance in one query.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from research_rag.corpus.schemas import Chunk, Paper, Reference, Relevance

_PAPER_COLUMNS = (
    "p.arxiv_id, p.title, p.authors_json, p.abstract, p.categories_json, "
    "p.published, p.updated, p.pdf_url, p.primary_category, p.comments, "
    "r.label"
)

_PAPER_FROM = "FROM papers p LEFT JOIN relevance r ON r.arxiv_id = p.arxiv_id"


def _row_to_paper(row: tuple) -> Paper:
    return Paper(
        arxiv_id=row[0],
        title=row[1],
        authors=json.loads(row[2]),
        abstract=row[3],
        categories=json.loads(row[4]),
        published=date.fromisoformat(row[5]),
        updated=date.fromisoformat(row[6]) if row[6] else None,
        pdf_url=row[7],
        primary_category=row[8],
        comments=row[9],
        relevance=Relevance(row[10]) if row[10] else None,
    )


class MetadataStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.init_schema()

    def init_schema(self) -> None:
        """Create tables + indexes if not present."""
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS relevance (
                arxiv_id      TEXT PRIMARY KEY,
                label         TEXT NOT NULL,
                reason        TEXT NOT NULL,
                classified_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS papers (
                arxiv_id         TEXT PRIMARY KEY,
                title            TEXT NOT NULL,
                authors_json     TEXT NOT NULL,
                abstract         TEXT NOT NULL,
                categories_json  TEXT NOT NULL,
                published        TEXT NOT NULL,
                updated          TEXT,
                pdf_url          TEXT NOT NULL,
                primary_category TEXT NOT NULL,
                comments         TEXT
            );
            CREATE INDEX IF NOT EXISTS papers_primary_category
                ON papers(primary_category);
            CREATE TABLE IF NOT EXISTS references_ (
                paper_id     TEXT NOT NULL,
                cite_key     TEXT NOT NULL,
                title        TEXT,
                authors_json TEXT NOT NULL DEFAULT '[]',
                year         INTEGER,
                venue        TEXT,
                doi          TEXT,
                ref_arxiv_id TEXT,
                raw          TEXT NOT NULL,
                PRIMARY KEY (paper_id, cite_key)
            );
            CREATE INDEX IF NOT EXISTS references_paper_id
                ON references_(paper_id);
            CREATE INDEX IF NOT EXISTS references_doi
                ON references_(doi);
            CREATE INDEX IF NOT EXISTS references_arxiv
                ON references_(ref_arxiv_id);
            """
        )
        self.conn.commit()

    def has_relevance(self, arxiv_id: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM relevance WHERE arxiv_id = ?", (arxiv_id,)
        )
        return cur.fetchone() is not None

    def set_relevance(self, arxiv_id: str, rel: Relevance, reason: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO relevance (arxiv_id, label, reason) "
            "VALUES (?, ?, ?)",
            (arxiv_id, rel.value, reason),
        )
        self.conn.commit()

    def upsert_paper(self, paper: Paper) -> None:
        self.conn.execute(
            """
            INSERT INTO papers (
                arxiv_id, title, authors_json, abstract, categories_json,
                published, updated, pdf_url, primary_category, comments
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                title            = excluded.title,
                authors_json     = excluded.authors_json,
                abstract         = excluded.abstract,
                categories_json  = excluded.categories_json,
                published        = excluded.published,
                updated          = excluded.updated,
                pdf_url          = excluded.pdf_url,
                primary_category = excluded.primary_category,
                comments         = excluded.comments
            """,
            (
                paper.arxiv_id,
                paper.title,
                json.dumps(paper.authors),
                paper.abstract,
                json.dumps(paper.categories),
                paper.published.isoformat(),
                paper.updated.isoformat() if paper.updated else None,
                paper.pdf_url,
                paper.primary_category,
                paper.comments,
            ),
        )
        self.conn.commit()

    def insert_chunks(self, chunks: list[Chunk]) -> list[int]:
        """Insert chunks; return assigned rowids in input order."""
        raise NotImplementedError

    def get_chunks_by_rowid(self, rowids: list[int]) -> list[Chunk]:
        raise NotImplementedError

    def get_paper(self, arxiv_id: str) -> Paper | None:
        row = self.conn.execute(
            f"SELECT {_PAPER_COLUMNS} {_PAPER_FROM} WHERE p.arxiv_id = ?",
            (arxiv_id,),
        ).fetchone()
        return _row_to_paper(row) if row is not None else None

    def iter_papers(self) -> Iterator[Paper]:
        """Stream every row in the `papers` table as `Paper` objects."""
        cur = self.conn.execute(f"SELECT {_PAPER_COLUMNS} {_PAPER_FROM}")
        for row in cur:
            yield _row_to_paper(row)

    def iter_relevant_papers(
        self, labels: tuple[str, ...] = ("primary", "applied")
    ) -> Iterator[Paper]:
        """Stream papers whose LLM `relevance.label` is in `labels`."""
        placeholders = ",".join("?" * len(labels))
        cur = self.conn.execute(
            f"SELECT {_PAPER_COLUMNS} {_PAPER_FROM} "
            f"WHERE r.label IN ({placeholders})",
            labels,
        )
        for row in cur:
            yield _row_to_paper(row)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        raise NotImplementedError

    def upsert_references(self, paper_id: str, refs: list[Reference]) -> None:
        """Replace all references for `paper_id` with `refs` in one transaction.

        Delete-then-insert (rather than upsert) so a re-parse never leaves
        orphaned rows from an older version with different cite_keys.
        """
        with self.conn:
            self.conn.execute(
                "DELETE FROM references_ WHERE paper_id = ?", (paper_id,)
            )
            self.conn.executemany(
                """
                INSERT INTO references_ (
                    paper_id, cite_key, title, authors_json, year,
                    venue, doi, ref_arxiv_id, raw
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.paper_id,
                        r.cite_key,
                        r.title,
                        json.dumps(r.authors),
                        r.year,
                        r.venue,
                        r.doi,
                        r.arxiv_id,
                        r.raw,
                    )
                    for r in refs
                ],
            )

    def has_references(self, paper_id: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM references_ WHERE paper_id = ? LIMIT 1", (paper_id,)
        )
        return cur.fetchone() is not None

    def iter_references(self, paper_id: str) -> Iterator[Reference]:
        cur = self.conn.execute(
            """
            SELECT paper_id, cite_key, title, authors_json, year,
                   venue, doi, ref_arxiv_id, raw
            FROM references_ WHERE paper_id = ?
            """,
            (paper_id,),
        )
        for row in cur:
            yield Reference(
                paper_id=row[0],
                cite_key=row[1],
                title=row[2],
                authors=json.loads(row[3]),
                year=row[4],
                venue=row[5],
                doi=row[6],
                arxiv_id=row[7],
                raw=row[8],
            )
