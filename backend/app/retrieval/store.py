"""The chunk store: one SQLite file holds chunks, metadata, a full-text index and vectors.

* Keyword search: SQLite's built-in FTS5 extension, ranked with its bm25() function.
* Vector search: embeddings are stored as float32 blobs; on open they are loaded into one
  numpy matrix and searched by brute-force cosine similarity. For ~10 filings (a few
  thousand chunks) that is a ~1 ms matrix-vector product, so no vector database needed.
* Filters (company / fiscal year / section) are applied inside both searches.

The same class works on a file (the real index) or ":memory:" (tests, offline demo).
"""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.retrieval.models import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    rowid         INTEGER PRIMARY KEY,
    id            TEXT UNIQUE NOT NULL,
    ticker        TEXT NOT NULL,
    company       TEXT NOT NULL,
    fiscal_year   INTEGER NOT NULL,
    section       TEXT NOT NULL,
    section_title TEXT NOT NULL,
    text          TEXT NOT NULL,
    url           TEXT NOT NULL DEFAULT '',
    embedding     BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_meta ON chunks (ticker, fiscal_year, section);
-- External-content FTS5 table: the text lives once, in `chunks`.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    header, text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);
"""

_COLS = "id, ticker, company, fiscal_year, section, section_title, text, url"
WORD = re.compile(r"[A-Za-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
        "how",
        "did",
        "does",
        "do",
        "our",
        "we",
        "their",
    ]
)


@dataclass(frozen=True)
class Filters:
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None

    def sql(self, table: str = "chunks") -> tuple[str, list]:
        clauses, params = [], []
        for col, val in (
            ("ticker", self.ticker),
            ("fiscal_year", self.fiscal_year),
            ("section", self.section),
        ):
            if val is not None:
                clauses.append(f"{table}.{col} = ?")
                params.append(val)
        return (" AND ".join(clauses) or "1"), params


def fts_query(text: str) -> str:
    """Natural-language question -> FTS5 OR-query of quoted terms.

    FTS5's default is AND of all terms, which is too strict for questions; OR + bm25
    ranking rewards chunks that match more (and rarer) terms. Quoting each term keeps
    user input from being parsed as FTS5 syntax.
    """
    terms = [t.lower() for t in WORD.findall(text) if t.lower() not in STOPWORDS]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


def _row_to_chunk(row) -> Chunk:
    keys = ["id", "ticker", "company", "fiscal_year", "section", "section_title", "text", "url"]
    return Chunk(**dict(zip(keys, row, strict=True)))


class SQLiteStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may call us from different threads; we only
        # write during index builds, so concurrent reads are safe.
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None  # rows = L2-normalised embeddings
        self._load_vectors()

    # ---------------------------------------------------------------- writes

    def reset(self) -> None:
        self.conn.executescript("DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS chunks;")
        self.conn.executescript(SCHEMA)
        self._load_vectors()

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for c, emb in zip(chunks, embeddings, strict=True):
            blob = np.asarray(emb, dtype=np.float32).tobytes()
            cur = self.conn.execute(
                f"INSERT INTO chunks ({_COLS}, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c.id,
                    c.ticker,
                    c.company,
                    c.fiscal_year,
                    c.section,
                    c.section_title,
                    c.text,
                    c.url,
                    blob,
                ),
            )
            self.conn.execute(
                "INSERT INTO chunks_fts (rowid, header, text) VALUES (?, ?, ?)",
                (cur.lastrowid, c.header(), c.text),
            )
        self.conn.commit()
        self._load_vectors()

    def _load_vectors(self) -> None:
        rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY rowid").fetchall()
        self._ids = [r[0] for r in rows]
        if not rows:
            self._matrix = None
            return
        m = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        self._matrix = m / np.where(norms == 0, 1, norms)

    # ---------------------------------------------------------------- reads

    def vector_search(self, embedding: list[float], filters: Filters, limit: int) -> list[Chunk]:
        if self._matrix is None:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self._matrix @ q  # cosine similarity with every chunk
        where, params = filters.sql()
        allowed = {r[0] for r in self.conn.execute(f"SELECT id FROM chunks WHERE {where}", params)}
        order = np.argsort(-scores, kind="stable")
        top_ids = [self._ids[i] for i in order if self._ids[i] in allowed][:limit]
        return self.get_many(top_ids)

    def keyword_search(self, query: str, filters: Filters, limit: int) -> list[Chunk]:
        match = fts_query(query)
        if not match:
            return []
        where, params = filters.sql("c")
        rows = self.conn.execute(
            f"""SELECT {", ".join("c." + col.strip() for col in _COLS.split(","))}
                FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ? AND {where}
                ORDER BY bm25(chunks_fts, 2.0, 1.0), c.id  -- header weighted x2
                LIMIT ?""",
            [match, *params, limit],
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get(self, chunk_id: str) -> Chunk | None:
        found = self.get_many([chunk_id])
        return found[0] if found else None

    def get_many(self, ids: list[str]) -> list[Chunk]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(f"SELECT {_COLS} FROM chunks WHERE id IN ({marks})", ids)
        by_id = {r[0]: _row_to_chunk(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]  # keep the caller's order

    def count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def stats(self) -> list[tuple[str, int, int]]:
        """(ticker, fiscal_year, chunk count) — shown by the health endpoint."""
        return self.conn.execute(
            "SELECT ticker, fiscal_year, count(*) FROM chunks GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
