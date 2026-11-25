"""Chunk stores: Postgres/pgvector for real use, in-memory for tests and the offline demo.

Both implement the same three queries so `search.py` does not care which one it gets:
  * vector_search  - nearest neighbours by cosine distance
  * keyword_search - lexical match (Postgres full-text search / BM25 in memory)
  * get            - fetch one chunk by id (used when a user clicks a citation)
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from app.retrieval.embeddings import cosine
from app.retrieval.models import Chunk


@dataclass(frozen=True)
class Filters:
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None

    def matches(self, c: Chunk) -> bool:
        return (
            (self.ticker is None or c.ticker == self.ticker)
            and (self.fiscal_year is None or c.fiscal_year == self.fiscal_year)
            and (self.section is None or c.section == self.section)
        )


class ChunkStore(Protocol):
    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    async def vector_search(
        self, embedding: list[float], filters: Filters, limit: int
    ) -> list[Chunk]: ...

    async def keyword_search(self, query: str, filters: Filters, limit: int) -> list[Chunk]: ...

    async def get(self, chunk_id: str) -> Chunk | None: ...

    async def count(self) -> int: ...


# --------------------------------------------------------------------------------------
# In-memory
# --------------------------------------------------------------------------------------

WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to "
    "was were what which with how did does do our we".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in WORD.findall(text.lower()) if t not in STOPWORDS]


class InMemoryStore:
    """Brute-force store. Fine for a few thousand chunks (tests, offline demo)."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._tokens: dict[str, Counter[str]] = {}

    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = emb
            self._tokens[chunk.id] = Counter(tokenize(f"{chunk.header()} {chunk.text}"))

    async def vector_search(self, embedding: list[float], filters: Filters, limit: int):
        candidates = [c for c in self._chunks.values() if filters.matches(c)]
        candidates.sort(key=lambda c: (-cosine(embedding, self._vectors[c.id]), c.id))
        return candidates[:limit]

    async def keyword_search(self, query: str, filters: Filters, limit: int):
        """Okapi BM25 (k1=1.5, b=0.75) over the filtered candidates."""
        q_terms = set(tokenize(query))
        docs = [c for c in self._chunks.values() if filters.matches(c)]
        if not q_terms or not docs:
            return []
        avg_len = sum(sum(self._tokens[c.id].values()) for c in docs) / len(docs)
        df = {t: sum(1 for c in docs if t in self._tokens[c.id]) for t in q_terms}
        n = len(docs)
        scored = []
        for c in docs:
            tf = self._tokens[c.id]
            length = sum(tf.values())
            score = 0.0
            for t in q_terms:
                if not tf[t]:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * length / avg_len))
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda sc: (-sc[0], sc[1].id))
        return [c for _, c in scored[:limit]]

    async def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    async def count(self) -> int:
        return len(self._chunks)


# --------------------------------------------------------------------------------------
# Postgres + pgvector
# --------------------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,
    ticker        text NOT NULL,
    company       text NOT NULL,
    fiscal_year   int  NOT NULL,
    section       text NOT NULL,
    section_title text NOT NULL,
    text          text NOT NULL,
    url           text NOT NULL DEFAULT '',
    embedding     vector({dim}) NOT NULL,
    -- Generated column: Postgres keeps the full-text index in sync with `text`.
    -- Header fields get weight A so "NVIDIA risk factors" matches the right filing.
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', company || ' ' || ticker || ' ' || section_title), 'A')
        || setweight(to_tsvector('english', text), 'B')
    ) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_meta ON chunks (ticker, fiscal_year, section);
"""


def _where(filters: Filters) -> tuple[str, list]:
    clauses, params = [], []
    if filters.ticker:
        clauses.append("ticker = %s")
        params.append(filters.ticker)
    if filters.fiscal_year:
        clauses.append("fiscal_year = %s")
        params.append(filters.fiscal_year)
    if filters.section:
        clauses.append("section = %s")
        params.append(filters.section)
    return (" AND ".join(clauses) or "TRUE"), params


_COLS = "id, ticker, company, fiscal_year, section, section_title, text, url"


def _row_to_chunk(row) -> Chunk:
    keys = ["id", "ticker", "company", "fiscal_year", "section", "section_title", "text", "url"]
    return Chunk(**dict(zip(keys, row, strict=True)))


class PgVectorStore:
    def __init__(self, database_url: str, dim: int):
        self.database_url = database_url
        self.dim = dim
        self._pool = None

    async def _get_pool(self):
        if self._pool is None:
            from pgvector.psycopg import register_vector_async
            from psycopg_pool import AsyncConnectionPool

            async def configure(conn):
                await register_vector_async(conn)

            self._pool = AsyncConnectionPool(
                self.database_url, min_size=1, max_size=5, configure=configure, open=False
            )
            await self._pool.open()
        return self._pool

    async def init_schema(self, reset: bool = False) -> None:
        import psycopg

        # Plain connection: the vector type must exist before register_vector can run.
        async with await psycopg.AsyncConnection.connect(self.database_url) as conn:
            if reset:
                await conn.execute("DROP TABLE IF EXISTS chunks")
            for stmt in SCHEMA_SQL.format(dim=self.dim).split(";"):
                if stmt.strip():
                    await conn.execute(stmt)
            await conn.commit()

    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        import numpy as np

        pool = await self._get_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                f"""INSERT INTO chunks ({_COLS}, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text,
                        section_title = EXCLUDED.section_title, url = EXCLUDED.url,
                        embedding = EXCLUDED.embedding""",
                [
                    (c.id, c.ticker, c.company, c.fiscal_year, c.section, c.section_title,
                     c.text, c.url, np.array(e, dtype=np.float32))
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )  # fmt: skip

    async def vector_search(self, embedding: list[float], filters: Filters, limit: int):
        import numpy as np

        where, params = _where(filters)
        pool = await self._get_pool()
        async with pool.connection() as conn:
            rows = await conn.execute(
                f"SELECT {_COLS} FROM chunks WHERE {where} "
                "ORDER BY embedding <=> %s LIMIT %s",
                [*params, np.array(embedding, dtype=np.float32), limit],
            )
            return [_row_to_chunk(r) for r in await rows.fetchall()]

    async def keyword_search(self, query: str, filters: Filters, limit: int):
        where, params = _where(filters)
        pool = await self._get_pool()
        # websearch_to_tsquery ANDs the terms; that is too strict for natural-language
        # questions, so we OR the lexemes instead and let ts_rank_cd order the matches.
        async with pool.connection() as conn:
            rows = await conn.execute(
                f"""WITH q AS (
                        SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS q
                    )
                    SELECT {_COLS} FROM chunks, q
                    WHERE {where} AND tsv @@ q.q
                    ORDER BY ts_rank_cd(tsv, q.q) DESC, id LIMIT %s""",
                [query, *params, limit],
            )
            return [_row_to_chunk(r) for r in await rows.fetchall()]

    async def get(self, chunk_id: str) -> Chunk | None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            rows = await conn.execute(f"SELECT {_COLS} FROM chunks WHERE id = %s", [chunk_id])
            row = await rows.fetchone()
            return _row_to_chunk(row) if row else None

    async def count(self) -> int:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            rows = await conn.execute("SELECT count(*) FROM chunks")
            return (await rows.fetchone())[0]

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
