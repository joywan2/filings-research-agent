"""Build the search index: raw HTML -> sections -> chunks -> embeddings -> store."""

import logging
from pathlib import Path

from app.retrieval.chunking import chunk_filing
from app.retrieval.edgar import iter_raw_filings
from app.retrieval.embeddings import Embedder
from app.retrieval.models import Chunk
from app.retrieval.parse import parse_10k
from app.retrieval.store import ChunkStore

log = logging.getLogger(__name__)

EMBED_BATCH = 64


def load_chunks(raw_dir: Path, max_chars: int = 1800) -> list[Chunk]:
    chunks: list[Chunk] = []
    for meta, html in iter_raw_filings(raw_dir):
        sections = parse_10k(html)
        if not sections:
            log.warning("no Item sections found in %s FY%s", meta.ticker, meta.fiscal_year)
        filing_chunks = chunk_filing(sections, meta, max_chars=max_chars)
        log.info(
            "%s FY%s: %d sections, %d chunks",
            meta.ticker, meta.fiscal_year, len(sections), len(filing_chunks),
        )  # fmt: skip
        chunks.extend(filing_chunks)
    return chunks


async def index_chunks(chunks: list[Chunk], store: ChunkStore, embedder: Embedder) -> int:
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        # Embed header + text: the header carries company/year/section context.
        vectors = await embedder.embed_documents([f"{c.header()}\n{c.text}" for c in batch])
        await store.upsert(batch, vectors)
        log.info("indexed %d/%d chunks", min(start + EMBED_BATCH, len(chunks)), len(chunks))
    return len(chunks)
